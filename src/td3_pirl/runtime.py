"""Run metadata, independent random streams and episode-boundary persistence."""

import hashlib
import json
import os
import platform
import random
import tempfile
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from . import __version__
from .config import Config
from .dual import Dual

SCHEMA = "td3-lagrangian-pirl/2"


def file_digest(path):
    with Path(path).open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def map_digest(cfg):
    return file_digest(cfg.map_file) if cfg.scenario == "mapc" else None


def source_digest():
    digest = hashlib.sha256()
    for file in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def initialize(seed, device):
    """Call before constructing networks or environments."""
    if not 0 <= seed < 2**32:
        raise ValueError("seed outside uint32 range")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # NumPy is used only via explicit Generators.
    return tuple(np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(2))


def episode_seed(seed, episode):
    return int(np.random.SeedSequence([seed, episode, 2]).generate_state(1)[0])


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def record(stream, **data):
    stream.write(json.dumps(data, allow_nan=False) + "\n")


def metadata(cfg, device, env):
    return {
        "schema": SCHEMA,
        "version": __version__,
        "config": cfg.to_dict(),
        "source_sha256": source_digest(),
        "map_sha256": map_digest(cfg),
        "python": platform.python_version(),
        "system": platform.system(),
        "packages": {k: version(k) for k in ("numpy", "torch", "gymnasium", "matplotlib")},
        "carla_client": env.client_version,
        "carla_server": env.server_version,
        "device": device,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
    }


def atomic_save(payload, path):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        torch.save(payload, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def checkpoint(agent, replay, streams, episode, provenance):
    """Only primitive types and tensors are needed by the restricted loader."""
    rng = {
        "python": random.getstate(),
        "numpy": [x.bit_generator.state for x in streams],
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if agent.device.type == "cuda" else [],
    }
    return {
        "schema": SCHEMA,
        "config": agent.cfg.to_dict(),
        "episode": episode,
        "provenance": provenance,
        "networks": agent.state_dict(),
        "actor_opt": agent.actor_opt.state_dict(),
        "critic_opt": agent.critic_opt.state_dict(),
        "dual": asdict(agent.dual),
        "updates": agent.updates,
        "actor_updates": agent.actor_updates,
        "replay": replay.state_dict(),
        "rng": rng,
    }


def load_checkpoint(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("expected a v2 checkpoint")
    cfg = Config.from_dict(data["config"])
    if data["provenance"]["map_sha256"] != map_digest(cfg):
        raise ValueError("map differs from checkpoint")
    return data, cfg


def restore(data, agent, replay, streams):
    cfg = Config.from_dict(data["config"])
    if agent.cfg != cfg or replay.cfg != cfg:
        raise ValueError("incompatible configuration")
    if data["provenance"]["device"] != agent.device.type:
        raise ValueError("resume on the original device type")
    if data["provenance"]["source_sha256"] != source_digest():
        raise ValueError("resume requires the original learner sources")
    agent.load_state_dict(data["networks"])
    agent.actor_opt.load_state_dict(data["actor_opt"])
    agent.critic_opt.load_state_dict(data["critic_opt"])
    agent.dual = Dual(**data["dual"])
    if not 0 <= agent.dual.value <= cfg.dual_max:
        raise ValueError("invalid multiplier")
    agent.updates = data["updates"]
    agent.actor_updates = data["actor_updates"]
    replay.load_state_dict(data["replay"])
    rng = data["rng"]
    random.setstate(rng["python"])
    for stream, state in zip(streams, rng["numpy"], strict=True):
        stream.bit_generator.state = state
    torch.set_rng_state(rng["cpu"])
    if rng["cuda"]:
        if len(rng["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA device count changed")
        torch.cuda.set_rng_state_all(rng["cuda"])
    return data["episode"] + 1


def common_args(parser):
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--out", type=Path, help="new output directory")
    parser.add_argument("--check", action="store_true", help="validate offline and exit")


def validate_args(parser, args):
    if not args.check and args.out is None:
        parser.error("supply --out with a new directory")
    if not 1 <= args.port <= 65535:
        parser.error("invalid port")
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
