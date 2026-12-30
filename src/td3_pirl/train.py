"""Training entry point. No simulator connection on import or --check."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from . import runtime
from .agent import Agent
from .config import Config
from .environment import CarlaEnv
from .replay import Replay


def train(agent, env, replay, streams, first, last, out, info):
    cfg = agent.cfg
    actions, samples = streams
    with (
        (out / "updates.jsonl").open("x", encoding="utf-8") as updates,
        (out / "episodes.jsonl").open("x", encoding="utf-8") as episodes,
    ):
        for episode in range(first, last + 1):
            seed = runtime.episode_seed(cfg.seed, episode)
            state, initial = env.reset(seed=seed)
            for tick in range(1, initial["horizon_ticks"] + 1):
                action = agent.act(state, actions, warmup=replay.count < cfg.warmup)
                nxt, reward, terminated, truncated, step = env.step(action)
                replay.add(state, step["control"], reward, nxt, terminated)
                if len(replay) >= cfg.warmup:
                    metrics = agent.update(replay.sample(samples, agent.device))
                    runtime.record(
                        updates, episode=episode, tick=tick, step=replay.count, **metrics
                    )
                state = nxt
                if terminated or truncated:
                    break
            else:
                raise RuntimeError("episode did not terminate at the configured horizon")
            runtime.record(
                episodes,
                episode=episode,
                seed=seed,
                ticks=tick,
                step=replay.count,
                horizon_ticks=initial["horizon_ticks"],
                reward=reward,
                reason=step["reason"],
                truncated=truncated,
                dual=agent.dual.value,
            )
            episodes.flush()
            updates.flush()
            if episode % cfg.save_every == 0 or episode == last:
                path = out / f"episode-{episode:06d}.pt"
                runtime.atomic_save(runtime.checkpoint(agent, replay, streams, episode, info), path)
                print(f"Saved {path}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--resume", type=Path)
    parser.add_argument("--mode", choices=("continuous", "discrete"))
    parser.add_argument("--lagrangian", action=argparse.BooleanOptionalAction, default=None)
    runtime.common_args(parser)
    args = parser.parse_args(argv)
    runtime.validate_args(parser, args)
    overrides = {"seed": args.seed, "action_mode": args.mode, "lagrangian": args.lagrangian}
    overrides = {k: v for k, v in overrides.items() if v is not None}
    data = None
    if args.resume:
        if overrides:
            parser.error("resume uses the original seed, action mode and objective")
        data, cfg = runtime.load_checkpoint(args.resume)
    else:
        cfg = replace(Config.load(args.config), **overrides)
    last = args.episodes or cfg.episodes
    streams = runtime.initialize(cfg.seed, args.device)
    agent = Agent(cfg, args.device)
    replay = Replay(cfg)
    first = runtime.restore(data, agent, replay, streams) if data else 1
    if first > last:
        parser.error("--episodes must exceed the last completed episode")
    plan = dict(
        config=cfg.to_dict(),
        first_episode=first,
        last_episode=last,
        map_sha256=runtime.map_digest(cfg),
        device=args.device,
        parent_sha256=runtime.file_digest(args.resume) if data else None,
    )
    if args.check:
        print(json.dumps(plan, indent=2))
        return
    args.out.mkdir(parents=True, exist_ok=False)
    with CarlaEnv(cfg, args.host, args.port) as env:
        info = {**runtime.metadata(cfg, args.device, env), **plan}
        if data and info["carla_server"] != data["provenance"]["carla_server"]:
            raise ValueError("CARLA server changed since checkpoint")
        runtime.write_json(args.out / "run.json", info)
        train(agent, env, replay, streams, first, last, args.out, info)


if __name__ == "__main__":
    main()
