import json
import random
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from td3_pirl import evaluate, plot, runtime, train
from td3_pirl.agent import Agent
from td3_pirl.config import Config
from td3_pirl.controls import GRID
from td3_pirl.replay import Replay


@pytest.mark.parametrize(
    "overrides",
    [
        {"typo": 1},
        {"action_mode": "rounded"},
        {"lagrangian": "false"},
        {"hidden": False},
        {"sigma": [1, 2]},
        {"sigma": [1, 1, 1, 1, -1]},
        {"dt": 0},
        {"actor_lr": float("nan")},
        {"decay_floor": 0.9},
        {"batch_size": 2000},
        {"dual_init": 100},
        {"dual_ema": 1.0},
    ],
)
def test_invalid_configuration(overrides):
    with pytest.raises(ValueError):
        Config.from_dict(overrides)


def make_checkpoint(tmp_path, cfg, states):
    streams = runtime.initialize(cfg.seed, "cpu")
    agent = Agent(cfg)
    replay = Replay(cfg)
    for i in range(7):
        replay.add(states[i % 2], GRID[i], 0.0, states[1 - i % 2], False)
    agent.updates, agent.actor_updates = 6, 3
    agent.dual.advance(4.0, 1.0, cfg)
    info = runtime.metadata(
        cfg, "cpu", SimpleNamespace(client_version="unit", server_version="unit")
    )
    path = tmp_path / "state.pt"
    runtime.atomic_save(runtime.checkpoint(agent, replay, streams, 7, info), path)
    return path, agent, replay, streams


def test_round_trip_and_random_streams(tmp_path, cfg, states):
    path, agent, replay, streams = make_checkpoint(tmp_path, cfg, states)
    noise = random.random(), torch.rand(3), streams[0].random(3)
    batch = replay.sample(streams[1], "cpu")
    data, loaded = runtime.load_checkpoint(path)
    assert loaded == cfg and replay.count == 7 and len(replay) == 4
    restored = Agent(loaded)
    buffer = Replay(loaded)
    new_streams = runtime.initialize(999, "cpu")
    assert runtime.restore(data, restored, buffer, new_streams) == 8
    assert restored.updates == 6 and restored.actor_updates == 3 and restored.dual == agent.dual
    assert buffer.count == 7
    assert random.random() == noise[0]
    torch.testing.assert_close(torch.rand(3), noise[1])
    np.testing.assert_array_equal(new_streams[0].random(3), noise[2])
    for actual, expected in zip(buffer.sample(new_streams[1], "cpu"), batch, strict=True):
        torch.testing.assert_close(actual, expected)
    for name, p in agent.state_dict().items():
        torch.testing.assert_close(p, restored.state_dict()[name])
    assert restored.actor_opt.state_dict() == agent.actor_opt.state_dict()
    assert restored.critic_opt.state_dict() == agent.critic_opt.state_dict()
    with pytest.raises(ValueError, match="configuration"):
        runtime.restore(data, Agent(replace(loaded, epsilon=0.5)), buffer, new_streams)
    data["provenance"]["source_sha256"] = "incompatible"
    with pytest.raises(ValueError, match="sources"):
        runtime.restore(data, restored, buffer, new_streams)


def test_legacy_checkpoint_rejected(tmp_path):
    path = tmp_path / "legacy.pt"
    torch.save({"actor": {}}, path)
    with pytest.raises(ValueError, match="v2"):
        runtime.load_checkpoint(path)


def test_initialization_is_reproducible(cfg):
    runtime.initialize(123, "cpu")
    a = Agent(cfg)
    runtime.initialize(123, "cpu")
    b = Agent(cfg)
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))
    assert runtime.episode_seed(1, 2) != runtime.episode_seed(1, 3)


def test_offline_cli(tmp_path, capsys, cfg, states, monkeypatch):
    monkeypatch.setitem(sys.modules, "carla", None)
    for scenario in ("mapc", "town02"):
        train.main(
            [
                "--config",
                f"configs/{scenario}.json",
                "--mode",
                "discrete",
                "--check",
                "--no-lagrangian",
                "--episodes",
                "3",
                "--seed",
                "0",
            ]
        )
        info = json.loads(capsys.readouterr().out)
        assert info["config"]["action_mode"] == "discrete" and not info["config"]["lagrangian"]
        assert info["config"]["seed"] == 0 and info["last_episode"] == 3
    path, *_ = make_checkpoint(tmp_path, cfg, states)
    train.main(["--resume", str(path), "--episodes", "10", "--check"])
    assert json.loads(capsys.readouterr().out)["first_episode"] == 8
    evaluate.main(["--checkpoint", str(path), "--check"])
    assert json.loads(capsys.readouterr().out)["trained_through"] == 7
    with pytest.raises(SystemExit):
        train.main(["--resume", str(path), "--seed", "2", "--check"])


def test_metrics_and_scaling():
    result = evaluate.summarize(["survived", "speed", "lateral"])
    assert result["episodes"] == 3 and result["empirical_survival"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        evaluate.summarize(["truncated"])
    raw = np.array([[-3.0, 1.0], [3.0, 5.0]])
    np.testing.assert_allclose(plot.relative_scale(raw), [[0.0, 0.5], [0.75, 1.0]])
    assert raw.min() == -3 and raw.max() == 5
    assert not plot.relative_scale(np.ones((2, 2))).any()
    with pytest.raises(ValueError):
        plot.relative_scale([np.nan])


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_slice_axes_raw_data_and_matching_checkpoint(tmp_path, cfg, states, mode):
    path, agent, *_ = make_checkpoint(tmp_path, replace(cfg, action_mode=mode), states)
    initial = tmp_path / "initial.json"
    state = states[0].tolist()
    runtime.write_json(
        initial,
        {"checkpoint_sha256": runtime.file_digest(path), "schema": runtime.SCHEMA, "state": state},
    )
    out = tmp_path / "grid"
    args = ["--initial", str(initial), "--checkpoint", str(path), "--out", str(out), "--bins", "5"]
    plot.main([*args, "--normalize"])
    assert (out / "heatmap.png").stat().st_size > 100
    with np.load(out / "values.npz", allow_pickle=False) as grid:
        assert grid["display"].shape == (5, 5)
        np.testing.assert_allclose(grid["display"], plot.relative_scale(grid["q1"]))
        np.testing.assert_allclose(grid["min_q"], np.minimum(grid["q1"], grid["q2"]))
        assert grid["beta_deg"][0] == -50 and grid["yaw_rate_deg_s"][-1] == 90
    agent.critics = torch.nn.ModuleList([CoordinateQ(1), CoordinateQ(2)])
    grids = plot.value_grid(agent, state, [-10, 20, 30], [10, 50])
    np.testing.assert_allclose(grids["q1"], np.radians([[-10, 20, 30]] * 2), rtol=1e-6)
    np.testing.assert_allclose(grids["q2"], np.radians([[10] * 3, [50] * 3]), rtol=1e-6)
    runtime.write_json(initial, {"schema": runtime.SCHEMA, "checkpoint_sha256": "other"})
    with pytest.raises(SystemExit):
        plot.main(args)


class CoordinateQ(torch.nn.Module):
    def __init__(self, index):
        super().__init__()
        self.index = index

    def forward(self, s, a):
        return s[:, self.index : self.index + 1]


def test_map_change_rejected(tmp_path, cfg, states):
    track = tmp_path / "track.xodr"
    track.write_text("before", encoding="utf-8")
    path, *_ = make_checkpoint(tmp_path, replace(cfg, map_file=str(track)), states)
    track.write_text("after", encoding="utf-8")
    with pytest.raises(ValueError, match="map"):
        runtime.load_checkpoint(path)


def test_partial_replay_and_exclusive_directory(tmp_path, cfg, states):
    buffer = Replay(cfg)
    buffer.add(states[0], GRID[0], 1.0, states[1], True)
    assert all(
        col.shape[0] == 1 and col.untyped_storage().nbytes() == col.numel() * col.element_size()
        for col in buffer.state_dict()["columns"]
    )
    with pytest.raises(FileExistsError):
        train.main(["--config", "configs/mapc.json", "--out", str(tmp_path)])
