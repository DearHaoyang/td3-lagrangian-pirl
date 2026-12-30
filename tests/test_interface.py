import math
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from td3_pirl.agent import Agent
from td3_pirl.controls import GRID, HIGH, LOW, action_space, command, scale_action
from td3_pirl.environment import CarlaEnv, outcome
from td3_pirl.physics import S
from td3_pirl.replay import Replay
from td3_pirl.road import Road, wrap


def test_action_bounds_grid_and_throttle_range():
    assert action_space("discrete").n == 25
    assert action_space("continuous").shape == (2,)
    np.testing.assert_allclose(command([-7.0, -2.0], "continuous"), LOW)
    np.testing.assert_allclose(command([7.0, 1.3], "continuous"), HIGH)
    np.testing.assert_allclose(
        scale_action(torch.tensor([[-1.0, -1.0], [1.0, 1.0]])).numpy(), [LOW, HIGH]
    )
    for i in range(25):
        np.testing.assert_allclose(
            command(i, "discrete"), [-0.8 + 0.4 * (i % 5), 0.6 + 0.1 * (i // 5)], atol=1e-7
        )
    for bad in (True, -1, 25, 0.1, [1, 2]):
        with pytest.raises(ValueError):
            command(bad, "discrete")
    for bad in ([0.0, np.nan], [], [[1.0, 0.6]]):
        with pytest.raises(ValueError):
            command(bad, "continuous")


@pytest.mark.parametrize(
    ("mode", "request_action", "expected"),
    [("continuous", [0.137, 0.812], [0.137, 0.812]), ("discrete", 13, [0.4, 0.8])],
)
def test_control_delivery_and_replay(cfg, states, mode, request_action, expected):
    # Strictly a boundary spy: no client, physical model or environment rollout.
    env = object.__new__(CarlaEnv)
    env.cfg = replace(cfg, action_mode=mode)
    env.vehicle = Mock()
    env.world = Mock()
    env.timeout = 2.0
    env.api = SimpleNamespace(VehicleControl=lambda **kw: kw)
    env.remaining = 1
    final = states[0].numpy().copy()
    final[S.TAU] = 0.0
    final[S.LATERAL] = cfg.lateral_limit
    env._observe = Mock(return_value=final)
    nxt, reward, term, trunc, info = env.step(request_action)
    args = env.vehicle.apply_control.call_args.args[0]
    np.testing.assert_allclose([args["steer"], args["throttle"]], expected)
    env.world.tick.assert_called_once_with(2.0)
    assert reward == 0 and term and not trunc and info["reason"] == "lateral"
    replay = Replay(env.cfg)
    replay.add(states[0], info["control"], reward, nxt, term)
    np.testing.assert_allclose(replay.data.action[0].numpy(), expected)
    with pytest.raises(RuntimeError):
        env.step(request_action)
    if mode == "discrete":
        with pytest.raises(ValueError):
            replay.add(states[0], [0.137, 0.812], reward, nxt, term)


def test_no_success_on_simultaneous_speed_failure(cfg, states):
    x = states[0].numpy()
    assert outcome(x, cfg) == (0.0, False, "running")
    x[S.TAU] = 0.0
    x[S.VX] = cfg.min_speed
    assert outcome(x, cfg) == (0.0, True, "speed")
    x[S.VX] = float("inf")
    with pytest.raises(FloatingPointError):
        outcome(x, cfg)


def test_road_frame_and_preview():
    road = Road([(0, i) for i in range(50)], 2.0)
    x = road.observe((-1.5, 3.7), math.pi / 2, (-2.0, 20.0), 0.3, 1.25)
    np.testing.assert_allclose(x[:5], [20.0, math.atan2(2.0, 20.0), 0.3, 1.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(
        x[5:15], [2.0, 0.0, 4.0, 0.0, 6.0, 0.0, 8.0, 0.0, 10.0, 0.0], atol=1e-6
    )
    assert x[15] == 1.25 and wrap(2 * math.pi - 0.01) == pytest.approx(-0.01)


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_actions_valid_across_warmup_exploration_and_eval(cfg, mode, states):
    agent = Agent(replace(cfg, action_mode=mode))
    rng = np.random.default_rng(1)
    state = states[0].numpy()
    for a in (agent.act(state, rng, warmup=True), agent.act(state, rng), agent.act(state)):
        assert action_space(mode).contains(a)
    np.testing.assert_array_equal(agent.act(state), agent.act(state))
    if mode == "discrete":
        assert (GRID[agent.act(state)] == command(agent.act(state), mode)).all()
