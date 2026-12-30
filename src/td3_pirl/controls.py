"""The network, environment and replay share one physical command convention."""

import numpy as np
import torch
from gymnasium import spaces

LOW = np.array([-0.8, 0.6], dtype=np.float32)
HIGH = np.array([0.8, 1.0], dtype=np.float32)
GRID = np.array(
    [(s, t) for t in np.linspace(0.6, 1, 5) for s in np.linspace(-0.8, 0.8, 5)], dtype=np.float32
)


def action_space(mode):
    if mode == "continuous":
        return spaces.Box(LOW.copy(), HIGH.copy(), dtype=np.float32)
    if mode == "discrete":
        return spaces.Discrete(len(GRID))
    raise ValueError("unknown action mode")


def command(action, mode):
    if mode == "discrete":
        if (
            type(action) is bool
            or not isinstance(action, (int, np.integer))
            or not 0 <= action < len(GRID)
        ):
            raise ValueError("action must be an integer in [0,24]")
        return GRID[action].copy()
    a = np.asarray(action, dtype=np.float64)
    if mode != "continuous" or a.shape != (2,) or not np.isfinite(a).all():
        raise ValueError("expected two finite controls")
    return a.clip(LOW, HIGH).astype(np.float32)


def scale_action(unit):
    """Continuous [-1,1]^2 -> [steer, throttle]."""
    return unit * unit.new_tensor([0.8, 0.2]) + unit.new_tensor([0.0, 0.8])


def candidates(actor, states, mode, *, noise=0.0, clip=0.0):
    """Expand states to physical actions and their probabilities, preserving autograd."""
    output = actor(states)
    if mode == "continuous":
        unit = output.tanh()
        if noise:
            perturbation = (torch.randn_like(unit) * noise).clamp(-clip, clip)
            unit = (unit + perturbation).clamp(-1, 1)
        return states, scale_action(unit), unit.new_ones((len(states), 1))
    weights = output.softmax(dim=1)
    grid = states.new_tensor(GRID).repeat(len(states), 1)
    return states.repeat_interleave(len(GRID), dim=0), grid, weights


def expectation(values, weights):
    """One scalar per (state, action), returned as a column per state."""
    return (values.reshape_as(weights) * weights).sum(dim=1, keepdim=True)
