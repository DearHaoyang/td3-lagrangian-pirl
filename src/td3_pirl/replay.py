"""CPU ring buffer. Store the control delivered to the vehicle, including in grid mode."""

from typing import NamedTuple

import numpy as np
import torch

from .controls import GRID, HIGH, LOW
from .physics import STATE_DIM, S


class Batch(NamedTuple):
    state: torch.Tensor
    action: torch.Tensor
    reward: torch.Tensor
    next_state: torch.Tensor
    terminated: torch.Tensor


class Replay:
    def __init__(self, cfg):
        self.cfg = cfg
        self.data = Batch(
            *(
                torch.empty((cfg.capacity, n), dtype=torch.float32)
                for n in (STATE_DIM, 2, 1, STATE_DIM, 1)
            )
        )
        self.count = 0

    def __len__(self):
        return min(self.count, self.cfg.capacity)

    def add(self, state, control, reward, next_state, terminated):
        a = np.asarray(control, dtype=np.float32)
        if a.shape != (2,) or not ((LOW <= a) & (a <= HIGH)).all():
            raise ValueError("replay requires the executed command")
        if self.cfg.action_mode == "discrete" and not (GRID == a).all(1).any():
            raise ValueError("command outside the discrete grid")
        if reward not in (0.0, 1.0) or (reward and not terminated):
            raise ValueError("expected a binary terminal reward")
        row = Batch(
            *(
                torch.as_tensor(x, dtype=torch.float32)
                for x in (state, a, [reward], next_state, [terminated])
            )
        )
        if any(
            x.shape != col.shape[1:] or not torch.isfinite(x).all()
            for x, col in zip(row, self.data, strict=True)
        ):
            raise ValueError("invalid transition")
        if (
            row.state[S.TAU] <= 0
            or row.state[S.VX] <= self.cfg.min_speed
            or row.state[S.LATERAL].abs() >= self.cfg.lateral_limit
        ):
            raise ValueError("transition must start in the safe interior")
        for col, x in zip(self.data, row, strict=True):
            col[self.count % self.cfg.capacity].copy_(x)
        self.count += 1

    def sample(self, rng, device):
        if len(self) < self.cfg.batch_size:
            raise ValueError("insufficient replay")
        index = torch.from_numpy(rng.choice(len(self), self.cfg.batch_size, replace=False))
        return Batch(*(col[index].to(device) for col in self.data))

    def state_dict(self):
        # Clone the occupied prefix so torch.save cannot include unused memory.
        return {"count": self.count, "columns": [col[: len(self)].clone() for col in self.data]}

    def load_state_dict(self, state):
        count = state["count"]
        if type(count) is not int or count < 0:
            raise ValueError("invalid replay count")
        used = min(count, self.cfg.capacity)
        for col, saved in zip(self.data, state["columns"], strict=True):
            if saved.shape != col[:used].shape or not torch.isfinite(saved).all():
                raise ValueError("invalid replay column")
            col[:used].copy_(saved)
        self.count = count
