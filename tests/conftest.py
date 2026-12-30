"""Synthetic tensors only. Tests never connect to CARLA or fit a model."""

import pytest
import torch

from td3_pirl.config import Config
from td3_pirl.replay import Batch


@pytest.fixture
def cfg():
    return Config(hidden=12, batch_size=2, physics_batch=2, warmup=2, capacity=4)


@pytest.fixture
def states():
    return torch.tensor(
        [
            [30.0, -0.32, 0.9, 0.2, 0.1, 3.0, 0.03, 6.0, 0.2, 9.0, 0.5, 12.0, 0.9, 15.0, 1.5, 4.0],
            [17.0, 0.18, -0.4, -0.4, -0.2, 3.0, 0.0, 6.0, 0.0, 9.0, 0.0, 12.0, 0.0, 15.0, 0.0, 2.0],
        ]
    )


@pytest.fixture
def actions():
    return torch.tensor([[0.21, 0.73], [-0.35, 0.87]])


@pytest.fixture
def batch(states, actions):
    nxt = states.clone()
    nxt[:, 15] -= 0.05
    nxt[1, 15] = 0
    return Batch(states, actions, torch.tensor([[0.0], [1.0]]), nxt, torch.tensor([[0.0], [1.0]]))
