"""Smooth per-sample networks. Scaling is in-graph for physical derivatives."""

import torch
from torch import nn

from .controls import GRID
from .physics import STATE_DIM


class Network(nn.Module):
    def __init__(self, cfg, *, critic=False):
        super().__init__()
        length = cfg.preview_spacing
        scales = [30.0, 0.5, 1.5, cfg.lateral_limit, 1.0]
        scales += [length * i for i in range(1, 6) for _ in range(2)]
        scales.append(cfg.dt * cfg.horizon_max)
        self.register_buffer("scales", torch.tensor(scales))
        width = cfg.hidden
        output_dim = 2 if cfg.action_mode == "continuous" else len(GRID)
        self.model = nn.Sequential(
            nn.Linear(STATE_DIM + (2 if critic else 0), width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 1 if critic else output_dim),
        )

    def forward(self, states, actions=None):
        inputs = states / self.scales
        if actions is not None:
            normalized = (actions - actions.new_tensor([0.0, 0.8])) / actions.new_tensor([0.8, 0.2])
            inputs = torch.cat((inputs, normalized), dim=1)
        return self.model(inputs)
