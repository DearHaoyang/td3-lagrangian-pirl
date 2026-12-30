"""Serializable, immutable experiment settings. All angles in the learner use radians."""

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Config:
    scenario: str = "mapc"
    action_mode: str = "continuous"
    map_file: str = "pirl_carla/maps/train.xodr"
    dt: float = 0.05
    horizon_min: int = 80
    horizon_max: int = 120
    lateral_limit: float = 8.0
    min_speed: float = 5.0
    preview_spacing: float = 3.0
    seed: int = 1
    episodes: int = 30000
    save_every: int = 500
    hidden: int = 128
    capacity: int = 100000
    warmup: int = 1000
    batch_size: int = 128
    physics_batch: int = 32
    policy_delay: int = 2
    polyak: float = 0.005
    actor_lr: float = 5e-5
    critic_lr: float = 1e-4
    grad_clip: float = 10.0
    exploration: float = 0.15
    target_noise: float = 0.2
    noise_clip: float = 0.5
    pde_weight: float = 1e-4
    boundary_weight: float = 1.0
    edge_bias: float = 3.0
    # Diagonal diffusion amplitudes for vx, beta, r, e, psi per sqrt(second).
    sigma: tuple = (0.0, 0.0, 0.0, 0.0, 0.0)
    lagrangian: bool = True
    epsilon: float = 0.2
    dual_lr: float = 1e-3
    dual_init: float = 1.0
    dual_max: float = 5.0
    dual_clip: float = 10.0
    dual_ema: float = 0.9
    decay_start: int = 0
    decay_end: int = 0
    decay_floor: float = 1.0

    def __post_init__(self):
        for field in fields(self):
            val = getattr(self, field.name)
            if field.type is float:
                if type(val) not in (int, float) or not math.isfinite(val):
                    raise ValueError(f"{field.name} must be finite")
            elif type(val) is not field.type:
                raise ValueError(f"wrong type for {field.name}")
        if self.scenario not in ("mapc", "town02") or self.action_mode not in (
            "continuous",
            "discrete",
        ):
            raise ValueError("unknown scenario or action mode")
        if self.scenario == "mapc" and not self.map_file.strip():
            raise ValueError("MapC requires an OpenDRIVE file")
        if not 0 < self.dt <= 0.1 or not 1 <= self.horizon_min <= self.horizon_max:
            raise ValueError("invalid time step or horizon")
        if not 0 <= self.seed < 2**32 or not 1 <= self.batch_size <= self.warmup <= self.capacity:
            raise ValueError("invalid seed, batch size, warmup or replay capacity")
        positive = (
            self.lateral_limit,
            self.min_speed,
            self.preview_spacing,
            self.episodes,
            self.save_every,
            self.hidden,
            self.physics_batch,
            self.policy_delay,
            self.actor_lr,
            self.critic_lr,
            self.grad_clip,
            self.dual_max,
            self.dual_clip,
        )
        if min(positive) <= 0 or not 0 < self.polyak <= 1:
            raise ValueError("limits, counts and learning rates must be positive, polyak in (0,1]")
        nonnegative = (
            self.epsilon,
            self.pde_weight,
            self.boundary_weight,
            self.edge_bias,
            self.dual_lr,
            self.target_noise,
            self.noise_clip,
        )
        if min(nonnegative) < 0 or not 0 <= self.exploration <= 1:
            raise ValueError("invalid weight, rate or noise level")
        if len(self.sigma) != 5 or any(
            type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in self.sigma
        ):
            raise ValueError("sigma must have five finite nonnegative amplitudes")
        if not 0 <= self.dual_init <= self.dual_max or not 0 <= self.dual_ema < 1:
            raise ValueError("invalid initial multiplier or EMA")
        if not 0 <= self.decay_start <= self.decay_end or not 0 <= self.decay_floor <= 1:
            raise ValueError("invalid decay schedule")
        if self.decay_floor < 1 and self.decay_start == self.decay_end:
            raise ValueError("decay requires end > start")

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("configuration must be a JSON object")
        unknown = data.keys() - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        data = dict(data)
        if isinstance(data.get("sigma"), list):
            data["sigma"] = tuple(data["sigma"])
        return cls(**data)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self):
        return asdict(self)
