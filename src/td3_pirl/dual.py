"""Bounded scalar ascent on a signed, optionally smoothed constraint gap."""

import math
from dataclasses import dataclass


def strength(cfg, updates):
    """Schedule in completed actor updates. Default is constant."""
    if not cfg.lagrangian:
        return 0.0
    if cfg.decay_floor == 1 or updates <= cfg.decay_start:
        return 1.0
    fraction = min(1.0, (updates - cfg.decay_start) / (cfg.decay_end - cfg.decay_start))
    return 1 - (1 - cfg.decay_floor) * fraction


@dataclass
class Dual:
    value: float
    average: float | None = None

    def advance(self, g, weight, cfg):
        if not math.isfinite(g) or g < 0 or not 0 <= weight <= 1:
            raise FloatingPointError("invalid constraint measurement")
        if not weight:
            return
        gap = g - cfg.epsilon
        bounded = max(-cfg.dual_clip, min(gap, cfg.dual_clip))
        avg = (
            bounded
            if self.average is None
            else (cfg.dual_ema * self.average + (1 - cfg.dual_ema) * bounded)
        )
        proposed = self.value + cfg.dual_lr * weight * avg
        if not math.isfinite(proposed):
            raise FloatingPointError("nonfinite dual step")
        self.average = avg
        self.value = min(cfg.dual_max, max(0.0, proposed))
