"""Local generator in physical coordinates for a forward-moving bicycle model."""

import math
from enum import IntEnum

import torch
from torch import autograd


class S(IntEnum):
    VX = 0
    BETA = 1
    YAW_RATE = 2
    LATERAL = 3
    HEADING = 4
    # Five (longitudinal, lateral) road-preview points in the road tangent frame.
    PREVIEW_X = 5
    PREVIEW_Y = 6
    TAU = 15


STATE_DIM = 16
MASS, INERTIA = 1265.0, 2093.0
LF, LR = 1.34, 1.30
DRIVE = 550 * 3.45 * 0.919 / 0.34
STEER_RAD = math.radians(70)


def drift(states, actions):
    """Return the 15 spatial drift coefficients. Road preview is locally frozen."""
    if states.ndim != 2 or states.shape[1] != STATE_DIM or actions.shape != (len(states), 2):
        raise ValueError("expected states [N,16] and actions [N,2]")
    vx, beta, rate, lateral, psi = states[:, :5].unbind(1)
    steer, throttle = actions.unbind(1)
    delta = STEER_RAD * steer
    # Collocation points lie inside the forward-speed domain.
    vx = vx.clamp_min(1e-3)
    vy = vx * beta.tan()
    af = delta - torch.atan2(vy + LF * rate, vx)
    ar = torch.atan2(LR * rate - vy, vx)
    front = 16000 * torch.sin(1.2 * torch.atan(5.579 * af))
    rear = 16000 * torch.sin(1.2 * torch.atan(7.579 * ar))
    longitudinal = DRIVE * throttle - 50 - 0.5 * vx.square()
    dvx = (longitudinal - front * delta.sin()) / MASS + vy * rate
    dvy = (rear + front * delta.cos()) / MASS - vx * rate
    dbeta = (vx * dvy - vy * dvx) / (vx.square() + vy.square())
    drate = (LF * front * delta.cos() - LR * rear) / INERTIA
    de = vx * psi.sin() + vy * psi.cos()
    # Circle tangent at the projected point, passing through the first preview point.
    x, y = states[:, S.PREVIEW_X], states[:, S.PREVIEW_Y]
    curvature = 2 * y / (x.square() + y.square()).clamp_min(1e-6)
    progress = (vx * psi.cos() - vy * psi.sin()) / (1 - curvature * lateral).clamp_min(0.1)
    dpsi = rate - curvature * progress
    dynamics = torch.stack((dvx, dbeta, drate, de, dpsi), dim=1)
    return torch.cat((dynamics, states.new_zeros((len(states), 10))), dim=1)


def residual(q, states, actions, sigma=(0.0,) * 5):
    """Fixed-action partials of Q, differentiable in actions AND critic parameters.

    Use a fresh coordinate leaf independent of the policy input so dQ/ds excludes
    (dQ/da)(dπ/ds). The original action and all mixed partials stay connected.
    """
    s = states.detach().clone().requires_grad_(True)
    values = q(s, actions)
    if values.shape != (len(s), 1):
        raise ValueError("critic must return one column per state")
    # A constant or action-only test field also has a well-defined zero partial.
    grad = autograd.grad(values.sum() + 0.0 * s.sum(), s, create_graph=True)[0]
    convection = (grad[:, : S.TAU] * drift(s, actions)).sum(dim=1)
    result = convection - grad[:, S.TAU]
    for i, amplitude in enumerate(sigma):
        if amplitude and grad[:, i].requires_grad:
            row = autograd.grad(grad[:, i].sum(), s, create_graph=True, allow_unused=True)[0]
            if row is not None:  # Affine functions have zero Hessian.
                result = result + 0.5 * amplitude**2 * row[:, i]
    return result[:, None]


def collocation(states, cfg):
    """Bias replay interiors toward both failure surfaces while preserving road context."""
    proximity = (states[:, S.LATERAL].abs() / cfg.lateral_limit).clamp(0, 1)
    slow = (cfg.min_speed / states[:, S.VX].clamp_min(cfg.min_speed)).clamp(0, 1)
    weights = 1 + cfg.edge_bias * torch.maximum(proximity, slow).square()
    return states[torch.multinomial(weights, cfg.physics_batch, replacement=True)]


def boundaries(interior, cfg):
    """Evaluate terminal-safe, left, right and speed surfaces separately."""
    terminal, left, right, slow = (interior.clone() for _ in range(4))
    terminal[:, S.TAU] = 0.0
    left[:, S.LATERAL] = -cfg.lateral_limit
    right[:, S.LATERAL] = cfg.lateral_limit
    slow[:, S.VX] = cfg.min_speed
    return terminal, torch.cat((left, right, slow))
