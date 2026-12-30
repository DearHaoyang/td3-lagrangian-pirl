"""Physics-informed TD3 and a categorical grid control variant."""

from contextlib import contextmanager
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.optim import Adam

from .controls import GRID, HIGH, LOW, candidates, command, expectation, scale_action
from .dual import Dual, strength
from .networks import Network
from .physics import boundaries, collocation, residual


@contextmanager
def frozen(module):
    flags = [p.requires_grad for p in module.parameters()]
    module.requires_grad_(False)
    try:
        yield
    finally:
        for p, flag in zip(module.parameters(), flags, strict=True):
            p.requires_grad_(flag)


def optimize(loss, module, optimizer, limit):
    optimizer.zero_grad(set_to_none=True)
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite objective")
    loss.backward()
    norm = nn.utils.clip_grad_norm_(module.parameters(), limit, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return norm.item()


def td_target(reward, terminated, continuation):
    """Undiscounted one-shot reward. External truncation is not termination."""
    return torch.where(terminated.bool(), reward, reward + continuation)


class Agent(nn.Module):
    def __init__(self, cfg, device="cpu"):
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(device)
        self.actor = Network(cfg)
        self.critics = nn.ModuleList([Network(cfg, critic=True) for _ in range(2)])
        self.target_actor = deepcopy(self.actor).requires_grad_(False)
        self.target_critics = deepcopy(self.critics).requires_grad_(False)
        self.to(self.device)
        self.actor_opt = Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = Adam(self.critics.parameters(), lr=cfg.critic_lr)
        self.dual = Dual(cfg.dual_init if cfg.lagrangian else 0.0)
        self.updates = 0
        self.actor_updates = 0

    @torch.no_grad()
    def act(self, state, rng=None, *, warmup=False):
        """Use deterministic controls when no exploration generator is supplied."""
        mode = self.cfg.action_mode
        if warmup:
            if rng is None:
                raise ValueError("warmup needs an exploration generator")
            if mode == "discrete":
                return int(rng.integers(len(GRID)))
            return rng.uniform(LOW, HIGH).astype(np.float32)
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device)[None]
        output = self.actor(s)[0]
        if not torch.isfinite(output).all():
            raise FloatingPointError("nonfinite policy output")
        if mode == "discrete":
            if rng is None:
                return int(output.argmax())
            if rng.random() < self.cfg.exploration:
                return int(rng.integers(len(GRID)))
            prob = output.softmax(0).cpu().numpy().astype(np.float64)
            return int(rng.choice(len(GRID), p=prob / prob.sum()))
        unit = output.tanh()
        if rng is not None:
            unit = unit + unit.new_tensor(rng.normal(0.0, self.cfg.exploration, 2))
        return command(scale_action(unit.clamp(-1.0, 1.0)).cpu().numpy(), mode)

    @torch.no_grad()
    def targets(self, batch):
        cfg = self.cfg
        s, a, w = candidates(
            self.target_actor,
            batch.next_state,
            cfg.action_mode,
            noise=cfg.target_noise,
            clip=cfg.noise_clip,
        )
        q1, q2 = (q(s, a) for q in self.target_critics)
        # The finite-horizon binary return bounds the continuation target only.
        continuation = torch.minimum(q1, q2).clamp(0.0, 1.0)
        return td_target(batch.reward, batch.terminated, expectation(continuation, w))

    def critic_loss(self, batch, interior):
        cfg = self.cfg
        target = self.targets(batch)
        with torch.no_grad():
            s, a, w = candidates(self.actor, interior, cfg.action_mode)
            terminal, unsafe = boundaries(interior, cfg)
            b, u, p = candidates(self.actor, torch.cat((terminal, unsafe)), cfg.action_mode)
        td = pde = boundary = target.new_zeros(())
        for q in self.critics:
            td = td + (q(batch.state, batch.action) - target).square().mean()
            if cfg.pde_weight:
                pde = pde + expectation(residual(q, s, a, cfg.sigma).square(), w).mean()
            if cfg.boundary_weight:
                values = q(b, u).reshape_as(p)
                k = len(terminal)
                boundary = boundary + expectation((values[:k] - 1).square(), p[:k]).mean()
                boundary = boundary + expectation(values[k:].square(), p[k:]).mean()
        loss = td + cfg.pde_weight * pde + cfg.boundary_weight * boundary
        return loss, {
            "td_sum": td.item(),
            "critic_pde_sum": pde.item(),
            "boundary_sum": boundary.item(),
            "critic_loss": loss.item(),
        }

    def actor_loss(self, states, interior, weight):
        """Caller freezes critics. No action, Q derivative or dynamics detachment."""
        cfg = self.cfg
        q = self.critics[0]
        s, a, w = candidates(self.actor, states, cfg.action_mode)
        main = -expectation(q(s, a), w).mean()
        if weight:
            x, u, p = candidates(self.actor, interior, cfg.action_mode)
            g = expectation(residual(q, x, u, cfg.sigma).square(), p).mean()
            penalty = weight * self.dual.value * (g - cfg.epsilon)
            return main + penalty, g, main, penalty
        return main, None, main, main.new_zeros(())

    @torch.no_grad()
    def soft_update(self):
        for online, target in (
            (self.actor, self.target_actor),
            (self.critics, self.target_critics),
        ):
            for src, dst in zip(online.parameters(), target.parameters(), strict=True):
                dst.lerp_(src, self.cfg.polyak)

    def update(self, batch):
        """One replay update. Both targets and the dual follow delayed policy steps."""
        cfg = self.cfg
        interior = collocation(batch.state, cfg)
        loss, metrics = self.critic_loss(batch, interior)
        metrics["critic_grad_norm"] = optimize(loss, self.critics, self.critic_opt, cfg.grad_clip)
        self.updates += 1
        if self.updates % cfg.policy_delay == 0:
            weight = strength(cfg, self.actor_updates)
            before = self.dual.value
            with frozen(self.critics):
                objective, g, main, penalty = self.actor_loss(batch.state, interior, weight)
                norm = optimize(objective, self.actor, self.actor_opt, cfg.grad_clip)
            measurement = None if g is None else g.detach().item()
            if measurement is not None:
                self.dual.advance(measurement, weight, cfg)
            self.soft_update()
            self.actor_updates += 1
            metrics.update(
                actor_loss=objective.item(),
                actor_main=main.item(),
                actor_grad_norm=norm,
                residual_mse=measurement,
                constraint_weight=weight,
                penalty=penalty.item(),
                dual_before=before,
                dual_after=self.dual.value,
                dual_gap_ema=self.dual.average,
            )
        metrics.update(updates=self.updates, actor_updates=self.actor_updates)
        return metrics
