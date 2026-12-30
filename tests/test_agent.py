from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from td3_pirl.agent import Agent, frozen, optimize, td_target
from td3_pirl.controls import candidates, expectation
from td3_pirl.dual import Dual, strength


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_real_actor_penalty_gradient_and_finite_difference(cfg, states, mode):
    torch.manual_seed(8)
    agent = Agent(replace(cfg, action_mode=mode, sigma=(0.1, 0.2, 0.1, 0.1, 0.3))).double()
    states = states.double()
    params = tuple(agent.actor.parameters())
    with frozen(agent.critics):
        full, g, main, penalty = agent.actor_loss(states, states, 0.6)
        assert g.item() > 0
        base_grad = torch.autograd.grad(main, params, retain_graph=True)
        extra_grad = torch.autograd.grad(penalty, params, retain_graph=True)
        total_grad = torch.autograd.grad(full, params)
        assert sum(x.abs().sum() for x in extra_grad) > 1e-10
        for total, base, extra in zip(total_grad, base_grad, extra_grad, strict=True):
            torch.testing.assert_close(total - base, extra, rtol=1e-8, atol=1e-12)
        # Independent central difference of the largest output-bias derivative.
        idx = int(extra_grad[-1].abs().argmax())
        bias = params[-1]
        origin = bias[idx].item()
        h = 1e-5

        def perturbed(offset):
            with torch.no_grad():
                bias[idx] = origin + offset
            return agent.actor_loss(states, states, 0.6)[3].item()

        try:
            numerical = (perturbed(h) - perturbed(-h)) / (2 * h)
        finally:
            with torch.no_grad():
                bias[idx] = origin
        assert extra_grad[-1][idx].item() == pytest.approx(numerical, rel=1e-5, abs=1e-10)
    assert all(p.grad is None and p.requires_grad for p in agent.critics.parameters())


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_both_critic_physics_gradients_and_no_actor_leak(cfg, batch, mode):
    torch.manual_seed(9)
    agent = Agent(
        replace(cfg, action_mode=mode, pde_weight=1.0, boundary_weight=0.0, target_noise=0.0)
    )
    loss, _ = agent.critic_loss(batch, batch.state)
    td = sum(
        (q(batch.state, batch.action) - agent.targets(batch)).square().mean() for q in agent.critics
    )
    (loss - td).backward()
    for critic in agent.critics:
        assert sum(p.grad.abs().sum() for p in critic.parameters()) > 0
    assert all(p.grad is None for p in agent.actor.parameters())
    assert all(not p.requires_grad for p in agent.target_critics.parameters())


def test_delays_without_optimizer_steps(cfg, batch, monkeypatch):
    agent = Agent(cfg)
    critic, actor, targets = Mock(), Mock(), Mock()
    monkeypatch.setattr(agent.critic_opt, "step", critic)
    monkeypatch.setattr(agent.actor_opt, "step", actor)
    monkeypatch.setattr(agent, "soft_update", targets)
    before = [p.detach().clone() for p in agent.parameters()]
    assert "actor_loss" not in agent.update(batch)
    metrics = agent.update(batch)
    assert metrics["penalty"] == pytest.approx(
        metrics["dual_before"] * (metrics["residual_mse"] - cfg.epsilon)
    )
    assert actor.call_count == targets.call_count == 1 and critic.call_count == 2
    assert metrics["actor_grad_norm"] > 0 and metrics["critic_grad_norm"] > 0
    for p, old in zip(agent.parameters(), before, strict=True):
        assert torch.equal(p, old)


def test_grid_expectation_not_squared_mean(cfg, states):
    agent = Agent(replace(cfg, action_mode="discrete"))
    x, u, p = candidates(agent.actor, states, "discrete")
    assert x.shape == (50, 16)
    assert p.shape == (2, 25)
    torch.testing.assert_close(p.sum(1), torch.ones(2))
    assert torch.all(expectation(u[:, :1].square(), p) > expectation(u[:, :1], p).square())


def test_terminal_target_and_bootstrap():
    r = torch.tensor([[1.0], [0.0], [0.0]])
    mask = torch.tensor([[True], [True], [False]])
    target = td_target(r, mask, torch.tensor([[5.0], [0.9], [0.73]]))
    torch.testing.assert_close(target, torch.tensor([[1.0], [0.0], [0.73]]))


def test_projected_ascent_can_recover_from_both_bounds(cfg):
    cfg = replace(cfg, dual_lr=1.0, dual_ema=0.0, dual_clip=2.0, dual_max=2.0)
    d = Dual(1.0)
    d.advance(1e300, 1.0, cfg)
    assert d.value == 2.0
    d.advance(0.0, 1.0, cfg)
    assert d.value == 1.8
    d.value = 0.0
    d.advance(0.0, 1.0, cfg)
    assert d.value == 0.0
    d.advance(0.6, 0.5, cfg)
    assert d.value == pytest.approx(0.2)
    old = d.value, d.average
    d.advance(3.0, 0.0, cfg)
    for bad in (float("inf"), float("nan"), -1.0):
        with pytest.raises(FloatingPointError):
            d.advance(bad, 1.0, cfg)
    assert (d.value, d.average) == old


def test_decay_and_disabled(cfg, states):
    assert strength(cfg, 10**9) == 1.0
    schedule = replace(cfg, decay_start=2, decay_end=6, decay_floor=0.2)
    assert [strength(schedule, k) for k in (0, 2, 4, 6, 8)] == pytest.approx(
        [1.0, 1.0, 0.6, 0.2, 0.2]
    )
    agent = Agent(replace(cfg, lagrangian=False))
    assert strength(agent.cfg, 0) == agent.dual.value == 0.0
    total, g, main, penalty = agent.actor_loss(states, states, 0.0)
    assert g is None and total is main and penalty.item() == 0.0


def test_nonfinite_aborts_before_optimizer_step(cfg, monkeypatch):
    agent = Agent(cfg)
    step = Mock()
    monkeypatch.setattr(agent.actor_opt, "step", step)
    with pytest.raises(FloatingPointError):
        optimize(torch.tensor(float("nan")), agent.actor, agent.actor_opt, 1.0)
    step.assert_not_called()


def test_target_clipping_keeps_raw_critics(cfg, batch):
    agent = Agent(replace(cfg, target_noise=0.0))
    for q in agent.target_critics:
        for p in q.parameters():
            p.zero_()
        q.model[-1].bias.fill_(1.4)
    assert agent.targets(batch).tolist() == [[1.0], [1.0]]
    agent.target_critics[0].model[-1].bias.fill_(-0.5)
    assert agent.targets(batch).tolist() == [[0.0], [1.0]]
    assert agent.target_critics[0](batch.state, batch.action)[0].item() == -0.5


def test_clipped_target_noise_and_polyak(cfg, states):
    agent = Agent(cfg)
    _, a, _ = candidates(agent.actor, states, "continuous")
    _, noisy, _ = candidates(agent.actor, states, "continuous", noise=1e5, clip=0.2)
    assert ((noisy - a).abs() <= a.new_tensor([0.160001, 0.040001])).all()
    assert (noisy >= a.new_tensor([-0.8, 0.6])).all() and (noisy <= a.new_tensor([0.8, 1.0])).all()
    actor = next(agent.actor.parameters())
    target = next(agent.target_actor.parameters())
    target.zero_()
    agent.soft_update()
    torch.testing.assert_close(target, cfg.polyak * actor)


def test_ema_and_zero_floor(cfg):
    schedule = replace(cfg, dual_ema=0.5, dual_lr=0.1, decay_start=1, decay_end=3, decay_floor=0.0)
    d = Dual(1.0)
    d.advance(0.6, strength(schedule, 1), schedule)
    d.advance(0.0, strength(schedule, 2), schedule)
    assert d.average == pytest.approx(0.1)
    assert d.value == pytest.approx(1.045)
    d.advance(6.0, strength(schedule, 3), schedule)
    assert d.value == pytest.approx(1.045)


def test_invalid_gradients_abort_before_step(cfg, monkeypatch):
    agent = Agent(cfg)
    step = Mock()
    monkeypatch.setattr(agent.actor_opt, "step", step)
    # Finite forward value with an infinite local derivative.
    p = next(agent.actor.parameters())
    loss = (p - p.detach()).sqrt().sum()
    with pytest.raises(RuntimeError, match="non-finite"):
        optimize(loss, agent.actor, agent.actor_opt, 1.0)
    step.assert_not_called()
