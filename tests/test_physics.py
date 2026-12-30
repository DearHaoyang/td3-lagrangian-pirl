import math

import pytest
import torch

from td3_pirl.environment import outcome
from td3_pirl.physics import S, boundaries, drift, residual


def test_layout_and_all_coefficients(states, actions):
    assert (S.VX, S.BETA, S.YAW_RATE, S.LATERAL, S.HEADING, S.TAU) == (0, 1, 2, 3, 4, 15)
    spatial = drift(states, actions)
    assert spatial.shape == (2, 15)
    assert not spatial[:, 5:].any()
    expected = torch.cat([spatial, -torch.ones(2, 1)], 1)
    for i in range(16):

        def basis(s, a, index=i):
            return s[:, index : index + 1]

        torch.testing.assert_close(residual(basis, states, actions), expected[:, i : i + 1])


def test_closed_form_straight_and_throttle_derivative():
    s = torch.zeros((1, 16), dtype=torch.double)
    s[0, 0] = 20
    a = torch.tensor([[0.0, 0.73]], requires_grad=True, dtype=torch.double)
    f = drift(s, a)
    drive = 550 * 3.45 * 0.919 / 0.34
    assert f[0, 0].item() == pytest.approx((0.73 * drive - 50 - 0.5 * 400) / 1265)
    assert not f[:, 1:].any()
    r = residual(lambda x, u: 2 * x[:, 0:1] + 7 * x[:, 15:16], s, a)
    assert r.item() == pytest.approx(2 * f[0, 0].item() - 7)
    assert torch.autograd.grad(r.sum(), a)[0][0, 1].item() == pytest.approx(2 * drive / 1265)


def test_nonlinear_slip_and_heading(states, actions):
    s, a = states[:1].double(), actions[:1].double()
    vx, beta, r, e, psi, x, y = s[0, :7].tolist()
    vy = vx * math.tan(beta)
    steer = math.radians(70) * a[0, 0].item()
    fyf = 16000 * math.sin(1.2 * math.atan(5.579 * (steer - math.atan((vy + 1.34 * r) / vx))))
    fyr = 16000 * math.sin(1.2 * math.atan(7.579 * math.atan((1.30 * r - vy) / vx)))
    dvy = (fyr + fyf * math.cos(steer)) / 1265 - vx * r
    f = drift(s, a)[0]
    h = 1e-6
    beta_diff = (
        math.atan2(vy + h * dvy, vx + h * f[0].item())
        - math.atan2(vy - h * dvy, vx - h * f[0].item())
    ) / (2 * h)
    assert f[1].item() == pytest.approx(beta_diff)
    assert f[2].item() == pytest.approx((1.34 * fyf * math.cos(steer) - 1.30 * fyr) / 2093)
    assert f[3].item() == pytest.approx(vx * math.sin(psi) + vy * math.cos(psi))
    k = 2 * y / (x * x + y * y)
    assert f[4].item() == pytest.approx(
        r - k * (vx * math.cos(psi) - vy * math.sin(psi)) / (1 - k * e)
    )


def test_fixed_action_partial_keeps_mixed_parameter_path(states):
    s = states.double().requires_grad_()
    theta = torch.tensor(0.05, dtype=torch.double, requires_grad=True)
    a = torch.stack([theta * s[:, 15], s[:, 0] / 40], 1)
    # Q=τa0, a0=θτ. Partial gives -θτ, a total derivative would give -2θτ.
    r = residual(lambda x, u: x[:, 15:] * u[:, :1], s, a)
    torch.testing.assert_close(r, -a[:, :1])
    torch.testing.assert_close(torch.autograd.grad(r.sum(), theta)[0], -s[:, 15].sum())


def test_diagonal_diffusion_with_mixed_action_hessian(states, actions):
    s = states.double()
    u = actions.double().requires_grad_()
    sigma = (0.31, 0.2, 0.13, 0.07, 0.42)
    coeff = torch.arange(1.0, 6.0, dtype=torch.double)

    def q(x, a):
        return a[:, :1] * (x[:, :5].square() * coeff).sum(1, keepdim=True) + x[:, 15:].square()

    correction = residual(q, s, u, sigma) - residual(q, s, u)
    c = sum((i + 1) * v * v for i, v in enumerate(sigma))
    torch.testing.assert_close(correction, c * u[:, :1])
    torch.testing.assert_close(
        torch.autograd.grad(correction.sum(), u)[0][:, 0], u.new_full((2,), c)
    )


def test_boundary_samples_match_outcome(states, cfg):
    terminal, unsafe = boundaries(states, cfg)
    assert all(outcome(x.numpy(), cfg) == (1.0, True, "survived") for x in terminal)
    assert all(outcome(x.numpy(), cfg)[0:2] == (0.0, True) for x in unsafe)
    assert torch.equal(terminal[:, 5:15], states[:, 5:15])
    assert (states[:, 15] > 0).all()


def test_constant_field_and_low_speed_guard(states, actions):
    states[:, S.VX] = 0.0
    assert torch.isfinite(drift(states, actions)).all()
    result = residual(lambda x, a: x.new_ones((len(x), 1)), states, actions, (0.1,) * 5)
    assert torch.equal(result, torch.zeros_like(result))
