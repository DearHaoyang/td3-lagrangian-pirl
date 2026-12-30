"""Offline value slices from a v2 evaluation state and a matching checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import runtime
from .agent import Agent
from .controls import GRID, scale_action
from .physics import STATE_DIM, S


def relative_scale(values):
    raw = np.asarray(values, dtype=np.float64)
    if not np.isfinite(raw).all() or raw.size == 0:
        raise ValueError("expected finite grid")
    low, high = raw.min(), raw.max()
    return np.zeros_like(raw) if low == high else (raw - low) / (high - low)


@torch.no_grad()
def value_grid(agent, state, beta_deg, rate_deg_s):
    """Rows are yaw rates, columns are sideslip angles. Use the evaluation policy."""
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
        raise ValueError("invalid state slice")
    beta, rate = np.meshgrid(beta_deg, rate_deg_s, indexing="xy")
    s = np.tile(state, (beta.size, 1))
    s[:, S.BETA] = np.radians(beta.ravel())
    s[:, S.YAW_RATE] = np.radians(rate.ravel())
    states = torch.as_tensor(s, device=agent.device)
    mode = agent.cfg.action_mode
    logits = agent.actor(states)
    if mode == "discrete":
        a = states.new_tensor(GRID)[logits.argmax(1)]
    else:
        a = scale_action(logits.tanh())
    q1, q2 = (q(states, a).cpu().numpy().reshape(beta.shape) for q in agent.critics)
    if not np.isfinite(q1).all() or not np.isfinite(q2).all():
        raise FloatingPointError("nonfinite Q grid")
    return {"q1": q1, "q2": q2, "min_q": np.minimum(q1, q2)}


def render(out, grid, beta, rate, key, normalize):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = grid[key]
    if normalize:
        display = relative_scale(raw)
        label = f"Relative {key} (per-grid min–max)"
        lower, upper = 0.0, 1.0
    else:
        display = raw
        label = f"Raw critic value ({key})"
        lower, upper = None, None
    fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    try:
        im = ax.pcolormesh(
            beta, rate, display, cmap="viridis", shading="nearest", vmin=lower, vmax=upper
        )
        fig.colorbar(im, ax=ax, label=label)
        ax.set(
            xlabel="Sideslip angle [deg]",
            ylabel="Yaw rate [deg/s]",
            title=f"Policy action slice · {key}",
        )
        fig.savefig(out / "heatmap.png", dpi=160)
    finally:
        plt.close(fig)
    return display


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--initial", type=Path, required=True, help="initial.json from pirl-evaluate"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--value", choices=("q1", "q2", "min_q"), default="q1")
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--beta", type=float, nargs=2, metavar=("LOW", "HIGH"))
    parser.add_argument("--yaw-rate", type=float, nargs=2, metavar=("LOW", "HIGH"))
    parser.add_argument("--bins", type=int, default=51)
    args = parser.parse_args(argv)
    data, cfg = runtime.load_checkpoint(args.checkpoint)
    initial = json.loads(args.initial.read_text(encoding="utf-8"))
    if initial.get("schema") != runtime.SCHEMA or initial.get(
        "checkpoint_sha256"
    ) != runtime.file_digest(args.checkpoint):
        parser.error("state and checkpoint do not match")
    beta_limits = args.beta or ((-50.0, 0.0) if cfg.scenario == "mapc" else (-15.0, 15.0))
    rate_limits = args.yaw_rate or ((30.0, 90.0) if cfg.scenario == "mapc" else (-60.0, 60.0))
    if (
        not 2 <= args.bins <= 301
        or not -90 < beta_limits[0] < beta_limits[1] < 90
        or not np.isfinite(rate_limits).all()
        or rate_limits[0] >= rate_limits[1]
    ):
        parser.error("invalid grid: require 2–301 bins, increasing limits, |beta| < 90")
    beta = np.linspace(beta_limits[0], beta_limits[1], args.bins)
    rate = np.linspace(rate_limits[0], rate_limits[1], args.bins)
    agent = Agent(cfg)
    agent.load_state_dict(data["networks"])
    agent.eval()
    grid = value_grid(agent, initial["state"], beta, rate)
    args.out.mkdir(parents=True, exist_ok=False)
    display = render(args.out, grid, beta, rate, args.value, args.normalize)
    raw = grid[args.value]
    np.savez_compressed(
        args.out / "values.npz",
        beta_deg=beta,
        yaw_rate_deg_s=rate,
        display=display,
        state=initial["state"],
        **grid,
    )
    runtime.write_json(
        args.out / "slice.json",
        {
            **initial,
            "value": args.value,
            "normalization": "per_grid_min_max" if args.normalize else "none",
            "raw_min": float(raw.min()),
            "raw_max": float(raw.max()),
            "rows": "yaw_rate_deg_s",
            "columns": "beta_deg",
        },
    )


if __name__ == "__main__":
    main()
