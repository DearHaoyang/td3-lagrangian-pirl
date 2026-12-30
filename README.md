# TD3-Lagrangian-PIRL · 2.0.0

[简体中文](README.zh-CN.md) · [Algorithm](docs/algorithm.md) · [Usage](docs/usage.md) · [Changes](CHANGELOG.md)

A PyTorch implementation of finite-horizon driving control for MapC and Town02, based on [Xi, Xie and Yang, ITSC 2025](https://doi.org/10.1109/ITSC60802.2025.11423639). Version 2 implements the algorithm with a differentiable physics constraint, a bounded multiplier and a shared CARLA interface. This release contains no new training results.

## What the controller optimizes

The policy seeks to stay inside a lateral corridor and above a minimum forward speed for the remaining horizon. Each episode returns one on survival and zero on failure. Both critics combine temporal-difference, PDE and boundary losses. The actor maximizes Q1 subject to a bound on the mean squared PDE residual. The residual measures consistency with the local vehicle model. It does not bound the probability of a crash.

| Mode | Policy and control |
| --- | --- |
| Continuous, default | Two bounded outputs directly control steering and throttle. |
| Discrete | A categorical policy uses the 25 steering–throttle pairs. Policy gradients use the exact sum over the grid. |
| `--no-lagrangian` | Keeps both physics-informed critics and disables the actor constraint in either mode. |

## Offline setup

From the repository or source package root, use Python 3.10 or newer. These commands run without a simulator.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
pirl-train --config configs/mapc.json --check
pirl-train --config configs/town02.json --mode discrete --check
```

## With CARLA

For CARLA 0.9.15 use CPython 3.10 on x86-64 Linux or Windows and a matching server. Start a dedicated server first. The adapter loads the selected world. Each command writes to a new directory.

```bash
python -m pip install -e ".[carla]"
pirl-train --config configs/mapc.json --port 4000 --out runs/mapc
pirl-evaluate --checkpoint runs/mapc/episode-030000.pt --port 4000 --out runs/eval
pirl-plot --checkpoint runs/mapc/episode-030000.pt --initial runs/eval/initial.json --out runs/q1
```

Evaluation reports the fraction of complete episodes that survive. Heatmaps show raw critic values by default. Use `--normalize` for a relative scale specific to one grid. The [run guide](docs/usage.md) covers seeding, resume, alternative modes, logs and plot data.

## Source and provenance

- `src/td3_pirl/`, `configs/` and `tests/` contain the v2 implementation, presets and offline checks.
- The [original revision](https://github.com/DearHaoyang/td3-lagrangian-pirl/tree/e64fbe0a6f12eed33da6f8b20cde38bd843052d1) preserves the previous README. In the Git checkout, `pirl_carla*` and `environment.yml` remain historical. The only input v2 takes from those directories is the MapC road file. The v2 loader accepts only its own checkpoint schema.
- [DQN-PIRL](https://arxiv.org/abs/2409.03160) supplies the drifting task and physics-informed learning baseline. [TD3](https://proceedings.mlr.press/v80/fujimoto18a.html) supplies twin critics, delayed updates and target policy smoothing.
- Project contributions use [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [third-party sources](docs/sources.md) for the upstream MIT notices and map provenance.
