# Running version 2

[English README](../README.md) · [中文说明](../README.zh-CN.md) · [Equations](algorithm.md)

## Install and check offline

Run from the root of the v2 source distribution or branch. The Python package uses the `src` layout. The source distribution includes the presets and road file. The wheel contains the Python package and license files.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m compileall -q src tests
ruff check src tests
ruff format --check src tests
python -m pytest -q -W error
pirl-train --config configs/mapc.json --check
pirl-train --config configs/town02.json --mode discrete --check
```

In PowerShell, activate with `.venv\Scripts\Activate.ps1`. The runtime dependencies are declared in [pyproject.toml](../pyproject.toml). For a runtime-only install, use `python -m pip install -r requirements.txt`. Each entry point also works as `python -m td3_pirl.train`, `python -m td3_pirl.evaluate` or `python -m td3_pirl.plot`. Use `--help` for the option list.

The offline tests use synthetic tensors, analytic derivatives and command spies. They check actor gradient increments against central differences in both modes, isolate critic gradients, verify terminal precedence, test multiplier projection and exercise replay, RNG and checkpoint round trips. The update-order test replaces optimizer steps and verifies unchanged network parameters. Offline validation does not require trained weights or a CARLA client.

## Server and scenario

The [CARLA 0.9.15 Python wheels](https://pypi.org/project/carla/0.9.15/#files) support CPython 3.10 on x86-64 Linux and Windows. For this setup, install the matching [server](https://carla.readthedocs.io/en/0.9.15/start_quickstart/) separately. Start a dedicated server, for example on Linux.

```bash
python -m pip install -e ".[carla]"
./CarlaUE4.sh -carla-rpc-port=4000
```

Run the server command from the CARLA installation. Run the following commands in another terminal from the project root with the same Python environment. The client checks version equality. It generates a world from the MapC file or loads Town02. This replaces the active world on the selected server. The adapter sets synchronous stepping, spawns an Audi TT per reset and restores the loaded world's settings on close.

| Preset | Initial condition | Horizon at 0.05 s | Failure surfaces |
| --- | --- | --- | --- |
| [MapC](../configs/mapc.json) | Before the corner, 30 m/s, sideslip −25° to −20°, yaw rate 50 to 70°/s | 80–120 ticks | absolute lateral error ≥ 8 m or forward speed ≤ 5 m/s |
| [Town02](../configs/town02.json) | Start of the turn, 5–15 m/s, zero lateral speed and yaw rate | 1–100 ticks | absolute lateral error ≥ 1 m or forward speed ≤ 0.5 m/s |

The adapter initializes velocity, ticks once, and uses the observed state. The horizon counts subsequent controlled ticks. Evaluation uses the same reset distribution as training, with a separate seed and no exploration.

## Train and resume

```bash
pirl-train --config configs/mapc.json --seed 1 --device cpu --episodes 500 --out runs/m1
pirl-train --resume runs/m1/episode-000500.pt --episodes 1000 --out runs/m1-next
pirl-train --config configs/mapc.json --mode discrete --seed 1 --out runs/grid
pirl-train --config configs/town02.json --no-lagrangian --out runs/town-pirl
```

Run each command independently except the second, which continues the first. Use `--host` and `--port` to change `127.0.0.1:4000`. Pass `--device cuda` with a CUDA-capable PyTorch build. CPU is the default. `--out` must be a new directory. `--check` validates the plan without connecting to CARLA or creating a run.

- `--episodes` is the final episode number for training and the number of fresh episodes for evaluation. Resume starts at the next episode. Supply the original device type, source, map and CARLA version. Run settings come from the checkpoint.
- `run.json` records resolved settings, effective episode range, source and map hashes, package versions, device, simulator versions and the parent checkpoint hash when resuming.
- `episodes.jsonl` records reset seed, horizon, ticks, outcome, reward, truncation and multiplier. `updates.jsonl` records critic loss components per gradient step. Delayed steps add the actor objective, residual MSE, scaled penalty, multiplier before and after ascent, signed filtered gap and pre-clipping gradient norms. A disabled actor constraint has null residual MSE.
- `episode-NNNNNN.pt` is saved atomically at `save_every` and on the final episode. It includes online and target networks, both Adam states, replay ring and insertion count, multiplier and filter, update counters, Python RNG, independent NumPy generators and PyTorch RNG states. Only complete episode boundaries are restart points. Resume into a fresh directory to preserve earlier logs.
- For a repeat run, keep the seed and configuration, reuse the software and hardware versions in `run.json`, and give the output a new name. Save the exact Python environment with `python -m pip freeze --exclude-editable > runs/m1/packages.txt`. Deterministic learner settings do not capture server physics state or eliminate cross-platform variation.

## Evaluate and plot

```bash
pirl-evaluate --checkpoint runs/m1-next/episode-001000.pt --episodes 100 --seed 101 --out runs/eval
pirl-plot --checkpoint runs/m1-next/episode-001000.pt --initial runs/eval/initial.json --value q1 --out runs/raw
pirl-plot --checkpoint runs/m1-next/episode-001000.pt --initial runs/eval/initial.json --value min_q --normalize --bins 61 --beta -50 0 --yaw-rate 30 90 --out runs/relative
```

Only evaluation connects to CARLA. Evaluation defaults to 100 episodes and the training seed plus one modulo $2^{32}$. The discrete policy uses its most probable command at evaluation. A truncated or incomplete evaluation stops before summarization.

| Artifact | Interpretation |
| --- | --- |
| `evaluation.jsonl`, `trajectory.jsonl` | Per-episode outcomes and per-tick state, applied control, successor and reward |
| `summary.json` | `empirical_survival` equals complete surviving episodes divided by all complete evaluation episodes. Counts identify the denominator and failure categories. |
| `initial.json` | First evaluation state with the checkpoint digest. Plotting holds all coordinates except sideslip and yaw rate fixed. |
| `values.npz` | Numeric arrays `q1`, `q2`, `min_q`, `display`, `state`, `beta_deg` and `yaw_rate_deg_s`. Load with `numpy.load(path, allow_pickle=False)`. |
| `slice.json`, `heatmap.png` | Raw extrema, normalization choice, axis order and labeled color map. Rows are yaw rate, columns are sideslip. |

Raw critic outputs can fall outside $[0,1]$. With `--normalize` the displayed scalar is $(q-q_{\min})/(q_{\max}-q_{\min})$ for that slice, or zero for a constant grid. Per-grid normalization discards absolute scale. The heatmap has no empirical probability interpretation.

## Settings reference

Copy a preset and change fields from [Config](../src/td3_pirl/config.py). Missing fields use that class's defaults. Unknown fields, inconsistent ranges and nonfinite parameters fail validation. Map paths are relative to the working directory.

| Group | Fields and interpretation |
| --- | --- |
| Scenario | `scenario`, `map_file`, `dt` in seconds, integer `horizon_min` and `horizon_max`, `lateral_limit` and `preview_spacing` in metres, `min_speed` in m/s |
| Policy | `action_mode`, `hidden`, `exploration` as normalized Gaussian standard deviation or discrete uniform-action probability, `target_noise` and `noise_clip` in continuous normalized coordinates |
| Run | `seed`, `episodes`, `save_every`, `capacity`, `warmup` in transitions, `batch_size`, `physics_batch` |
| TD3 | `actor_lr`, `critic_lr`, `grad_clip`, `polyak` as the online mixing fraction, `policy_delay` in critic updates |
| Physics | `pde_weight`, `boundary_weight`, `edge_bias`, `sigma` in state units per square root second for the first five coordinates |
| Dual | `lagrangian`, `epsilon` in residual squared units, `dual_lr`, `dual_init`, `dual_max`, `dual_clip` for the signed gap, `dual_ema` as the weight of the previous average |
| Decay | `decay_start` and `decay_end` in actor updates, `decay_floor` in [0,1]. A floor of one disables decay. Set the end strictly after the start to enable it. |

## 中文操作提示

1. 从源码根目录安装，离线检查使用 `--check`。实际仿真另开专用 CARLA 服务端，客户端会切换地图。旧版 `environment.yml` 只供历史代码参考。
2. `--mode discrete` 选择离散动作，`--no-lagrangian` 单独关闭 Actor 约束。两项可以组合使用。配置缺省值见 `Config`，运行时最终取值见 `run.json`。
3. `--resume` 从检查点下一回合开始，训练的 `--episodes` 表示最终回合编号。新目录保留续训日志和父检查点摘要，旧目录保持不变。
4. `summary.json` 统计完整评估回合的安全到时比例。`pirl-plot` 离线读取同一检查点与 `initial.json`，默认保存原始 Q 图，`--normalize` 只改变显示数据。比较绝对值时读取 `values.npz` 的原始数组。
