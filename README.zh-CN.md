# TD3-Lagrangian-PIRL · 2.0.0

[English](README.md) · [数学推导](docs/algorithm.md) · [运行指南](docs/usage.md) · [版本记录](CHANGELOG.md)

本项目基于 [Xi、Xie、Yang 的 ITSC 2025 论文](https://doi.org/10.1109/ITSC60802.2025.11423639)，用 PyTorch 实现 MapC 漂移和 Town02 过弯的有限时域控制。2.0.0 重写了物理约束、乘子更新与 CARLA 控制接口，未发布新训练结果。

## 算法与控制

车辆需要在剩余时间内保持在横向走廊内，纵向速度高于下限。安全到时记 1，越界或低速记 0。两个 Critic 都使用时序差分、PDE 残差和边界损失。Actor 最大化 Q1，同时约束 PDE 残差的均方值。残差反映局部车辆模型与价值函数的一致性，不能直接给出事故概率上界。

| 模式 | 实现 |
| --- | --- |
| 连续，默认 | 策略直接输出有界转向和油门，执行时保留网格之间的取值。 |
| 离散 | 在 5 × 5 个转向与油门组合上学习类别分布，策略梯度对全部 25 个动作精确求和。 |
| `--no-lagrangian` | 保留两个 Critic 的物理损失，关闭 Actor 的拉格朗日约束，两种动作模式都支持。 |

## 离线安装与检查

在仓库或源码包根目录执行。使用 Python 3.10 及以上版本，以下命令无需 CARLA。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
pirl-train --config configs/mapc.json --check
pirl-train --config configs/town02.json --mode discrete --check
```

## 连接 CARLA

CARLA 0.9.15 建议使用 x86-64 Linux 或 Windows 上的 CPython 3.10，客户端和服务端版本需一致。请先启动专用服务端，程序会载入对应地图。每次运行使用新的输出目录。

```bash
python -m pip install -e ".[carla]"
pirl-train --config configs/mapc.json --port 4000 --out runs/mapc
pirl-evaluate --checkpoint runs/mapc/episode-030000.pt --port 4000 --out runs/eval
pirl-plot --checkpoint runs/mapc/episode-030000.pt --initial runs/eval/initial.json --out runs/q1
```

评估统计完整回合中的安全到时比例。热图默认显示 Critic 原始值，`--normalize` 生成仅对当前网格有效的相对色标。[运行指南](docs/usage.md) 给出随机种子、续训、对照模式、日志和绘图的具体用法。

## 目录和来源

- 新版源码、配置和离线测试分别在 `src/td3_pirl/`、`configs/` 和 `tests/`。
- [原版本](https://github.com/DearHaoyang/td3-lagrangian-pirl/tree/e64fbe0a6f12eed33da6f8b20cde38bd843052d1) 保留原 README。Git 分支中的 `pirl_carla*`、`environment.yml` 属于历史归档。新版仅使用其中的 MapC 道路文件，检查点加载器只接受 v2 格式。
- 漂移任务与物理信息强化学习基线来自 [DQN-PIRL](https://arxiv.org/abs/2409.03160)，双 Critic、延迟策略更新与目标策略平滑来自 [TD3](https://proceedings.mlr.press/v80/fujimoto18a.html)。
- 项目新增代码沿用 [Apache-2.0](LICENSE)。上游 MIT 许可、版权及地图来源见 [NOTICE](NOTICE) 和[来源核对](docs/sources.md)。
