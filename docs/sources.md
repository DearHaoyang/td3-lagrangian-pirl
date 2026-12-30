# Sources and attribution

| Component | Source | Scope |
| --- | --- | --- |
| TD3-Lagrangian-PIRL | H. Xi, S. Xie, Y. Yang, [Continuous Drifting Control Based on Maximal Safety Probability Learning with TD3 and Lagrangian](https://doi.org/10.1109/ITSC60802.2025.11423639), ITSC 2025 | Finite-horizon objective, residual-constrained actor and physics-informed critics |
| PIRL | H. Hoshino and Y. Nakahira, [Physics-informed RL for Maximal Safety Probability Estimation](https://arxiv.org/abs/2403.16391) | Binary terminal event and continuous-time generator |
| DQN-PIRL | H. Hoshino et al., [Autonomous Drifting Based on Maximal Safety Probability Learning](https://arxiv.org/abs/2409.03160), ITSC 2024 · [source](https://github.com/hoshino06/pirl_itsc2024/tree/ad4fad8d6bb69fc86b7271f8cc464c9e0feec091) | Archived DQN and environment code, scenario geometry, bicycle parameters, control grid, OpenDRIVE files · [MIT](../LICENSES/pirl_itsc2024-MIT.txt) |
| TD3 | S. Fujimoto, H. van Hoof, D. Meger, [Addressing Function Approximation Error in Actor-Critic Methods](https://proceedings.mlr.press/v80/fujimoto18a.html), ICML 2018 · [source](https://github.com/sfujim/TD3/blob/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16/TD3.py) | Archived twin-critic architecture and Q1 path · [MIT](../LICENSES/TD3-MIT.txt) |
| Track design | P. Cai et al., [drift_drl](https://github.com/caipeide/drift_drl/tree/9f3a125f76ac2c0415014a761a514a511553322c) | Track design credited by the [DQN-PIRL README](https://github.com/hoshino06/pirl_itsc2024/blob/ad4fad8d6bb69fc86b7271f8cc464c9e0feec091/README.md) · [MIT](../LICENSES/drift_drl-MIT.txt) |
| Simulator API | [CARLA 0.9.15](https://carla.readthedocs.io/en/0.9.15/python_api/) | Vehicle commands, angular velocity in degrees per second on the vehicle actor, waypoints and synchronous stepping |

## Repository checks

At revision `e64fbe0`, the blobs for `pirl_carla/rl_agent/PIRL_torch.py` and `pirl_carla/training_pirl_MapC.py` match the DQN-PIRL snapshot above. The archived `rl_env/carla_env.py` matches after newline normalization. Its header credits Hikaru Hoshino, Jiaxing Li and Arnav Menon. The TD3 reference and the archived agent share the six-layer twin-critic layout and Q1 method. The links identify the inspected revisions.

MapC uses [train.xodr](../pirl_carla/maps/train.xodr) from the existing project. Its Git blob `c9027988a491ebd675ca02309a1e8ca85847ac67` matches the file in the DQN-PIRL repository. The link to drift_drl identifies design provenance. That repository snapshot does not contain this XODR file.

The v2 Python package is a new implementation. The original [Apache-2.0 license](../LICENSE) is unchanged. [NOTICE](../NOTICE) records third-party copyright statements and the corresponding license files included in the source distribution.
