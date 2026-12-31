# td3-lagrangian-pirl
*28th IEEE International Conference on Intelligent Transportation Systems (ITSC 2025)*

> **Project Update**
>
> This project began as part of my undergraduate research. After publication, a friend reviewed our paper with the help of Claude 5.6 and brought several potential issues to my attention. I subsequently reviewed the released code and documented my findings in the [Notes](#notes) below.
>
> The original released code, training logs, and checkpoints are preserved on this branch for reference. An updated post-publication implementation is available in the [v2 branch](https://github.com/DearHaoyang/td3-lagrangian-pirl/tree/v2/algorithm-upgrade).

## Requirements

1. Tested on Ubuntu 22.04.4 LTS.
2. NVIDIA GPU equipped with driver installed (tested on GeForce RTX 3080 / RTX 5070 Ti).
3. Install [CARLA simulator](https://carla.org/), an open-source simulator for autonomous driving research (tested on CARLA 0.9.15).
4. Install [Anaconda](https://www.anaconda.com/), a package manager, environment manager, and Python distribution.
5. Set up the conda environment:
   ```console
   conda env create -f environment.yml
   ```

## Directory Structure

`td3-lagrangian-pirl/`

1. `pirl_carla`: TD3-PIRL safe-drifting on MapC
2. `pirl_carla_la`: TD3-Lagrangian-PIRL safe-drifting on MapC
3. `pirl_carla_lacon`: TD3-Lagrangian-PIRL safe-drifting on MapC (full continuous-action)
4. `pirl_carla_town2`: TD3-PIRL high-speed turning on Town2

## Quick Start

### 1. Setup environment and CARLA
```bash
conda activate td3_pirl
```

### 2. Safe Drifting (TD3-PIRL, TD3-Lagrangian-PIRL(con))
```bash
cd pirl_carla
~/carla/carla_0_9_15/CarlaUE4.sh -carla-rpc-port=4000 &
python training_td3_pirl_MapC.py
```
```bash
~/carla/carla_0_9_15/CarlaUE4.sh -carla-rpc-port=5000 &
python verification_TD3_MapC.py
python safety_probability_td3_mapC.py
```

### 3. High-Speed Turning (Town2)
```bash
cd pirl_carla_town2
~/carla/carla_0_9_15/CarlaUE4.sh -carla-rpc-port=2000 &
python training_td3_pirl_Town2.py
```
```bash
~/carla/carla_0_9_15/CarlaUE4.sh -carla-rpc-port=3000 &
python verification_TD3_Town2.py
python safety_probability_td3_town2.py
```

> **Note:** When running parts of these scripts, you can set optional parameters (e.g., `--no_gpu`, `--lr`, etc.).

## Notes

- Portions of the CARLA environment and reward logic are adapted from [DQN-PIRL (ITSC 2024)](https://github.com/hoshino06/pirl_itsc2024).
- `pirl_carla`, `pirl_carla_la`, and `pirl_carla_town2` pair a continuous TD3 policy with a quantized action interface; `pirl_carla_lacon` is an exploratory fully continuous variant.
- The released Lagrangian scripts incorporate the penalty into the actor loss and implement separate multiplier updates. Tensor detachment during PDE residual computation prevents the penalty from contributing gradients to the actor parameters. The residual calculation also contains state-indexing and sign inconsistencies across variants.
- TD3-based value heatmaps visualize min–max normalized Critic Q-values (relative distributions).
