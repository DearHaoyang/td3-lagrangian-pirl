# td3-lagrangian-pirl
*28th IEEE International Conference on Intelligent Transportation Systems (ITSC 2025)*

## Implementation Notes

This repository is an archived snapshot of undergraduate research code and is no longer actively maintained. All original training logs, checkpoints, and evaluation trajectories are preserved as-is. Please note the following implementation details when referencing this codebase:

- **Upstream Baseline:** Several CARLA environment, dynamics approximation, and terminal-reward behaviors are inherited directly from the upstream [DQN-PIRL (ITSC 2024)](https://github.com/hoshino06/pirl_itsc2024) implementation.
- **Action Execution Interface:** The main experiments (`pirl_carla`, `pirl_carla_la`) optimize a continuous TD3 policy paired with a quantized action execution interface; an exploratory fully continuous execution variant is stored separately in `pirl_carla_lacon`.
- **Lagrangian Constraint Gradient:** In the archived Lagrangian training scripts, the constraint term is detached from the Actor's computation graph and does not backpropagate gradients directly to the Actor parameters.
- **Value Heatmaps:** The heatmaps in the paper visualize independently min-max normalized Critic Q-values rather than calibrated absolute safety probabilities, and should be interpreted as relative spatial value distributions.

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
