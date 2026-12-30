# Changelog

## 2.0.0 · 2026-12-31

Algorithm implementation release based on [`e64fbe0`](https://github.com/DearHaoyang/td3-lagrangian-pirl/tree/e64fbe0a6f12eed33da6f8b20cde38bd843052d1). The archived Python files, maps, environment definition, logs, weights and trajectories retain their original Git objects. No new training or evaluation results are included.

### Algorithm

- In the archived Lagrangian agents, detached actions and the NumPy dynamics path excluded the constraint from the actor gradient. V2 keeps gradients through the action, critic partial derivatives and bicycle drift. The ordinary Q objective remains separate.
- The CPU and GPU residuals used unit weight on the longitudinal derivative. The exploratory continuous variant used a positive time derivative. V2 uses the full spatial drift and subtracts the remaining-time partial once. It unifies angular units, includes the longitudinal contribution to sideslip and models local road curvature.
- Apply PDE and boundary losses to both smooth critics. Support optional diagonal diffusion, weighted interior sampling and explicit lateral, speed and terminal surfaces.
- Replace exponentiated multiplier updates with projected scalar ascent, a bounded signed gap and optional smoothing. The actor constraint stays active by default. A configured decay affects both primal and dual steps.
- Use the full continuous command ranges. Provide a separate categorical grid policy with exact action expectations. Replay stores the command sent to CARLA in either mode.
- Prioritize failure on the last tick. Both scenarios use survival through a finite horizon. Town02 uses a positive speed boundary and no early success at a map coordinate. Only TD continuation targets are clipped to the binary return range.

### Engineering

- Consolidate device and scenario variants under `src/td3_pirl`. Add JSON presets, offline CLI checks, independent random streams, per-update and per-episode logs, and atomic episode-boundary checkpoints.
- Separate empirical survival, raw Q1/Q2 and optional per-grid normalization. Save numeric grid data, units, raw limits, and the matching state and checkpoint identity.
- Include English and Chinese entry guides, mathematical and operational notes, source attribution, MIT notices and offline regression tests.

### Migration

Use the new entry points described in [the guide](docs/usage.md). The v2 state units, observation construction, networks, action semantics and checkpoint layout changed. Old weights and replay files stay with the [original scripts](https://github.com/DearHaoyang/td3-lagrangian-pirl/blob/e64fbe0a6f12eed33da6f8b20cde38bd843052d1/README.md). The standalone v2 source package includes the MapC input file and omits archived experiments.
