"""Evaluate deterministic actions from a v2 checkpoint on fresh episode seeds."""

import argparse
import json
from collections import Counter
from pathlib import Path

from . import runtime
from .agent import Agent
from .environment import CarlaEnv


def summarize(reasons):
    counts = Counter(reasons)
    n = sum(counts.values())
    if not n or counts.keys() - {"survived", "lateral", "speed"}:
        raise ValueError("only complete episodes have a defined outcome")
    return {"episodes": n, "outcomes": dict(counts), "empirical_survival": counts["survived"] / n}


def evaluate(agent, env, episodes, seed, out, checkpoint_id):
    reasons = []
    with (
        (out / "evaluation.jsonl").open("x", encoding="utf-8") as log,
        (out / "trajectory.jsonl").open("x", encoding="utf-8") as trace,
    ):
        for episode in range(1, episodes + 1):
            reset_seed = runtime.episode_seed(seed, episode)
            state, info = env.reset(seed=reset_seed)
            if episode == 1:
                runtime.write_json(
                    out / "initial.json",
                    {
                        "schema": runtime.SCHEMA,
                        "checkpoint_sha256": checkpoint_id,
                        "state": state.tolist(),
                    },
                )
            for tick in range(1, info["horizon_ticks"] + 1):
                action = agent.act(state)
                nxt, reward, terminated, truncated, step = env.step(action)
                runtime.record(
                    trace,
                    episode=episode,
                    tick=tick,
                    state=state.tolist(),
                    control=step["control"].tolist(),
                    next_state=nxt.tolist(),
                    reward=reward,
                    reason=step["reason"],
                )
                if truncated:
                    raise RuntimeError("incomplete evaluation episode")
                state = nxt
                if terminated:
                    reasons.append(step["reason"])
                    runtime.record(
                        log,
                        episode=episode,
                        seed=reset_seed,
                        ticks=tick,
                        horizon_ticks=info["horizon_ticks"],
                        reason=step["reason"],
                    )
                    break
            else:
                raise RuntimeError("missing terminal event")
    return summarize(reasons)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    runtime.common_args(parser)
    args = parser.parse_args(argv)
    runtime.validate_args(parser, args)
    data, cfg = runtime.load_checkpoint(args.checkpoint)
    seed = args.seed if args.seed is not None else (cfg.seed + 1) % 2**32
    episodes = args.episodes or 100
    runtime.initialize(seed, args.device)
    agent = Agent(cfg, args.device)
    agent.load_state_dict(data["networks"])
    agent.eval()
    plan = dict(
        checkpoint_sha256=runtime.file_digest(args.checkpoint),
        trained_through=data["episode"],
        evaluation_seed=seed,
        evaluation_episodes=episodes,
        action_mode=cfg.action_mode,
    )
    if args.check:
        print(json.dumps(plan, indent=2))
        return
    args.out.mkdir(parents=True, exist_ok=False)
    with CarlaEnv(cfg, args.host, args.port) as env:
        runtime.write_json(
            args.out / "run.json", {**runtime.metadata(cfg, args.device, env), **plan}
        )
        result = evaluate(agent, env, episodes, seed, args.out, plan["checkpoint_sha256"])
        runtime.write_json(args.out / "summary.json", result)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
