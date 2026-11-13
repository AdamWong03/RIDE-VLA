"""Is restoring a saved mid-episode simulator state deterministic?

    python -m opsd.check_restore --rollouts RUN/round1/rollouts --episodes 10

For recorded episodes: restore the state saved at query ``d``, replay the raw actions the
episode executed from there, and compare the robot state at every later query with the
recording. The rescue probe and any branching from saved states rely on this being ~0.
No policy server needed.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from opsd import libero_env
from opsd.store import load_episodes


def replay_error(env, episode, d: int) -> dict:
    env.reset()
    obs = env.set_init_state(np.asarray(episode["sim"][d]))
    executed = np.asarray(episode["executed"])
    errors, gripper = [], []
    for q in range(d, episode.length):
        if q > d:
            recorded = np.asarray(episode["state"][q])
            current = libero_env.robot_state(obs)
            errors.append(float(np.linalg.norm(current[:3] - recorded[:3])))
            gripper.append(float(np.abs(current[6:8] - recorded[6:8]).max()))
        done = False
        for action in executed[q]:
            obs, _, done, _ = env.step(action.tolist())
            if done:
                break
        if done:
            break
    return {"key": episode.key, "from_query": d, "compared": len(errors),
            "max_eef_err_m": max(errors, default=0.0), "max_gripper_err": max(gripper, default=0.0)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rollouts", nargs="+", required=True)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)
    episodes = [e for e in load_episodes(args.rollouts) if e.has("sim") and e.length > 4][: args.episodes]
    rows = []
    for episode in episodes:
        task_suite, _ = libero_env.suite_tasks(episode.meta["suite"])
        env = libero_env.make_env(task_suite.get_task(episode.meta["task_id"]), args.seed)
        for d in (0, episode.length // 2):
            rows.append(replay_error(env, episode, d))
            print(json.dumps(rows[-1]))
        env.close()
    worst = max((r["max_eef_err_m"] for r in rows), default=0.0)
    print(json.dumps({"episodes": len(episodes), "worst_eef_err_m": worst,
                      "verdict": "deterministic" if worst < 1e-3 else "NOT deterministic: do not trust restores"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
