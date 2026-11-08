#!/usr/bin/env python
"""One actor: let the teacher attempt perturbed starts and store what it completes.

    # write episodes for training
    python tools/generate_certified_episodes.py --out DIR --teacher-id gen1 --port 6694 \
        --shard 0 --shards 40

    # measure only: every start tried `--repeats` times at every noise scale, nothing rendered
    python tools/generate_certified_episodes.py --out DIR --teacher-id gen1 --port 6694 \
        --probe --repeats 5 --taus 1.0,1.5 --quota 20

Needs a running ``ride_vla.serve`` (scripts/generate_certified_cache.sh starts them). Every
attempt appends one line to ``manifest.jsonl``, and a restarted actor reads that file back and
continues filling the buckets. Method: docs/CERTIFIED_SD.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from ride_vla.data.camera_families import CameraRanges, sample_camera_perturbation  # noqa: E402
from ride_vla.data.episode_cache import write_episode  # noqa: E402
from ride_vla.data.scene_renderer import LiberoSceneRenderer, sample_perturbation  # noqa: E402
from ride_vla.data.sim_adapter import LiberoAdapter, to_policy_frame  # noqa: E402
from ride_vla.data.teacher_rollout import MAX_STEPS, BucketPlanner, attempt_instance  # noqa: E402

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--teacher-id", required=True,
                        help="names the checkpoint; training trusts v_T only on a matching id")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6694)
    parser.add_argument("--unnorm-key", default="franka")
    parser.add_argument("--suites", default=",".join(SUITES))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--sigmas", default="0.05,0.10,0.15,0.20,0.25",
                        help="per-joint offset bound in radians, one bucket each")
    parser.add_argument("--radii", default="0.03,0.06,0.10",
                        help="object layout shift in metres, one bucket each; empty disables")
    parser.add_argument("--spatial-radius-cap", type=float, default=0.05,
                        help="libero_spatial names objects by their neighbours ('the bowl next to the "
                             "ramekin'), so a larger shift can make the instruction point at another object")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--taus", default="1.0,1.25,1.5")
    parser.add_argument("--quota", type=int, default=30, help="successes per task x sigma")
    parser.add_argument("--cap-factor", type=float, default=4.0, help="attempts allowed = quota x this")
    parser.add_argument("--variants", type=int, default=2, help="re-renders per stored episode")
    parser.add_argument("--camera-prob", type=float, default=0.6)
    parser.add_argument("--lighting-prob", type=float, default=0.2)
    parser.add_argument("--background-prob", type=float, default=0.2)
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--probe", action="store_true",
                        help="measure only: exhaustive noise scales, no images, no episodes")
    return parser.parse_args(argv)


class ServerPolicy:
    """The evaluation client's request, plus the noise scale."""

    def __init__(self, host: str, port: int, unnorm_key: str):
        from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy

        self.client = WebsocketClientPolicy(host, port)
        self.unnorm_key = unnorm_key

    def act(self, images, state, instruction, noise_scale=1.0):
        response = self.client.predict_action({
            "examples": [{"image": list(images), "lang": str(instruction),
                          "state": np.expand_dims(state, axis=0)}],
            "unnorm_key": self.unnorm_key,
            "do_sample": False,
            "use_ddim": True,
            "num_ddim_steps": 10,
            "noise_scale": float(noise_scale),
        })
        if response.get("status") == "error" or "data" not in response:
            raise RuntimeError(f"policy server error: {response}")
        return np.asarray(response["data"]["actions"])[0]


def enumerate_tasks(suites):
    """Every task, in a fixed order, with what is needed to build its environment."""
    from libero.libero import benchmark, get_libero_path

    registry = benchmark.get_benchmark_dict()
    tasks = []
    for suite in suites:
        task_suite = registry[suite]()
        for index in range(task_suite.n_tasks):
            task = task_suite.get_task(index)
            tasks.append({
                "suite": suite,
                "index": index,
                "language": task.language,
                "bddl": Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file,
                "init_states": np.asarray(task_suite.get_task_init_states(index)),
            })
    return tasks


def sample_render_perturbation(rng, args, adapter):
    weights = np.array([args.camera_prob, args.lighting_prob, args.background_prob], dtype=np.float64)
    category = ("camera", "lighting", "background")[int(rng.choice(3, p=weights / weights.sum()))]
    if category == "camera":
        position, quaternion = adapter.scene_camera_pose()
        return sample_camera_perturbation(rng, position, quaternion, adapter.workspace_height(), CameraRanges())
    return sample_perturbation(rng, {"category_probs": {"camera": 0.0, "lighting": float(category == "lighting"),
                                                        "background": float(category == "background")}})


#: Below this mean absolute difference (0-255) a re-render did not change the picture. An
#: unperturbed re-render of the same state measures ~0.1.
NO_EFFECT_MAE = 0.5


def render_variant(adapter, states, perturbation):
    """Re-render recorded states and put them through the policy's image pipeline.

    The renderer is built here, on purpose. LIBERO's ``reset()`` replaces ``env.sim.model``, so
    a renderer kept across a reset edits a model nothing renders from: measured MAE 0.0 for a
    15 cm camera move, against 18.0 with a renderer built after the reset.
    """
    renderer = LiberoSceneRenderer(adapter.env, protected_objects=adapter.protected_objects())
    renderer.apply(perturbation)
    try:
        frames = {}
        for state in states:
            for key, image in renderer.render(state).items():
                frames.setdefault(key, []).append(to_policy_frame(image, adapter.policy_resolution))
    finally:
        renderer.restore()
    return {key: np.stack(value) for key, value in frames.items()}


def restore_progress(planner, manifest: Path) -> int:
    """Replay an existing manifest into the planner; returns the next episode index."""
    if not manifest.exists():
        return 0
    stored = 0
    by_key = {(b.task_index, b.sigma, b.radius): b for b in planner.buckets}
    for line in manifest.read_text().splitlines():
        record = json.loads(line)
        bucket = by_key.get((record["task_position"], record["sigma"], record.get("radius", 0.0)))
        if bucket is not None:
            planner.report(bucket, successes=int(record["success"]), attempts=1)
        stored += int(record.get("stored", False))
    return stored


def main(argv=None) -> int:
    args = parse_args(argv)
    sigmas = [float(x) for x in args.sigmas.split(",") if x]
    taus = [float(x) for x in args.taus.split(",") if x]
    all_tasks = enumerate_tasks([s for s in args.suites.split(",") if s])
    positions = list(range(len(all_tasks)))[args.shard:: args.shards]
    if not positions:
        print(f"shard {args.shard}/{args.shards}: no task assigned", flush=True)
        return 0

    out = Path(args.out) / f"shard_{args.shard:03d}"
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.jsonl"
    policy = ServerPolicy(args.host, args.port, args.unnorm_key)
    radii = [float(x) for x in args.radii.split(",") if x]
    task_radii = {
        position: [r for r in radii if all_tasks[position]["suite"] != "libero_spatial" or r <= args.spatial_radius_cap]
        for position in positions
    }
    planner = BucketPlanner(positions, sigmas, quota=args.quota, cap_factor=args.cap_factor, radii=task_radii)
    stored = restore_progress(planner, manifest)

    adapters: dict[int, LiberoAdapter] = {}
    baselines: dict[tuple[int, int], set] = {}
    ineffective = 0
    started = time.time()
    with manifest.open("a") as log:
        while True:
            bucket = planner.next()
            if bucket is None:
                break
            task = all_tasks[bucket.task_index]
            adapter = adapters.get(bucket.task_index)
            if adapter is None:
                adapter = LiberoAdapter(task["bddl"], seed=args.seed)
                adapters[bucket.task_index] = adapter

            rng = np.random.default_rng([args.seed, bucket.task_index, int(bucket.sigma * 1000),
                                         int(bucket.radius * 1000), bucket.instances])
            init_index = int(rng.integers(len(task["init_states"])))
            base = task["init_states"][init_index]
            key = (bucket.task_index, init_index)
            if key not in baselines:
                adapter.reset_to(base)
                baselines[key] = (adapter.robot_contacts(), adapter.object_positions())

            adapter.remember_base(base)
            state = adapter.perturb_objects(adapter.perturb_robot(base, rng, bucket.sigma), rng, bucket.radius)
            adapter.reset_to(state)
            contacts, settled = baselines[key]
            if adapter.robot_contacts() - contacts or not adapter.objects_stayed(state, settled):
                # An impossible start, not a failure of the teacher. It must still advance the
                # bucket's random stream, or the next draw would be this same start.
                bucket.instances += 1
                bucket.rejected += 1
                if bucket.rejected >= 200 and bucket.attempts == 0:
                    print(f"[shard {args.shard}] task {task['language']!r} sigma={bucket.sigma} radius={bucket.radius}: "
                          "200 starts in a row collide, closing this bucket", flush=True)
                    bucket.attempts = bucket.attempt_cap
                continue

            def attach_variants(attempt):
                nonlocal ineffective
                primary = "agentview_image"
                for _ in range(int(args.variants)):
                    perturbation = sample_render_perturbation(rng, args, adapter)
                    images = render_variant(adapter, attempt.states, perturbation)
                    change = np.abs(images[primary][0].astype(np.float64) - attempt.images[primary][0]).mean()
                    if change < NO_EFFECT_MAE:
                        ineffective += 1
                        print(f"[shard {args.shard}] {perturbation.as_dict()} changed nothing (MAE {change:.2f})", flush=True)
                        if ineffective >= 20:
                            raise RuntimeError("20 re-renders had no effect; the renderer is not reaching the live model")
                        continue
                    attempt.perturbed_variants.append({"images": images, "perturbation": perturbation.as_dict()})

            attempts = attempt_instance(
                adapter, policy, state=state, suite=task["suite"], task=task["language"],
                instruction=task["language"], max_steps=MAX_STEPS[task["suite"]], repeats=args.repeats,
                taus=taus, seed=int(rng.integers(2**31 - 1)), record_images=not args.probe,
                exhaustive=args.probe, on_success=None if args.probe else attach_variants,
            )

            for attempt in attempts:
                will_store = attempt.success and not args.probe
                if will_store:
                    attempt.certified.update({"sigma": bucket.sigma, "radius": bucket.radius, "teacher_id": args.teacher_id,
                                              "init_index": init_index})
                    write_episode(out, attempt, stored, quality=args.quality)
                    stored += 1
                log.write(json.dumps({
                    "task_position": bucket.task_index, "suite": task["suite"], "task": task["language"],
                    "sigma": bucket.sigma, "radius": bucket.radius, "init_index": init_index, "instance": bucket.instances,
                    "tau": attempt.certified["tau"], "wins": attempt.certified["wins"],
                    "repeats": attempt.certified["repeats"], "success": attempt.success,
                    "stage": attempt.stage, "steps": attempt.length, "stored": will_store,
                }) + "\n")
                log.flush()
            planner.report(bucket, successes=sum(a.success for a in attempts), attempts=len(attempts))
            print(f"[shard {args.shard}] {stored} stored, {sum(b.attempts for b in planner.buckets)} attempts, "
                  f"{time.time() - started:.0f}s", flush=True)

    (out / "summary.json").write_text(json.dumps(planner.summary(), indent=1))
    for adapter in adapters.values():
        adapter.close()
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())
