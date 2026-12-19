"""Paired closed-loop LIBERO evaluation with the paired success rate (PSR).

One development record is one held-out demonstration of the strict paired cache
(``<out>/dev.json``): a task, its fixed initial MuJoCo state and its fixed joint
perturbation plan.  The evaluation resets two environments to the *same* physical state with
the same environment seed, then runs them in lockstep:

* the clean side receives the unperturbed policy input at every decision;
* the perturbed side receives the same state rendered through the record's fixed plan
  (persistent camera/light/background scene changes plus per-decision appearance and sensor
  imaging seeded by the control step);
* both sides share the identical policy-noise sequence, one seed per replan index.

Trajectories are allowed to diverge after the first action.  A record is a paired success
only when *both* sides finish successfully::

    PSR = mean_i S_i^{clean} S_i^{perturbed}

The result file also reports the four paired counts (both success, clean only, perturbed
only, both fail), invalid records and their reasons, and per-suite aggregates.  The queue is
resumable under a protocol guard.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from aefd.data.paired_protocol import PROTOCOL, check_splits, read_manifest
from aefd.eval import libero_env
from aefd.eval.libero_plus import checkpoint_stats, policy_batch, resolve_performance_options, unnormalize_actions

LOG = logging.getLogger("paired_libero")

#: the output protocol keys that may not change on resume
PROTOCOL_KEYS = ("discrete_state", "action_horizon", "max_token_len", "wrist_mask",
                 "flow_steps", "replan_steps", "seed")


# --------------------------------------------------------------------------- helpers

def seed_for(seed: int, identifier: str, stream: str, index: int = 0) -> int:
    """Same keyed stream as the privileged experiments (no arm/device in the key)."""
    key = f"ecsd-v1|{seed}|{identifier}|{stream}|{index}".encode()
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 if stream == "action" else 2**32)


def short_suite(suite: str) -> str:
    suffix = "_no_noops_1.0.0_lerobot"
    return suite[: -len(suffix)] if suite.endswith(suffix) else suite


def record_uid(record: Mapping[str, Any]) -> str:
    return f"{record['suite']}/{record['task']}/{record['episode_index']}"


def paired_outcome(clean: bool, perturbed: bool) -> str:
    if clean:
        return "both_success" if perturbed else "clean_only"
    return "perturbed_only" if perturbed else "both_fail"


def resolve_bddl(record: Mapping[str, Any], libero_home: Path | None) -> Path:
    """The task's bddl file: rebased under ``--libero-home`` when it is given."""
    recorded = Path(record["bddl"])
    if libero_home is not None:
        candidate = (Path(libero_home) / "libero" / "libero" / "bddl_files"
                     / short_suite(record["suite"]) / recorded.name)
        if candidate.is_file():
            return candidate
    if recorded.is_file():
        return recorded
    raise FileNotFoundError(f"{record['suite']}/{record['task']}: bddl not found: {recorded}")


def apply_fixture_poses(env, poses: Mapping[str, Mapping[str, Sequence[float]]]) -> None:
    """Write a development demonstration's recorded facility root poses into the scene."""
    if not poses:
        return
    import mujoco

    model = env.sim.model
    raw = getattr(model, "_model", model)
    ids = {}
    for index in range(int(model.nbody)):
        name = mujoco.mj_id2name(raw, int(mujoco.mjtObj.mjOBJ_BODY), index) or ""
        if name:
            ids[name] = index
    missing = sorted(set(poses) - set(ids))
    if missing:
        raise ValueError(f"fixture root(s) not in the evaluation scene: {missing}")
    for name, pose in poses.items():
        model.body_pos[ids[name]] = np.asarray(pose["pos"], dtype=np.float64)
        model.body_quat[ids[name]] = np.asarray(pose["quat"], dtype=np.float64)
    env.sim.forward()


def physics_digest(env) -> str:
    """Include static fixture and target poses, which are absent from qpos."""
    data = getattr(env.sim.data, "_data", env.sim.data)
    model = getattr(env.sim, "model", None)
    digest = hashlib.sha256()
    for source, fields in ((data, ("time", "qpos", "qvel", "act")),
                           (model, ("body_pos", "body_quat", "site_pos", "site_quat", "site_size"))):
        for name in fields:
            value = getattr(source, name, None)
            if value is not None:
                digest.update(np.asarray(value).tobytes())
    return digest.hexdigest()


def perturb_images(images: np.ndarray, plan: Mapping[str, Any], frame_index: int) -> np.ndarray:
    """Apply the plan's image-domain ops to the agent-view plane of a policy input.

    Agent view is first. A wrist plane, if present, is returned unchanged.
    """
    from aefd.data.paired_cache import apply_frame_ops

    out = np.array(images, copy=True)
    # The cache applies sensor noise before rotating the camera frame. Express
    # the same deterministic noise field in the sensor's coordinates here.
    frame = np.transpose(out[0], (1, 2, 0))[::-1, ::-1]
    changed = apply_frame_ops({"agentview_image": frame}, plan, frame_index)["agentview_image"]
    out[0] = np.transpose(changed[::-1, ::-1], (2, 0, 1))
    return out


class ScenePlan:
    """The persistent render-time part of a joint plan (camera, lighting, background)."""

    def __init__(self, record: Mapping[str, Any], *, renderer_factory=None):
        from aefd.data.paired_cache import scene_perturbations
        from aefd.data.paired_scene import build_paired_renderer
        from aefd.data.render_cache import build_renderer

        self.plan = record["perturbation"]
        self.perturbations = scene_perturbations(self.plan)
        self.poses = record.get("camera_poses")
        # The first cache version used the historical background material set.
        self._factory = renderer_factory or (build_paired_renderer if self.poses else build_renderer)
        self.renderer = None

    def apply(self, env) -> None:
        from aefd.data.paired_scene import camera_pose, same_camera

        self.renderer = self._factory(env)
        if self.poses and not same_camera(camera_pose(self.renderer), self.poses["clean"]):
            raise ValueError("nominal camera differs from the paired manifest")
        self.renderer.apply_scene(self.perturbations)
        if self.poses and not same_camera(camera_pose(self.renderer), self.poses["perturbed"]):
            raise ValueError("perturbed camera differs from the paired manifest")

    def restore(self) -> None:
        if self.renderer is not None:
            self.renderer.restore()
            self.renderer = None


class NullPlan:
    """The clean side: no scene change and no image-domain change."""

    def apply(self, env) -> None:
        # Match apply_scene's forward pass. Even without a change in pose, an
        # extra MuJoCo solve on only one side can change the solver warm start.
        if hasattr(env.sim, "forward"):
            env.sim.forward()

    def restore(self) -> None:
        return None

    def images(self, images: np.ndarray, frame_index: int) -> np.ndarray:
        return images


class JointPlan(ScenePlan):
    def images(self, images: np.ndarray, frame_index: int) -> np.ndarray:
        return perturb_images(images, self.plan, frame_index)


# --------------------------------------------------------------------------- rollouts

class _Side:
    """One environment's state inside a lockstep paired rollout."""

    def __init__(self, env, prompt: str, *, plan, max_steps: int, replan_steps: int,
                 init_state: np.ndarray, seed: int, uid: str, wrist_mask: bool, fast_sim: bool,
                 noise_seed: int | None = None):
        self.env = env
        self.prompt = prompt
        self.plan = plan
        self.max_steps = max_steps
        self.replan_steps = replan_steps
        self.init_state = init_state
        self.seed = seed
        self.noise_seed = seed if noise_seed is None else noise_seed
        self.uid = uid
        self.wrist_mask = wrist_mask
        self.query_rgb_only = fast_sim and libero_env.can_hold_rgb(env)
        self.observation: dict | None = None
        self.actions: list[np.ndarray] = []
        self.steps = 0
        self.done = False
        self.replans = 0
        self.error: str | None = None

    @property
    def finished(self) -> bool:
        return self.done or self.steps >= self.max_steps or self.error is not None

    def _step(self, action, *, need_rgb: bool):
        if self.query_rgb_only and not need_rgb:
            with libero_env.hold_rgb(self.env):
                return self.env.step(action)
        return self.env.step(action)

    def start(self, fixture_poses, model_xml: str | None = None) -> None:
        if hasattr(self.env, "seed"):
            self.env.seed(self.seed)
        # Both paths reset the model. The XML reset also restores all fixtures
        # and collision geometry, before applying the plan and settling.
        if model_xml is not None:
            from aefd.data.paired_scene import reset_demo_scene

            reset_demo_scene(self.env, model_xml)
            if self.init_state.shape != self.env.get_sim_state().shape:
                raise ValueError("initial state width differs from the demonstration XML")
            # robosuite 1.4.0 keeps the Python gripper across XML resets.
            # PandaGripper integrates each command into current_action, which
            # is absent from the MuJoCo state. Start like a fresh GripperModel
            # before the settle steps, even when both sides ended identically.
            for robot in self.env.robots:
                if robot.has_gripper:
                    robot.gripper.current_action = np.zeros(robot.gripper.dof)
        else:
            self.env.reset()
            apply_fixture_poses(self.env, fixture_poses)
        self.plan.apply(self.env)
        obs = self.env.set_init_state(self.init_state)
        for tick in range(libero_env.NUM_STEPS_WAIT):
            obs, _, _, _ = self._step(libero_env.DUMMY_ACTION, need_rgb=tick + 1 == libero_env.NUM_STEPS_WAIT)
        self.observation = obs

    def needs_query(self) -> bool:
        return not self.finished and not self.actions

    def query(self):
        from aefd.eval.libero_env import policy_images, robot_state

        images = policy_images(self.observation, wrist_mask=self.wrist_mask)
        images = self.plan.images(images, self.steps)
        noise_seed = seed_for(self.noise_seed, self.uid, "action", self.replans)
        return (images, robot_state(self.observation), self.prompt, noise_seed)

    def set_plan(self, chunk: np.ndarray) -> None:
        actions = np.asarray(chunk)
        if len(actions) < self.replan_steps:
            raise RuntimeError(f"policy returned {len(actions)} actions, need {self.replan_steps}")
        self.actions = [np.asarray(action) for action in actions[: self.replan_steps]]
        self.replans += 1

    def step_one(self) -> None:
        if self.finished:
            return
        try:
            action = self.actions.pop(0).tolist()
            self.observation, _, self.done, _ = self._step(
                action, need_rgb=not self.actions and self.steps + 1 < self.max_steps)
        except ValueError as exc:  # robosuite refuses to step a terminated episode
            self.error = f"env.step: {exc}"
            return
        self.steps += 1


class _EnvironmentPair:
    """Keep at most two wrappers across consecutive demos of the same task.

    Both still get a seeded hard reset and independent MuJoCo models for each
    record. Reuse only avoids constructing an extra scene before each reset.
    """

    def __init__(self):
        self.key = None
        self.envs = []

    def acquire(self, bddl, seed, horizon, wrist_mask, make_env):
        key = (bddl, seed, horizon, wrist_mask, make_env)
        if self.key != key:
            self.close()
            for _ in range(2):
                if make_env is None:
                    env = libero_env.make_env(bddl, seed=seed, horizon=horizon, wrist_mask=wrist_mask)
                else:
                    env = make_env(bddl, seed=seed, horizon=horizon)
                self.envs.append(env)
            if all(getattr(getattr(env, "env", None), "hard_reset", False) for env in self.envs):
                self.key = key
        return self.envs

    def close(self):
        self.key = None
        for env in self.envs:
            with contextlib.suppress(Exception):
                env.close()
        self.envs.clear()


def run_paired_record(record: Mapping[str, Any], policy, *, make_env=None, renderer_factory=None,
                      seed: int = libero_env.SEED, replan_steps: int = 5,
                      max_steps: int | None = None, wrist_mask: bool = True, noise_seed: int | None = None,
                      fast_sim: bool = False, shared_pair: _EnvironmentPair | None = None) -> dict[str, Any]:
    """Run both sides of one development record in lockstep and score the pair."""
    if replan_steps < 1:
        raise ValueError("replan_steps must be positive")
    budget = max_steps if max_steps is not None else libero_env.max_steps_for(short_suite(record["suite"]))
    bddl = record.get("resolved_bddl") or record["bddl"]
    init_state = np.asarray(record["init_state"], dtype=np.float64)
    uid = record_uid(record)
    horizon = budget + libero_env.NUM_STEPS_WAIT
    pair = shared_pair or _EnvironmentPair()
    keep = False
    plans: list[Any] = []
    try:
        envs = pair.acquire(Path(bddl), seed, horizon, wrist_mask and fast_sim, make_env)
        clean_plan = NullPlan()
        joint_plan = JointPlan(record, renderer_factory=renderer_factory)
        plans = [clean_plan, joint_plan]
        sides = [
            _Side(envs[0], record["instruction"], plan=clean_plan, max_steps=budget,
                  replan_steps=replan_steps, init_state=init_state, seed=seed, uid=uid,
                  wrist_mask=wrist_mask, fast_sim=fast_sim, noise_seed=noise_seed),
            _Side(envs[1], record["paraphrase"], plan=joint_plan, max_steps=budget,
                  replan_steps=replan_steps, init_state=init_state, seed=seed, uid=uid,
                  wrist_mask=wrist_mask, fast_sim=fast_sim, noise_seed=noise_seed),
        ]
        for side in sides:
            side.start(record.get("fixture_poses") or {}, record.get("model_xml"))
        clean_digest, perturbed_digest = physics_digest(envs[0]), physics_digest(envs[1])
        if clean_digest != perturbed_digest:
            return _outcome(record, uid, valid=False, reason="initial physics differ",
                            clean_digest=clean_digest, perturbed_digest=perturbed_digest,
                            sides=sides)
        while not all(side.finished for side in sides):
            waiting = [side for side in sides if side.needs_query()]
            if waiting:
                queries = [side.query() for side in waiting]
                chunks = policy(queries)
                if len(chunks) != len(queries):
                    raise RuntimeError("policy returned the wrong number of chunks")
                for side, chunk in zip(waiting, chunks, strict=True):
                    side.set_plan(chunk)
            for side in sides:
                if not side.finished:
                    side.step_one()
        errors = [side.error for side in sides if side.error is not None]
        if errors:
            return _outcome(record, uid, valid=False, reason="; ".join(errors),
                            clean_digest=clean_digest, perturbed_digest=perturbed_digest,
                            sides=sides)
        keep = shared_pair is not None and pair.key is not None
        return _outcome(record, uid, valid=True, reason=None,
                        clean_digest=clean_digest, perturbed_digest=perturbed_digest, sides=sides)
    except Exception as exc:  # invalid pair, recorded rather than silently dropped
        return {"uid": uid, "suite": record["suite"], "task": record["task"],
                "episode_index": record["episode_index"], "valid": False,
                "reason": f"{type(exc).__name__}: {exc}", "outcome": "invalid"}
    finally:
        for plan in plans:
            try:
                plan.restore()
            except Exception:
                keep = False
                LOG.warning("failed to restore the scene for %s, discarding both environments", uid, exc_info=True)
        if not keep:
            pair.close()


def _outcome(record, uid, *, valid, reason, clean_digest, perturbed_digest, sides) -> dict[str, Any]:
    clean, perturbed = sides
    result = {
        "uid": uid,
        "suite": record["suite"],
        "task": record["task"],
        "episode_index": record["episode_index"],
        "valid": bool(valid),
        "reason": reason,
        "success_clean": bool(valid and clean.done),
        "success_perturbed": bool(valid and perturbed.done),
        "steps_clean": int(clean.steps),
        "steps_perturbed": int(perturbed.steps),
        "replans_clean": int(clean.replans),
        "replans_perturbed": int(perturbed.replans),
        "initial_physics_digest": clean_digest,
        "perturbed_initial_physics_digest": perturbed_digest,
    }
    result["outcome"] = paired_outcome(clean.done, perturbed.done) if valid else "invalid"
    return result


# --------------------------------------------------------------------------- policy

def make_paired_policy(model, norm_stats: dict, args, device):
    """``policy(queries) -> chunks``: one batched sampler pass, one keyed noise row per query."""
    import torch

    from aefd.flow import sample_with_path
    from aefd.model import Inputs, camera_keys

    inputs = Inputs(norm_stats=norm_stats, action_dim=model.config.action_dim,
                    max_token_len=args.max_token_len, discrete_state=bool(args.discrete_state),
                    wrist_mask=bool(args.wrist_mask))
    keys = camera_keys(bool(args.wrist_mask))
    sampler = sample_with_path
    if torch.device(device).type == "cuda" and args.flow_steps == 10 and getattr(args, "graph_batches", None):
        from aefd.eval.graphs import EvalGraphs

        sampler = EvalGraphs(model, args.graph_batches)
    shape = (model.config.action_horizon, model.config.action_dim)

    @torch.inference_mode()
    def policy(queries: list[tuple[np.ndarray, np.ndarray, str, int]]) -> list[np.ndarray]:
        batch = policy_batch([q[:3] for q in queries])
        observation = inputs.observation(batch, image_key="images_perturbed", device=device)
        # Keep keyed random draws outside capture. The two sides normally request
        # the same seed, but each row follows its own trajectory during denoising.
        seeds = [int(q[3]) for q in queries]
        draws = {seed: torch.randn(shape, dtype=torch.float32, device=device,
                                  generator=torch.Generator(device=device).manual_seed(seed))
                 for seed in dict.fromkeys(seeds)}
        noise = torch.stack([draws[seed] for seed in seeds])
        chunks, _, _ = sampler(model, observation, noise, num_steps=args.flow_steps,
                               image_keys=keys, collect_path=False)
        return list(unnormalize_actions(chunks[..., :7].cpu().numpy(), norm_stats))

    return policy


# --------------------------------------------------------------------------- driver

def read_contract(ckpt: Path) -> dict[str, Any]:
    meta_path = ckpt / "aefd.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path}: no recorded input contract, refusing to guess")
    contract = json.loads(meta_path.read_text()).get("input_contract") or {}
    for name in ("discrete_state", "action_horizon", "max_token_len"):
        if name not in contract:
            raise ValueError(f"{meta_path}: input_contract has no {name}")
    contract.setdefault("wrist_mask", False)
    return contract


def load_dev_records(path: Path, *, manifest: tuple[dict, str] | None = None) -> list[dict[str, Any]]:
    payload, _ = manifest or read_manifest(Path(path), "dev")
    records = payload.get("records")
    if not records:
        raise ValueError(f"{path}: no development records")
    check_splits([], records, protocol=payload["protocol"])
    for record in records:
        state = np.asarray(record.get("init_state"), dtype=np.float64)
        if state.ndim != 1 or not state.size or not np.isfinite(state).all():
            raise ValueError(f"{path}: invalid development initial state")
    return records


def read_results(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                if record["uid"] in done:
                    raise ValueError(f"{path}: duplicate result for {record['uid']}")
                done[record["uid"]] = record
    return done


def summarize(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    valid = [row for row in results if row.get("valid")]
    counts = Counter(row["outcome"] for row in valid)
    total = len(valid)
    groups: dict[str, dict[str, Any]] = {}
    for row in valid:
        suite = short_suite(row["suite"])
        group = groups.setdefault(suite, {"valid": 0, "both_success": 0, "clean_only": 0,
                                          "perturbed_only": 0, "both_fail": 0})
        group["valid"] += 1
        group[row["outcome"]] += 1
    for group in groups.values():
        group["psr"] = group["both_success"] / group["valid"] if group["valid"] else 0.0
    return {
        "records": len(results),
        "valid": total,
        "invalid": len(results) - total,
        "psr": counts.get("both_success", 0) / total if total else None,
        "counts": {"both_success": counts.get("both_success", 0),
                   "clean_only": counts.get("clean_only", 0),
                   "perturbed_only": counts.get("perturbed_only", 0),
                   "both_fail": counts.get("both_fail", 0)},
        "success_rate_clean": (sum(1 for row in valid if row["success_clean"]) / total
                               if total else None),
        "success_rate_perturbed": (sum(1 for row in valid if row["success_perturbed"]) / total
                                   if total else None),
        "by_suite": groups,
        "invalid_reasons": dict(Counter(row.get("reason") for row in results
                                        if not row.get("valid") and row.get("reason"))),
    }


def record_protocol(args, out: Path, *, manifest: tuple[dict, str] | None = None) -> dict[str, Any]:
    resolve_performance_options(args, default_graph_batches=(1, 2))
    ckpt = Path(args.ckpt).resolve()
    weights = ckpt / "model.safetensors"
    norm_path = Path(args.norm_stats or checkpoint_stats(ckpt)).resolve()
    manifest_path = Path(args.dev_manifest).resolve()
    contract = read_contract(ckpt)
    if contract["wrist_mask"] is not True:
        raise ValueError("paired PSR evaluation requires a wrist-masked checkpoint")
    metadata = json.loads((ckpt / "aefd.json").read_text())
    dev, dev_hash = manifest or read_manifest(manifest_path, "dev")
    if metadata.get("dev_manifest_sha256", dev_hash) != dev_hash:
        raise ValueError("development manifest differs from the training split")
    protocol = {key: getattr(args, key) for key in PROTOCOL_KEYS}
    protocol |= {
        "checkpoint": str(ckpt),
        "weights_bytes": weights.stat().st_size,
        "weights_mtime_ns": weights.stat().st_mtime_ns,
        "norm_stats_sha256": hashlib.sha256(norm_path.read_bytes()).hexdigest(),
        "dev_manifest": str(manifest_path),
        "dev_manifest_sha256": dev_hash,
        "manifest_uids": [record_uid(row) for row in dev["records"]],
        "arm": metadata.get("arm"),
        "weights": metadata.get("weights"),
        "train_step": metadata.get("step"),
        "train_seed": metadata.get("seed"),
        "world_size": metadata.get("world_size"),
        "train_manifest_sha256": metadata.get("train_manifest_sha256"),
        "paired_distance_mask": metadata.get("paired_distance_mask"),
        "paraphrase_file_sha256": metadata.get("paraphrase_file_sha256"),
        "sd_schedule": metadata.get("sd_schedule"),
        "train_controls": {k: metadata.get("args", {}).get(k) for k in (
            "steps", "batch", "accum", "lr", "min_lr", "warmup", "clip", "train_max_token_len",
            "workers", "grad_checkpoint", "compile", "fused_ema")} | {
                k: metadata.get(k) for k in ("training_embedding_rows", "paired_sync", "packed_attention",
                                             "training_text_width")},
        "init": metadata.get("init"),
        "ema_decay": metadata.get("ema_decay"),
        "max_steps": args.max_steps or "benchmark_table",
        "input_contract": contract,
        "perturbation": "joint_fixed",
        "scene_setup": ("demo_xml_reset_gripper_before_init_state"
                        if dev.get("protocol") == PROTOCOL else "before_init_state"),
        "physics_digest": "state_bodies_and_sites",
        "sensor_noise": "camera_coordinates_control_step",
        "noise_seed": args.seed if args.noise_seed is None else args.noise_seed,
        "graph_batches": args.graph_batches,
        "fast_sim": args.fast_sim,
        "psr_definition": "mean(success_clean * success_perturbed) over valid pairs",
        "image_size": libero_env.RESIZE,
        "settle_steps": libero_env.NUM_STEPS_WAIT,
        "env_seed": args.seed,
    }
    path = out / "protocol.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if {key: previous.get(key) for key in protocol} != protocol:
            raise ValueError("paired evaluation protocol changed; use a new --out directory")
    else:
        path.write_text(json.dumps(protocol, indent=2))
    return protocol


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, help="openpi checkpoint directory")
    parser.add_argument("--dev-manifest", required=True,
                        help="dev.json written by aefd.data.paired_cache")
    parser.add_argument("--out", required=True)
    parser.add_argument("--norm-stats", default=None)
    parser.add_argument("--libero-home", default=None, help="rebind bddl files under this checkout")
    parser.add_argument("--seed", type=int, default=libero_env.SEED)
    parser.add_argument("--noise-seed", type=int, default=None,
                        help="Vary policy noise while keeping the environment seed fixed (defaults to --seed)")
    parser.add_argument("--flow-steps", type=int, default=10)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--fast-sim", action=argparse.BooleanOptionalAction, default=None,
                        help="Reuse compiled XML and render only requested cameras at decisions (default on)")
    parser.add_argument("--no-graphs", dest="graph_batches", action="store_const", const=[],
                        help="Disable CUDA Graphs for ten-step queries (batches 1 and 2)")
    parser.add_argument("--max-records", type=int, default=0, help="first N development records")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="per-episode step cap override; 0 keeps the benchmark table")
    args = parser.parse_args(argv)
    if args.max_steps < 0 or args.max_records < 0:
        parser.error("--max-steps and --max-records must be nonnegative")
    if args.flow_steps < 1 or args.replan_steps < 1:
        parser.error("--flow-steps and --replan-steps must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    contract = read_contract(Path(args.ckpt))
    for key in ("discrete_state", "action_horizon", "max_token_len", "wrist_mask"):
        setattr(args, key, contract[key])
    if args.replan_steps > args.action_horizon:
        raise ValueError("--replan-steps exceeds the checkpoint action horizon")
    # Every record carries a full MuJoCo XML. Validate and fingerprint a single
    # snapshot so a concurrent manifest update cannot change the recorded IDs.
    path = Path(args.dev_manifest)
    manifest = read_manifest(path, "dev")
    records = load_dev_records(path, manifest=manifest)
    protocol = record_protocol(args, out, manifest=manifest)
    del manifest
    if args.max_records:
        records = records[: args.max_records]
    results_path = out / "results.jsonl"
    selected = {record_uid(record) for record in records}
    done = {uid: row for uid, row in read_results(results_path).items() if uid in selected}
    pending = [record for record in records if record_uid(record) not in done]
    LOG.info("paired evaluation: %d record(s), %d already done", len(records), len(done))
    if not pending:
        summary = summarize(list(done.values()))
        summary["protocol"] = protocol
        (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    import torch

    from aefd.model import build_model, load_norm_stats, model_config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = model_config(action_horizon=protocol["action_horizon"],
                          discrete_state_input=bool(protocol["discrete_state"]))
    model = build_model(config, args.ckpt, device).eval()
    stats = load_norm_stats(args.norm_stats or checkpoint_stats(args.ckpt))
    policy = make_paired_policy(model, stats, args, device)
    libero_home = Path(args.libero_home) if args.libero_home else None
    started = time.time()
    scenes = libero_env.fast_simulation() if args.fast_sim else contextlib.nullcontext()
    with scenes, contextlib.closing(_EnvironmentPair()) as pair, results_path.open("a", buffering=1) as stream:
        for index, record in enumerate(pending, start=1):
            record = dict(record)
            record["resolved_bddl"] = str(resolve_bddl(record, libero_home))
            result = run_paired_record(record, policy, seed=args.seed, noise_seed=args.noise_seed,
                                       replan_steps=args.replan_steps,
                                       max_steps=args.max_steps or None,
                                       wrist_mask=args.wrist_mask, fast_sim=args.fast_sim,
                                       shared_pair=pair if args.fast_sim else None)
            stream.write(json.dumps(result, sort_keys=True) + "\n")
            stream.flush()
            done[result["uid"]] = result
            if index % 10 == 0 or index == len(pending):
                summary = summarize(list(done.values()))
                LOG.info("%d/%d done: psr=%s clean=%s perturbed=%s invalid=%d",
                         index, len(pending), summary["psr"], summary["success_rate_clean"],
                         summary["success_rate_perturbed"], summary["invalid"])
    summary = summarize(list(done.values()))
    summary["protocol"] = protocol
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    LOG.info("wrote %s in %.1fs", out / "summary.json", time.time() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
