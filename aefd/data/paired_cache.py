"""Build the strict paired offline cache of the December 18 design.

For every retained demonstration (docs/experiments/2026-12-18-demonstration-guided-mutual-
self-distillation.md §2):

* the demonstration's XML supplies the entire scene, including collision geometry, goal
  sites and the poses of the cabinets and stoves that vary between demonstrations;
* the clean branch is the same scene render with nothing applied;
* the perturbed branch applies one fixed **joint** perturbation to every frame: a LIBERO-plus
  aligned external-camera move, a light change and a background change rendered from the
  same simulator state, then appearance and sensor imaging ops.  Sensor noise is seeded per
  frame, so the same frame always gets the same noise;
* demonstrations are split *by demonstration* into a training and a development set, each
  with its own deterministic perturbation seed and its own manifest.  Development episodes
  also store their flattened simulator ``states`` (the closed-loop evaluator's init state).

Output layout::

    <out>/train/<suite>/*.npz      training pairs, one variant each
    <out>/dev/<suite>/*.npz        development pairs, one variant each
    <out>/parts/<suite>__<hash>.json   per-task reports (resumable)
    <out>/train.json               training manifest (demo, instruction, plan, readbacks)
    <out>/dev.json                 development manifest (scene XML, init states, plans)
    <out>/build.json               run summary (written by ``--merge``)

The npz format is exactly :func:`aefd.data.cache.write_episode`'s, so ``PairedDataset`` reads
both splits without a simulator.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import logging
import time
import xml.etree.ElementTree as ET
import zlib
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from aefd.data.cache import write_episode
from aefd.data.cameras import sample_camera_perturbation
from aefd.data.index import (
    HDF5_DEMO_GROUP,
    LeRobotEpisode,
    episodes_for_task,
    list_demos,
    pair_demos_with_episodes,
    read_lerobot_episode_arrays,
    read_lerobot_episodes,
    read_states,
    resolve_hdf5_path,
)
from aefd.data.paired_protocol import PROTOCOL, check_instruction, check_splits, fixed_paraphrase
from aefd.data.paired_scene import (
    InvalidPairError,
    build_paired_renderer,
    reset_demo_scene,
    static_scene_sha256,
    target_geometries,
    verify_camera_xml,
    verify_plan,
)
from aefd.data.pairs import (
    COLOR_TERMS,
    apply_appearance_ops,
    apply_sensor_ops,
    choose,
    signed_magnitude,
    tokens,
    uniform,
)
from aefd.data.pairs import (
    DEFAULT_CONFIG as PAIR_DEFAULT_CONFIG,
)
from aefd.data.render import ScenePerturbation, sample_perturbation
from aefd.data.render_cache import (
    SOURCE,
    SameStateEpisode,
    _workspace_z,
    build_env,
    read_demo_actions,
    read_demo_proprio,
    resolve_bddl_file,
)
from aefd.data.space import STATE_LAYOUT, robot_state

LOG = logging.getLogger("paired_cache")

SUFFIX = "_no_noops_1.0.0_lerobot"
SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")
#: image-domain factors the joint plan always applies
IMAGE_FACTORS = ("appearance", "sensor")
SCENE_FACTORS = ("camera", "lighting", "background")


def suite_name(short: str) -> str:
    return short if short.endswith(SUFFIX) else f"{short}{SUFFIX}"


def short_name(suite: str) -> str:
    return suite[: -len(SUFFIX)] if suite.endswith(SUFFIX) else suite


# --------------------------------------------------------------------------- pure pieces

def fixture_poses(xml_text: str) -> dict[str, dict[str, list[float]]]:
    """Fixed facility root poses from one demonstration's recorded MuJoCo XML.

    A fixture root is a ``worldbody/body`` whose name ends with ``_main`` and that carries
    no ``joint``/``freejoint`` child (the rule verified in the December 17 fixture audit).
    JSON-ready ``{"name": {"pos": [3], "quat": [4]}}``; an Object task with no fixtures
    returns an empty mapping.
    """
    root = ET.fromstring(xml_text)
    poses: dict[str, dict[str, list[float]]] = {}
    for node in root.findall("./worldbody/body"):
        name = node.get("name", "")
        if not name.endswith("_main"):
            continue
        if node.find("joint") is not None or node.find("freejoint") is not None:
            continue
        pos = np.fromstring(node.get("pos", "0 0 0"), sep=" ", dtype=np.float64)
        quat = np.fromstring(node.get("quat", "1 0 0 0"), sep=" ", dtype=np.float64)
        if (pos.shape != (3,) or quat.shape != (4,) or not np.isfinite(pos).all()
                or not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-12):
            raise ValueError(f"fixture {name!r} has malformed pose {pos} / {quat}")
        quat = quat / max(float(np.linalg.norm(quat)), 1e-12)
        poses[name] = {"pos": [float(v) for v in pos], "quat": [float(v) for v in quat]}
    return poses


def read_demo_xml(hdf5: Path, demo: str) -> str:
    """The demonstration's own MuJoCo XML stored in the HDF5 group attributes."""
    import h5py

    with h5py.File(hdf5, "r") as handle:
        attrs = handle[f"{HDF5_DEMO_GROUP}/{demo}"].attrs
        raw = attrs.get("model_file")
        if raw is None:
            raise ValueError(f"{hdf5}::{demo} records no model_file XML")
    if isinstance(raw, np.bytes_ | bytes):
        return bytes(raw).decode("utf-8")
    return str(raw)


def body_ids(renderer) -> dict[str, int]:
    """Name -> body id of the scene model, from the underlying MuJoCo model."""
    model = renderer.raw
    mujoco = renderer.mujoco
    out: dict[str, int] = {}
    for index in range(renderer.model.nbody):
        name = mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_BODY), index) or ""
        if name:
            out[name] = index
    return out


def restore_fixture_poses(renderer, ids: Mapping[str, int],
                          poses: Mapping[str, Mapping[str, Sequence[float]]],
                          *, task: str, demo: str) -> list[str]:
    """Write this demonstration's fixture root poses into the scene and verify the readback."""
    model = renderer.model
    missing = sorted(set(poses) - set(ids))
    if missing:
        raise ValueError(f"{task}::{demo}: fixture root(s) {missing} not in the scene model")
    for name, pose in poses.items():
        model.body_pos[ids[name]] = np.asarray(pose["pos"], dtype=np.float64)
        model.body_quat[ids[name]] = np.asarray(pose["quat"], dtype=np.float64)
    renderer.env.sim.forward()
    for name, pose in poses.items():
        index = ids[name]
        if not np.allclose(model.body_pos[index], pose["pos"], atol=1e-9):
            raise ValueError(f"{task}::{demo}: fixture position did not stick for {name}")
        if not np.allclose(model.body_quat[index], pose["quat"], atol=1e-9):
            raise ValueError(f"{task}::{demo}: fixture orientation did not stick for {name}")
    return sorted(poses)


def sample_appearance(rng: np.random.Generator, instruction: str, severity: str,
                      config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Appearance ops with the same colour-word protection the cache sampler uses."""
    cfg = dict(PAIR_DEFAULT_CONFIG["appearance"])
    if config is not None:
        cfg.update(dict(config))
    floor = float(cfg["floor"])
    colour_critical = bool(tokens(instruction) & COLOR_TERMS) and bool(cfg["protect_color_grounding"])
    actual = "mild" if colour_critical else severity
    options = ["brightness", "contrast", "saturation", "gamma"]
    if colour_critical:
        options.remove("saturation")
    n_ops = int(rng.integers(1, min(int(cfg["max_ops"]), len(options)) + 1))
    chosen = [str(op) for op in rng.choice(options, n_ops, replace=False)]
    values = {op: signed_magnitude(rng, cfg[op][actual], floor) for op in chosen}
    return {"ops": values, "order": chosen, "color_protected": colour_critical, "effective_severity": actual}


def sample_sensor(rng: np.random.Generator, severity: str) -> dict[str, Any]:
    cfg = PAIR_DEFAULT_CONFIG["sensor"]
    op = choose(rng, cfg["type_probs"])
    value: float | int = uniform(rng, cfg[op][severity])
    if op == "jpeg":
        value = round(value)
    return {"ops": {op: value}, "effective_severity": severity}


def sample_joint_plan(rng: np.random.Generator, renderer, instruction: str, seed: int) -> dict[str, Any]:
    """One fixed joint perturbation: camera + lighting + background + appearance + sensor."""
    cfg = PAIR_DEFAULT_CONFIG
    severity = choose(rng, cfg["severity_probs"])
    cam_id = renderer.camera_ids["agentview"]
    camera = sample_camera_perturbation(
        rng, renderer.model.cam_pos[cam_id], renderer.model.cam_quat[cam_id], _workspace_z(renderer))
    render_cfg = dict(cfg["render"])
    render_cfg["severity_probs"] = {severity: 1.0}
    lighting = sample_perturbation(rng, render_cfg, category="lighting", severity=severity)
    background = sample_perturbation(rng, render_cfg, category="background", severity=severity)
    appearance = sample_appearance(rng, instruction, severity, cfg.get("appearance"))
    sensor = sample_sensor(rng, severity)
    return {
        "category": "joint",
        "severity": severity,
        "seed": int(seed),
        "camera": camera.as_dict(),
        "lighting": lighting.as_dict(),
        "background": background.as_dict(),
        "appearance": appearance,
        "sensor": sensor,
        "applied": list(SCENE_FACTORS) + list(IMAGE_FACTORS),
    }


def scene_perturbations(plan: Mapping[str, Any]) -> list[ScenePerturbation]:
    """The three render-time perturbations of a joint plan, ready for ``apply_scene``."""
    return [ScenePerturbation(category=part["category"], severity=part["severity"],
                              parameters=part["parameters"])
            for part in (plan[name] for name in SCENE_FACTORS)]


def apply_frame_ops(images: Mapping[str, np.ndarray], plan: Mapping[str, Any],
                    frame_index: int) -> dict[str, np.ndarray]:
    """Appearance on every camera, sensor imaging on agentview with per-frame noise."""
    out = {camera: np.asarray(value, dtype=np.uint8) for camera, value in images.items()}
    order = [camera for camera in out if camera != "agentview_image"] + (
        ["agentview_image"] if "agentview_image" in out else [])
    appearance = plan.get("appearance", {}).get("ops") or {}
    if appearance:
        # JSON manifests sort mapping keys. Preserve the sampled composition
        # order explicitly since gamma and contrast, for example, do not commute.
        appearance = {key: appearance[key] for key in plan["appearance"].get("order", appearance)}
        pil = [Image.fromarray(out[camera], "RGB") for camera in order]
        result = apply_appearance_ops(pil, appearance)
        for camera, image in zip(order, result, strict=True):
            out[camera] = np.asarray(image, dtype=np.uint8)
    sensor = plan.get("sensor", {}).get("ops") or {}
    if sensor and "agentview_image" in out:
        rng = np.random.default_rng([int(plan["seed"]), int(frame_index), 17])
        image = Image.fromarray(out["agentview_image"], "RGB")
        out["agentview_image"] = np.asarray(apply_sensor_ops([image], sensor, rng)[0], dtype=np.uint8)
    return out


def choose_dev_demos(demos: Sequence[str], *, suite: str, task: str, split_seed: int,
                     fraction: float) -> set[str]:
    """Deterministic per-demonstration development split for one task.

    At least one demonstration stays in training; a single-demonstration task has no
    development holdout rather than an empty training set.
    """
    demos = sorted(demos)
    if len(demos) < 2 or fraction <= 0.0:
        return set()
    count = max(1, round(fraction * len(demos)))
    count = min(count, len(demos) - 1)
    digest = zlib.crc32(f"{split_seed}/{suite}/{task}".encode()) % (2**32)
    order = np.random.default_rng(digest).permutation(len(demos))
    return {demos[int(index)] for index in order[:count]}


def demo_seed(seed: int, split: str, suite: str, task: str, demo: str, attempt: int = 0) -> int:
    digest = zlib.crc32(f"{seed}/{split}/{suite}/{task}/{demo}/{attempt}".encode())
    return int((seed * 1_000_003 + digest) % (2**31 - 1))


def verify_joint_plan(renderer, state, plan, targets) -> dict:
    """Check all five effects on the external camera before rendering the full trajectory."""
    audit, image = verify_plan(renderer, state, scene_perturbations(plan), targets)
    key = "agentview_image"
    appearance = apply_frame_ops({key: image}, plan | {"sensor": {}}, 0)[key]
    sensor = apply_frame_ops({key: appearance}, plan | {"appearance": {}}, 0)[key]
    for name, before, after in (("appearance", image, appearance), ("sensor", appearance, sensor)):
        delta = float(np.abs(before.astype(np.int16) - after).mean())
        if delta == 0:
            raise InvalidPairError(f"{name} did not change the external image")
        audit["factor_mae"][name] = delta
    return audit


# --------------------------------------------------------------------------- rendering

def action_alignment(actions: np.ndarray, reference: np.ndarray, tolerance: float | None) -> dict:
    """Check every command after the cheaper, sampled pairing tie-break.

    The local LeRobot conversion uses 1 for open and 0 for closed. The command
    stored in the cache is the original HDF5 command, including its signed gripper.
    """
    if actions.shape != reference.shape or actions.shape[1:] != (7,) or not len(actions):
        raise InvalidPairError("expert action and LeRobot frame counts or widths differ")
    delta = float(np.abs(actions[:, :6] - reference[:, :6]).max())
    gripper = float(np.abs(actions[:, 6] - (1 - 2 * reference[:, 6])).max())
    if not np.isfinite([delta, gripper]).all() or (tolerance is not None and max(delta, gripper) > tolerance):
        raise InvalidPairError(f"action mismatch: maximum OSC error {delta:g}, gripper error {gripper:g}")
    return {"action_max_abs6": delta, "action_max_abs_gripper": gripper}


def _render_and_write(*, out_root: Path, split: str, short: str, renderer, plan,
                      states: np.ndarray, actions: np.ndarray,
                      suite: str, task: str, seed: int, episode_index: int,
                      store_states: bool, quality: int) -> tuple[Path, bool]:
    """Render both branches of one demonstration under the fixed plan and write the episode."""
    cameras = [f"{name}_image" for name in renderer.camera_keys]
    proprio = np.empty((len(states), len(STATE_LAYOUT)), dtype=np.float32)

    def render_branch(*, perturbed: bool) -> dict[str, np.ndarray]:
        frames = {}
        for index, state in enumerate(states):
            # The recorded obs arrays can be post-action or come from another
            # replay. Use the observation that actually produced this image.
            obs = renderer.observation(state)
            measured = robot_state(obs)
            if not np.isfinite(measured).all() or (perturbed and not np.array_equal(measured, proprio[index])):
                raise InvalidPairError(f"invalid or mismatched robot state at frame {index}")
            if not perturbed:
                proprio[index] = measured
            rendered = {camera: obs[camera] for camera in cameras}
            if perturbed:
                rendered = apply_frame_ops(rendered, plan, index)
            for camera, pixels in rendered.items():
                if index == 0:
                    frames[camera] = np.empty((len(states), *pixels.shape), dtype=np.uint8)
                frames[camera][index] = pixels
        return frames

    # observation() restores the full recorded state at every frame. The camera,
    # light and materials are constant for the whole trajectory.
    clean = render_branch(perturbed=False)
    try:
        renderer.apply_scene(scene_perturbations(plan))
        perturbed = render_branch(perturbed=True)
    finally:
        renderer.restore()
    changed_any = any(not np.array_equal(clean[camera][i], perturbed[camera][i])
                      for i in range(len(states)) for camera in cameras)
    episode = SameStateEpisode(
        suite=suite,
        task=task,
        source=SOURCE,
        seed=seed,
        proprio=proprio,
        actions=np.asarray(actions, dtype=np.float64),
        images=clean,
        perturbed_variants=[{
            "images": perturbed,
            "perturbation": dict(plan),
        }],
        states=np.asarray(states, dtype=np.float64) if store_states else None,
    )
    path = write_episode(Path(out_root) / split / short, episode, episode_index, quality=quality)
    return path, changed_any


def prune_task(directory: Path, suite: str, task: str) -> int:
    """Delete half-written episodes of one task from an interrupted earlier attempt."""
    prefix = f"{suite}__{task.replace(' ', '_')[:60]}__"
    removed = 0
    if directory.is_dir():
        for path in directory.glob(f"{prefix}*.npz"):
            path.unlink()
            removed += 1
    return removed


def build_task_paired(*, out: Path, hdf5_root: Path, suite: str, task: str,
                      episodes: Sequence[LeRobotEpisode],
                      episode_states: Mapping[int, np.ndarray] | None,
                      episode_actions: Mapping[int, np.ndarray] | None,
                      paraphrases: Mapping[str, Sequence[str]] | None,
                      resolution: int, seed: int, split_seed: int, dev_fraction: float,
                      action_tolerance: float | None = 0.05, quality: int = 95) -> dict[str, Any]:
    """Render every paired demonstration of one task into train and dev splits."""
    out = Path(out)
    hdf5 = resolve_hdf5_path(hdf5_root, suite, task)
    demos = sorted(list_demos(hdf5))
    demo_states = {demo: read_states(hdf5, demo) for demo in demos}
    demo_proprio = {demo: read_demo_proprio(hdf5, demo) for demo in demos}
    demo_actions = {demo: read_demo_actions(hdf5, demo) for demo in demos}
    task_episodes = episodes_for_task(episodes, task)
    if not task_episodes:
        raise ValueError(f"no LeRobot episode carries the task {task!r}")
    pairs, unmatched_demos, unmatched_episodes = pair_demos_with_episodes(
        {demo: len(states) for demo, states in demo_states.items()}, task_episodes,
        demo_proprio=demo_proprio, episode_states=episode_states,
        demo_actions=demo_actions, episode_actions=episode_actions,
        action_tolerance=action_tolerance)
    dev_demos = choose_dev_demos([demo for demo, _ in pairs], suite=suite, task=task,
                                 split_seed=split_seed, fraction=dev_fraction)
    short = short_name(suite)
    bddl = resolve_bddl_file(hdf5)
    options = (paraphrases or {}).get(task)
    if not options:
        raise ValueError(f"missing verified paraphrases for {task!r}")
    for option in options:
        check_instruction(task, option)
    prune_task(out / "train" / short, suite, task)
    prune_task(out / "dev" / short, suite, task)
    train_records: list[dict[str, Any]] = []
    dev_records: list[dict[str, Any]] = []
    rejected: list[dict] = []
    retries: list[dict] = []
    frames = 0
    env = build_env(bddl, resolution, wrist_mask=True, reset=False)
    try:
        static_xml = None
        for demo, lerobot_episode in pairs:
            split = "dev" if demo in dev_demos else "train"
            states = demo_states[demo]
            if len(states) < 1:
                rejected.append({"demo": demo, "reason": "no frames"})
                continue
            index = lerobot_episode.episode_index
            if len(demo_actions[demo]) != len(states):
                rejected.append({"demo": demo, "reason": "different action and simulator state lengths"})
                continue
            try:
                alignment = (action_alignment(demo_actions[demo], episode_actions[index], action_tolerance)
                             if episode_actions is not None else {})
            except InvalidPairError as exc:
                rejected.append({"demo": demo, "reason": str(exc)})
                continue
            for reset in range(2):
                try:
                    xml = read_demo_xml(hdf5, demo)
                    poses = fixture_poses(xml)
                    fingerprint = static_scene_sha256(xml, poses)
                    if reset or fingerprint != static_xml:
                        static_xml = None
                        reset_demo_scene(env, xml)
                        renderer = build_paired_renderer(env)
                        ids, targets = body_ids(renderer), target_geometries(renderer)
                    if states.shape[1:] != env.get_sim_state().shape:
                        raise ValueError("simulator state width differs from the demonstration XML")
                    restored = restore_fixture_poses(renderer, ids, poses, task=task, demo=demo)
                    verify_camera_xml(renderer, xml)
                    static_xml = fingerprint
                    break
                except (ValueError, KeyError, ET.ParseError) as exc:
                    (rejected if reset else retries).append({"demo": demo, "reason": f"scene restore: {exc}"})
            else:
                continue

            for attempt in range(3):
                plan_seed = demo_seed(seed, split, suite, task, demo, attempt)
                try:
                    plan = sample_joint_plan(np.random.default_rng(plan_seed), renderer, task, plan_seed)
                    audit = verify_joint_plan(renderer, states[0], plan, targets)
                except ValueError as exc:
                    retries.append({"demo": demo, "seed": plan_seed, "reason": str(exc)})
                    continue
                try:
                    path, changed = _render_and_write(
                        out_root=out, split=split, short=short, renderer=renderer, plan=plan,
                        states=states, actions=demo_actions[demo],
                        suite=suite, task=task, seed=plan_seed, episode_index=index,
                        store_states=(split == "dev"), quality=quality)
                except InvalidPairError as exc:
                    retries.append({"demo": demo, "seed": plan_seed, "reason": str(exc)})
                    continue
                if changed:
                    break
                path.unlink(missing_ok=True)
                retries.append({"demo": demo, "seed": plan_seed, "reason": "identity perturbation"})
            else:
                rejected.append({"demo": demo, "reason": f"three invalid plans: {retries[-1]['reason']}"})
                continue
            frames += len(states)
            record = {
                "suite": suite, "task": task, "episode_index": index, "demo": demo,
                "file": str(path.relative_to(out)), "instruction": task,
                "paraphrase": fixed_paraphrase(task, options, path.name), "bddl": str(bddl),
                "perturbation": plan, "fixture_poses": poses, "fixture_restored": restored,
                "plan_attempt": attempt, "frames": len(states), "resolution": int(resolution),
                "model_xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
                "static_xml_sha256": fingerprint, "proprio_source": "replayed_state", **alignment, **audit,
            }
            if split == "dev":
                dev_records.append(record | {"init_state": states[0].tolist(), "model_xml": xml})
            else:
                train_records.append(record)
    finally:
        env.close()
    train_files = [Path(row["file"]).name for row in train_records]
    return {
        "protocol": PROTOCOL,
        "task": task,
        "hdf5": str(hdf5),
        "bddl": str(bddl),
        "demos": len(demos),
        "episodes": len(task_episodes),
        "paired": len(pairs),
        "episodes_kept": len(train_files) + len(dev_records),
        "train_episodes": len(train_files),
        "dev_episodes": len(dev_records),
        "frames": frames,
        "train_files": sorted(train_files),
        "train_records": train_records,
        "retries": retries,
        "dev_records": sorted(dev_records, key=lambda record: record["episode_index"]),
        "rejected": rejected,
        "unmatched_demos": unmatched_demos,
        "unmatched_episodes": unmatched_episodes,
    }


# --------------------------------------------------------------------------- driver

def frames_by_task(episodes: Sequence[LeRobotEpisode]) -> dict[str, int]:
    weights: dict[str, int] = {}
    for episode in episodes:
        for task in episode.tasks:
            weights[task] = weights.get(task, 0) + int(episode.length)
    return weights


def plan_jobs(weights: Mapping[str, Mapping[str, int]], world: int):
    """Longest-processing-time-first assignment of tasks to ranks (same idea as build_pairs)."""
    if world < 1:
        raise ValueError(f"world must be >= 1, got {world}")
    jobs = sorted(((frames, suite, task) for suite, tasks in weights.items()
                   for task, frames in tasks.items()), key=lambda item: (-item[0], item[1], item[2]))
    heap = [(0, rank) for rank in range(world)]
    heapq.heapify(heap)
    assigned: list[list[tuple[str, str, int]]] = [[] for _ in range(world)]
    for frames, suite, task in jobs:
        load, rank = heapq.heappop(heap)
        assigned[rank].append((suite, task, frames))
        heapq.heappush(heap, (load + frames, rank))
    return assigned


def _report_path(out: Path, suite: str, task: str) -> Path:
    return Path(out) / "parts" / f"{short_name(suite)}__{zlib.crc32(task.encode()):08x}.json"


def _report_complete(out: Path, report: dict[str, Any]) -> bool:
    if report.get("protocol") == PROTOCOL:
        train, dev = report.get("train_records", []), report.get("dev_records", [])
        if (len(train) != report.get("train_episodes") or len(dev) != report.get("dev_episodes")
                or sorted(Path(row["file"]).name for row in train) != sorted(report.get("train_files", []))):
            return False
    if not all((Path(out) / "train" / short_name(report.get("suite", "")) / name).is_file()
               for name in report.get("train_files", [])):
        return False
    return all((Path(out) / record["file"]).is_file()
               for record in report.get("dev_records", []))


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
    tmp.replace(path)


def merge(out: Path, *, commit: str = "unknown") -> dict[str, Any]:
    """Validate and publish distinct training and development manifests."""
    out = Path(out)
    reports = [json.loads(path.read_text()) for path in sorted((out / "parts").glob("*.json"))]
    suites: dict[str, dict[str, Any]] = {}
    dev_records: list[dict[str, Any]] = []
    train_records = []
    categories: Counter[str] = Counter()
    if not reports:
        raise ValueError("no task reports to merge")
    settings = reports[0].get("settings")
    for report in reports:
        if report.get("protocol") != PROTOCOL or not _report_complete(out, report):
            raise ValueError("incomplete or older paired cache, use a fresh output directory")
        if report.get("settings") != settings:
            raise ValueError("cannot merge paired tasks built with different settings")
        train_records.extend(report["train_records"])
        short = short_name(report["suite"])
        entry = suites.setdefault(short, {"tasks": 0, "train_episodes": 0, "dev_episodes": 0,
                                          "frames": 0, "rejected": 0})
        entry["tasks"] += 1
        entry["train_episodes"] += report.get("train_episodes", 0)
        entry["dev_episodes"] += report.get("dev_episodes", 0)
        entry["frames"] += report.get("frames", 0)
        entry["rejected"] += len(report.get("rejected", []))
        dev_records.extend(report.get("dev_records", []))
        for record in report.get("dev_records", []):
            categories[record["perturbation"]["category"]] += 1
    check_splits(train_records, dev_records)
    for records in (train_records, dev_records):
        records.sort(key=lambda record: (record["suite"], record["task"], record["episode_index"]))
    build = {
        "source": "paired_fixed",
        "settings": settings,
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "commit": commit,
        "suites": suites,
        "totals": {
            "tasks": sum(entry["tasks"] for entry in suites.values()),
            "train_episodes": sum(entry["train_episodes"] for entry in suites.values()),
            "dev_episodes": sum(entry["dev_episodes"] for entry in suites.values()),
            "frames": sum(entry["frames"] for entry in suites.values()),
            "rejected": sum(entry["rejected"] for entry in suites.values()),
            "dev_perturbation_categories": dict(sorted(categories.items())),
        },
    }
    for split, records in (("train", train_records), ("dev", dev_records)):
        write_json_atomic(out / f"{split}.json", {
            "protocol": PROTOCOL, "split": split, "perturbation": "joint",
            "wrist_mask": True, "settings": settings, "records": records,
        })
    write_json_atomic(out / "build.json", build)
    return build


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="LIBERO data root: <suite>_no_noops_1.0.0_lerobot/ and hdf5/")
    parser.add_argument("--out", type=Path, required=True, help="paired cache root")
    parser.add_argument("--suites", nargs="+", default=list(SUITES))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--limit-tasks", type=int, default=0)
    parser.add_argument("--merge", action="store_true", help="only fold reports into manifests")
    parser.add_argument("--paraphrase-file", type=Path,
                        default=Path(__file__).resolve().parents[2] / "data/paraphrases_libero_v1.json")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--dev-fraction", type=float, default=0.1)
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--commit", default="unknown")
    args = parser.parse_args(argv)
    if args.world < 1 or not 0 <= args.rank < args.world or args.limit_tasks < 0:
        parser.error("invalid --rank, --world or --limit-tasks")
    if not 0 <= args.dev_fraction < 1:
        parser.error("--dev-fraction must be in [0, 1)")
    if args.resolution < 1 or not 0 <= args.quality <= 100:
        parser.error("--resolution must be positive and --quality in [0, 100]")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(args.out)
    if args.merge:
        build = merge(out, commit=args.commit)
        LOG.info("merged %s episode(s) over %s task(s) into %s", build["totals"]["train_episodes"]
                 + build["totals"]["dev_episodes"], build["totals"]["tasks"], out)
        return 0
    world = args.world
    data_root = Path(args.data_root)
    episodes = {short: read_lerobot_episodes(data_root / suite_name(short)) for short in args.suites}
    weights = {short: frames_by_task(found) for short, found in episodes.items()}
    mine = plan_jobs(weights, world)[args.rank]
    if args.limit_tasks:
        mine = mine[: args.limit_tasks]
    bank = args.paraphrase_file.read_bytes()
    paraphrases = json.loads(bank)
    if not isinstance(paraphrases, dict) or not all(isinstance(v, list) for v in paraphrases.values()):
        raise ValueError("expected a paraphrase bank mapping tasks to lists of rewrites")
    settings = {key: getattr(args, key) for key in ("seed", "split_seed", "dev_fraction", "resolution", "quality")}
    settings["paraphrase_file_sha256"] = hashlib.sha256(bank).hexdigest()
    LOG.info("rank %d/%d: %d task(s)", args.rank, world, len(mine))
    started = time.perf_counter()
    pending = []
    for short, task, _frames in mine:
        report_path = _report_path(out, suite_name(short), task)
        if report_path.is_file():
            recorded = json.loads(report_path.read_text())
            if (recorded.get("train_files") or recorded.get("dev_records")) and recorded.get("protocol") != PROTOCOL:
                raise ValueError(f"{out}: older paired cache, choose a fresh --out")
            if recorded.get("settings", settings) != settings:
                raise ValueError(f"{out}: paired cache settings changed, choose a fresh --out")
            if _report_complete(out, recorded):
                LOG.info("[%s/%s] already built, skipping", short, task)
                continue
        pending.append((short, task, report_path))

    # The frame counts are enough for scheduling. Read LeRobot's state and
    # action columns only for the unfinished tasks owned by this rank.
    arrays = {}
    for short, task, report_path in pending:
        if short not in arrays:
            tasks = {name.strip().lower() for suite, name, _ in pending if suite == short}
            selected = [episode for episode in episodes[short]
                        if any(name.strip().lower() in tasks for name in episode.tasks)]
            arrays[short] = read_lerobot_episode_arrays(data_root / suite_name(short), selected)
        began = time.perf_counter()
        report = build_task_paired(
            out=out, hdf5_root=data_root / "hdf5", suite=suite_name(short), task=task,
            episodes=episodes[short], episode_states=arrays[short][0],
            episode_actions=arrays[short][1], paraphrases=paraphrases,
            resolution=args.resolution, seed=args.seed, split_seed=args.split_seed,
            dev_fraction=args.dev_fraction, quality=args.quality)
        report |= {"suite": suite_name(short), "rank": args.rank, "settings": settings,
                   "seconds": round(time.perf_counter() - began, 1)}
        write_json_atomic(report_path, report)
        LOG.info("[%s/%s] %d episode(s) (%d train, %d dev), %d frame(s), %d rejected, %.1fs",
                 short, task, report["episodes_kept"], report["train_episodes"],
                 report["dev_episodes"], report["frames"], len(report["rejected"]),
                 time.perf_counter() - began)
    LOG.info("rank %d/%d done in %.1f min", args.rank, world, (time.perf_counter() - started) / 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
