"""Build and verify same-state LIBERO pairs from each demonstration's own scene XML.

The v3 cache contains every HDF5 demonstration, an original instruction and
one fixed camera change per demo. Shared rewrites and both views' sensor
and color transformations run online. The v2 cache also pairs to LeRobot,
uses a fixed five-factor perturbation, and reserves a development split.

Output layout::

    <out>/train/<suite>/*.npz      training pairs, one variant each
    <out>/dev/<suite>/*.npz        v2 development pairs, one variant each
    <out>/parts/<suite>__<hash>.json   per-task reports (resumable)
    <out>/train.json               training manifest (demo, instruction, plan, readbacks)
    <out>/dev.json                 v2 development manifest (scene XML, init states, plans)
    <out>/build.json               run summary (written by ``--merge``)
    <out>/readback.json            v3 source, image and camera verification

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
from aefd.data.cameras import (
    PLUS_CLASSES,
    camera_pose_v3,
    redraw_camera_v3,
    sample_camera_perturbation,
    sample_camera_v3,
    v3_plan_seed,
)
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
    task_from_hdf5_path,
)
from aefd.data.paired_protocol import (
    CAMERA_V3_SEED,
    PROTOCOL,
    PROTOCOL_V3,
    V3_MIN_TARGET_PIXELS,
    check_instruction,
    check_plan_v3,
    check_splits,
    fixed_paraphrase,
    insufficient_targets,
    read_manifest,
)
from aefd.data.paired_scene import (
    InvalidPairError,
    build_paired_renderer,
    camera_pose,
    reset_demo_scene,
    same_camera,
    static_scene_sha256,
    target_geometries,
    verify_camera_xml,
    verify_plan,
    visible_pixels,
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
        return _demo_xml(handle[f"{HDF5_DEMO_GROUP}/{demo}"])


def _demo_xml(group) -> str:
    raw = group.attrs.get("model_file")
    if raw is None:
        raise ValueError(f"{group.file.filename}::{group.name} records no model_file XML")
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


# =========================================================================== v3 camera-only cache

V3_MAX_CAMERA_ATTEMPTS = 32


def v3_suite_directory(hdf5_root: Path, short: str) -> Path:
    """The no-noops HDF5 directory for one short suite name."""
    for candidate in (Path(hdf5_root) / f"{short}_no_noops", Path(hdf5_root) / short):
        if candidate.is_dir():
            return candidate
    return Path(hdf5_root) / f"{short}_no_noops"


def v3_task_entries(hdf5_root: Path, suites: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """All per-task HDF5 files, sorted across all four suites.

    The global sorted position is the ``task_index`` used by the public
    ``SeedSequence([42, task_index, demo_id])`` camera draw.  It is computed over
    all canonical suites and files even when a worker builds only one rank's
    subset, so process count and resume cannot change a demonstration's plan.
    """
    entries: list[dict[str, Any]] = []
    ordered: list[tuple[str, Path]] = []
    for short in SUITES:
        directory = v3_suite_directory(hdf5_root, short)
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*_demo.hdf5")):
            ordered.append((short, path))
    ordered.sort(key=lambda item: (item[0], item[1].name))
    for task_index, (short, path) in enumerate(ordered):
        entries.append({
            "short": short,
            "suite": suite_name(short),
            "task": task_from_hdf5_path(path),
            "hdf5": path,
            "task_index": task_index,
        })
    if suites is not None:
        wanted = set(suites)
        entries = [entry for entry in entries if entry["short"] in wanted]
    return entries


def v3_suite_demo_indices(hdf5_root: Path, short: str) -> dict[tuple[str, str], int]:
    """Suite-unique, stable episode number for every ``(hdf5 filename, demo)``.

    Enumerating every task file and demo in sorted order makes the cache filename
    unique across tasks (``demo_0`` exists in every task) and independent of the
    worker count or of which demos a resumed run has already built.
    """
    directory = v3_suite_directory(hdf5_root, short)
    mapping: dict[tuple[str, str], int] = {}
    index = 0
    if not directory.is_dir():
        return mapping
    for path in sorted(directory.glob("*_demo.hdf5")):
        for demo in list_demos(path):
            mapping[(path.name, demo)] = index
            index += 1
    return mapping


def v3_demo_lengths(hdf5: Path) -> dict[str, int]:
    """Frame count per demo without decoding any observation array."""
    import h5py

    with h5py.File(hdf5, "r") as handle:
        return {demo: int(handle[f"{HDF5_DEMO_GROUP}/{demo}/states"].shape[0])
                for demo in list_demos(hdf5)}


def _audit_camera_plan_v3(renderer, state, clean_pose: dict, clean_image: np.ndarray,
                          clean_pixels: Mapping[str, int], targets, nominal_pos: np.ndarray,
                          nominal_quat: np.ndarray, params: Mapping[str, Any], *,
                          min_target_pixels: int = V3_MIN_TARGET_PIXELS) -> dict[str, Any]:
    """Apply one absolute camera plan to the first frame and report what happened."""
    target_pos, target_quat = camera_pose_v3(nominal_pos, nominal_quat, params)
    clean_pixels = {name: int(count) for name, count in clean_pixels.items()}
    reason: str | None = None
    measured = None
    moved: dict[str, int] = {}
    effect_mae = 0.0
    try:
        renderer.apply_camera_pose(target_pos, target_quat)
        measured = camera_pose(renderer)
        if same_camera(clean_pose, measured):
            reason = "extrinsic_unchanged"
        else:
            observed = renderer.render(state)["agentview_image"]
            moved = {name: int(count) for name, count in visible_pixels(renderer, targets, observed).items()}
            hidden = insufficient_targets(clean_pixels, moved, min_target_pixels)
            effect_mae = float(np.abs(observed.astype(np.int16) - clean_image.astype(np.int16)).mean())
            if hidden:
                reason = ("target_disappeared:" if any(not moved.get(k, 0) for k in hidden)
                          else "target_too_small:") + ",".join(hidden)
            elif effect_mae <= 0.0:
                reason = "identity_image"
    finally:
        renderer.restore()
    return {
        "reason": reason,
        "requested_position": [float(value) for value in target_pos],
        "requested_quat": [float(value) for value in target_quat],
        "measured_pose": measured,
        "target_pixels": moved,
        "clean_pixels": clean_pixels,
        "effect_mae": effect_mae,
    }


def _render_and_write_camera_v3(*, out_root: Path, short: str, renderer, plan: Mapping[str, Any],
                                target_pose: tuple[np.ndarray, np.ndarray], states: np.ndarray,
                                actions: np.ndarray, suite: str, task: str, seed: int,
                                episode_index: int, quality: int) -> tuple[Path, bool]:
    """Render clean and perturbed external-camera views of every stored state."""
    cameras = [f"{name}_image" for name in renderer.camera_keys]
    if cameras != ["agentview_image"]:
        raise InvalidPairError(f"v3 renders only the external camera, got {cameras}")
    count = len(states)
    proprio = np.empty((count, len(STATE_LAYOUT)), dtype=np.float32)
    clean: dict[str, np.ndarray] = {}
    for index, state in enumerate(states):
        obs = renderer.observation(state)
        measured = robot_state(obs)
        if not np.isfinite(measured).all():
            raise InvalidPairError(f"invalid robot state at frame {index}")
        proprio[index] = measured
        for camera in cameras:
            pixels = np.asarray(obs[camera], dtype=np.uint8)
            if index == 0:
                clean[camera] = np.empty((count, *pixels.shape), dtype=np.uint8)
            clean[camera][index] = pixels
    perturbed: dict[str, np.ndarray] = {}
    target_pos, target_quat = target_pose
    try:
        renderer.apply_camera_pose(target_pos, target_quat)
        for index, state in enumerate(states):
            obs = renderer.observation(state)
            measured = robot_state(obs)
            if not np.isfinite(measured).all() or not np.array_equal(measured, proprio[index]):
                raise InvalidPairError(f"invalid or mismatched robot state at frame {index}")
            for camera in cameras:
                pixels = np.asarray(obs[camera], dtype=np.uint8)
                if index == 0:
                    perturbed[camera] = np.empty((count, *pixels.shape), dtype=np.uint8)
                perturbed[camera][index] = pixels
    finally:
        renderer.restore()
    changed_any = any(not np.array_equal(clean[camera][index], perturbed[camera][index])
                      for index in range(count) for camera in cameras)
    if not changed_any:
        raise InvalidPairError("identity camera perturbation")
    episode = SameStateEpisode(
        suite=suite,
        task=task,
        source=SOURCE,
        seed=seed,
        proprio=proprio,
        actions=np.asarray(actions, dtype=np.float64),
        images=clean,
        perturbed_variants=[{"images": perturbed, "perturbation": dict(plan)}],
        states=None,
    )
    path = write_episode(Path(out_root) / "train" / short, episode, episode_index, quality=quality)
    return path, changed_any


def build_task_camera_v3(*, out: Path, hdf5_root: Path, short: str, suite: str, task: str,
                         hdf5: Path, task_index: int, demo_indices: Mapping[tuple[str, str], int],
                         limit_demos: int, resolution: int, seed: int = CAMERA_V3_SEED,
                         quality: int = 95, min_target_pixels: int = V3_MIN_TARGET_PIXELS) -> dict[str, Any]:
    """Build the v3 camera-only paired episodes of one task directly from HDF5."""
    out = Path(out)
    if seed != CAMERA_V3_SEED:
        raise ValueError(f"v3 camera sampling is pinned to seed {CAMERA_V3_SEED}, got {seed}")
    if min_target_pixels < 1:
        raise ValueError("min_target_pixels must be positive")
    hdf5 = Path(hdf5)
    bddl = resolve_bddl_file(hdf5)
    demos = list_demos(hdf5)
    if limit_demos:
        demos = demos[: int(limit_demos)]
    prune_task(out / "train" / short, suite, task)
    records: list[dict[str, Any]] = []
    files: list[str] = []
    rejected: list[dict[str, Any]] = []
    retries: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    redraw_total = 0
    redrawn_demos = 0
    frames = 0
    static_xml: str | None = None
    renderer = None
    ids: dict[str, int] = {}
    targets = {}
    env = build_env(bddl, resolution, wrist_mask=True, reset=False)
    try:
        for demo in demos:
            try:
                states = read_states(hdf5, demo)
                actions = read_demo_actions(hdf5, demo)
                xml = read_demo_xml(hdf5, demo)
                poses = fixture_poses(xml)
                fingerprint = static_scene_sha256(xml, poses)
            except (ValueError, KeyError, OSError) as exc:
                rejected.append({"demo": demo, "reason": f"source read: {exc}"})
                continue
            if len(states) < 1:
                rejected.append({"demo": demo, "reason": "no frames"})
                continue
            if len(actions) != len(states):
                rejected.append({"demo": demo, "reason": "different action and simulator state lengths"})
                continue
            restored = None
            for reset in range(2):
                try:
                    if reset or fingerprint != static_xml:
                        static_xml = None
                        reset_demo_scene(env, xml)
                        renderer = build_paired_renderer(env)
                        ids = body_ids(renderer)
                        targets = target_geometries(renderer)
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
            if renderer is None:
                rejected.append({"demo": demo, "reason": "scene restore did not initialise a renderer"})
                continue
            cam_id = renderer.camera_ids["agentview"]
            nominal_pos = np.asarray(renderer.model.cam_pos[cam_id], dtype=np.float64).copy()
            nominal_quat = np.asarray(renderer.model.cam_quat[cam_id], dtype=np.float64).copy()
            clean_pose = camera_pose(renderer)
            clean_image = np.asarray(renderer.render(states[0])["agentview_image"], dtype=np.uint8)
            clean_pixels = visible_pixels(renderer, targets, clean_image)

            demo_id = int(str(demo).split("_")[-1])
            components = [CAMERA_V3_SEED, int(task_index), demo_id]
            base_rng = np.random.default_rng(np.random.SeedSequence(components))
            first = sample_camera_v3(base_rng)
            class_name = str(first.pop("category"))
            original = {key: int(first[key]) for key in ("horizon", "vertical", "scale", "end_rot", "end_vert")}
            redraws: list[dict[str, Any]] = []
            accepted: tuple[int, dict[str, int], dict[str, Any]] | None = None
            for attempt in range(V3_MAX_CAMERA_ATTEMPTS):
                params = original if attempt == 0 else redraw_camera_v3(
                    CAMERA_V3_SEED, task_index, demo_id, class_name, attempt)
                audit = _audit_camera_plan_v3(
                    renderer, states[0], clean_pose, clean_image, clean_pixels, targets,
                    nominal_pos, nominal_quat, params, min_target_pixels=min_target_pixels)
                if audit["reason"] is None:
                    accepted = (attempt, params, audit)
                    break
                redraws.append({"attempt": attempt, "params": params, "reason": audit["reason"]})
            if accepted is None:
                last = redraws[-1]["reason"] if redraws else "no attempt"
                rejected.append({
                    "demo": demo,
                    "reason": f"no valid camera plan after {V3_MAX_CAMERA_ATTEMPTS} attempts: {last}",
                })
                continue
            attempt, params, audit = accepted
            plan_seed = v3_plan_seed(CAMERA_V3_SEED, task_index, demo_id)
            plan = {
                "category": "camera",
                "severity": class_name,
                "applied": ["camera"],
                "seed": plan_seed,
                "seed_components": components,
                "attempt": attempt,
                "camera": {
                    "class": class_name,
                    "params": params,
                    "original": original,
                    "redraws": redraws,
                    "redraw_count": len(redraws),
                },
            }
            check_plan_v3(plan)
            episode_index = int(demo_indices[(hdf5.name, demo)])
            try:
                path, _changed = _render_and_write_camera_v3(
                    out_root=out, short=short, renderer=renderer, plan=plan,
                    target_pose=(np.asarray(audit["requested_position"], dtype=np.float64),
                                 np.asarray(audit["requested_quat"], dtype=np.float64)),
                    states=states, actions=actions, suite=suite, task=task,
                    seed=plan_seed, episode_index=episode_index, quality=quality)
            except InvalidPairError as exc:
                retries.append({"demo": demo, "seed": plan_seed, "reason": str(exc)})
                rejected.append({"demo": demo, "reason": str(exc)})
                continue
            record = {
                "suite": suite, "task": task, "instruction": task,
                "episode_index": episode_index, "demo": demo, "demo_id": demo_id,
                "task_index": int(task_index), "seed": plan_seed,
                "hdf5": str(hdf5), "bddl": str(bddl), "file": str(path.relative_to(out)),
                "frames": len(states), "resolution": int(resolution),
                "perturbation": plan,
                "camera_target": {"position": audit["requested_position"], "quat": audit["requested_quat"]},
                "camera_poses": {"clean": clean_pose, "perturbed": audit["measured_pose"]},
                "camera_effect_mae": float(audit["effect_mae"]),
                "target_pixels": {"clean": audit["clean_pixels"], "perturbed": audit["target_pixels"]},
                "fixture_poses": poses, "fixture_restored": restored,
                "plan_attempt": attempt, "proprio_source": "replayed_state",
                "model_xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
                "static_xml_sha256": fingerprint,
            }
            records.append(record)
            files.append(path.name)
            counts[class_name] += 1
            frames += len(states)
            redraw_total += len(redraws)
            if redraws:
                redrawn_demos += 1
    finally:
        env.close()
    return {
        "protocol": PROTOCOL_V3,
        "task": task,
        "suite": suite,
        "hdf5": str(hdf5),
        "bddl": str(bddl),
        "demos": len(demos),
        "paired": len(records),
        "episodes_kept": len(records),
        "train_episodes": len(records),
        "frames": frames,
        "train_files": sorted(files),
        "train_records": records,
        "camera_classes": {name: int(counts[name]) for name in PLUS_CLASSES},
        "redraw_total": int(redraw_total),
        "redrawn_demos": int(redrawn_demos),
        "rejected": rejected,
        "retries": retries,
    }


def _report_complete_v3(out: Path, report: Mapping[str, Any]) -> bool:
    if report.get("protocol") != PROTOCOL_V3:
        return False
    records = report.get("train_records", [])
    if (len(records) != report.get("train_episodes")
            or sorted(Path(row["file"]).name for row in records) != sorted(report.get("train_files", []))):
        return False
    short = short_name(str(report.get("suite", "")))
    return all((Path(out) / "train" / short / name).is_file() for name in report.get("train_files", []))


def _param_coverage(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compact per-class parameter coverage summary for the build report."""
    by_class: dict[str, list[Mapping[str, Any]]] = {name: [] for name in PLUS_CLASSES}
    for row in records:
        camera = row["perturbation"]["camera"]
        by_class[camera["class"]].append(camera["params"])
    coverage: dict[str, Any] = {}
    if by_class["C1"]:
        scales = [int(p["scale"]) for p in by_class["C1"]]
        coverage["C1"] = {"scale_min": min(scales), "scale_max": max(scales),
                          "scale_distinct": len(set(scales))}
    if by_class["C2"]:
        horizons = [int(p["horizon"]) for p in by_class["C2"]]
        verticals = Counter(int(p["vertical"]) for p in by_class["C2"])
        coverage["C2"] = {"horizon_min": min(horizons), "horizon_max": max(horizons),
                          "horizon_distinct": len(set(horizons)),
                          "vertical": {str(key): verticals[key] for key in sorted(verticals)}}
    if by_class["C3"]:
        coverage["C3"] = {
            "end_rot_distinct": len({int(p["end_rot"]) for p in by_class["C3"]}),
            "end_vert_distinct": len({int(p["end_vert"]) for p in by_class["C3"]}),
            "values": sorted({int(p[key]) for p in by_class["C3"] for key in ("end_rot", "end_vert")}),
        }
    return coverage


def summarize_records_v3(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate camera-class counts, redraw rate and coverage by short suite."""
    suites: dict[str, dict[str, Any]] = {}
    for row in records:
        short = short_name(row["suite"])
        entry = suites.setdefault(short, {
            "tasks": set(), "demos": 0, "frames": 0, "camera_classes": Counter(),
            "redraw_total": 0, "redrawn_demos": 0, "rejected": 0,
        })
        entry["tasks"].add(row["task"])
        entry["demos"] += 1
        entry["frames"] += int(row["frames"])
        entry["camera_classes"][row["perturbation"]["camera"]["class"]] += 1
        redraw_count = int(row["perturbation"]["camera"]["redraw_count"])
        entry["redraw_total"] += redraw_count
        if redraw_count:
            entry["redrawn_demos"] += 1
    out: dict[str, Any] = {}
    for short, entry in sorted(suites.items()):
        demos = entry["demos"]
        out[short] = {
            "tasks": len(entry["tasks"]),
            "demos": demos,
            "frames": entry["frames"],
            "images": 2 * entry["frames"],
            "camera_classes": {name: int(entry["camera_classes"][name]) for name in PLUS_CLASSES},
            "redraw_total": int(entry["redraw_total"]),
            "redrawn_demos": int(entry["redrawn_demos"]),
            "redraw_rate": (entry["redraw_total"] / demos) if demos else 0.0,
            "rejected": entry["rejected"],
        }
    return out


def merge_camera_v3(out: Path, *, commit: str = "unknown",
                    data_root: Path | None = None) -> dict[str, Any]:
    """Validate and publish the camera-only v3 training manifest."""
    out = Path(out)
    part_paths = sorted((out / "parts").glob("*.json"))
    if not part_paths:
        raise ValueError("no task reports to merge")
    reports = []
    for path in part_paths:
        report = json.loads(path.read_text())
        protocol = report.get("protocol")
        if protocol != PROTOCOL_V3:
            raise ValueError(
                f"{path}: incompatible paired protocol {protocol!r}; v3 merge needs {PROTOCOL_V3!r}")
        if not _report_complete_v3(out, report):
            raise ValueError("incomplete or older paired cache, use a fresh output directory")
        reports.append(report)
    settings = reports[0].get("settings")
    records: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    classes: Counter[str] = Counter()
    for report in reports:
        if report.get("settings") != settings:
            raise ValueError("cannot merge paired tasks built with different settings")
        for row in report["train_records"]:
            row = dict(row)
            records.append(row)
            classes[row["perturbation"]["camera"]["class"]] += 1
        for item in report.get("rejected", []):
            rejected.append({"task": report["task"], "suite": report["suite"], **item})
    check_splits(records, [], protocol=PROTOCOL_V3, min_target_pixels=(settings or {}).get("min_target_pixels", 1))
    records.sort(key=lambda row: (row["suite"], row["task"], row["episode_index"]))
    write_json_atomic(out / "train.json", {
        "protocol": PROTOCOL_V3, "split": "train", "perturbation": "camera",
        "wrist_mask": True, "settings": settings, "records": records,
    })
    suites = summarize_records_v3(records)
    for short, entry in suites.items():
        entry["rejected"] += sum(1 for item in rejected if short_name(item["suite"]) == short)
    totals = {
        "tasks": len({(row["suite"], row["task"]) for row in records}),
        "demos": len(records),
        "frames": sum(int(row["frames"]) for row in records),
        "images": 2 * sum(int(row["frames"]) for row in records),
        "camera_classes": {name: int(classes[name]) for name in PLUS_CLASSES},
        "redraw_total": sum(entry["redraw_total"] for entry in suites.values()),
        "redrawn_demos": sum(entry["redrawn_demos"] for entry in suites.values()),
        "rejected": len(rejected),
    }
    build: dict[str, Any] = {
        "source": "paired_camera_v3",
        "protocol": PROTOCOL_V3,
        "settings": settings,
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "commit": commit,
        "suites": suites,
        "totals": totals,
        "param_coverage": _param_coverage(records),
        "rejected_records": rejected,
        "train_manifest_sha256": hashlib.sha256((out / "train.json").read_bytes()).hexdigest(),
    }
    write_json_atomic(out / "build.json", build)
    if data_root is not None:
        readback = verify_camera_v3_cache(out, Path(data_root))
        write_json_atomic(out / "readback.json", readback)
        build["readback"] = readback
        write_json_atomic(out / "build.json", build)
    return build


def _verify_source_v3(demo, row: Mapping, proprio: np.ndarray) -> int:
    """Check the recorded scene and time alignment, loading at most one trajectory.

    LIBERO's flattened Panda state starts with time, seven arm positions and
    two fingers. The images use states[t] before actions[t]. The optional
    HDF5 obs arrays were recorded after stepping and therefore match t+1.
    """
    source = f"{demo.file.filename}::{demo.name}"
    if hashlib.sha256(_demo_xml(demo).encode()).hexdigest() != row["model_xml_sha256"]:
        raise ValueError(f"{source}: demonstration XML differs from the manifest")
    info = demo.parent.attrs.get("problem_info")
    if info is not None and json.loads(info)["language_instruction"] != row["task"]:
        raise ValueError(f"{source}: source instruction differs from the manifest")
    if demo["states"].ndim != 2 or demo["states"].shape[1] < 10:
        raise ValueError(f"{source}: missing Panda joint positions")
    positions = demo["states"][:, 1:10]
    if not np.isfinite(positions).all() or not np.isfinite(proprio).all():
        raise ValueError(f"{source}: nonfinite joint or replay state")
    if not np.array_equal(proprio[:, -2:], positions[:, -2:].astype(np.float32)):
        raise ValueError(f"{source}: cached gripper differs from the pre-action state")
    if "obs/joint_states" not in demo or "obs/gripper_states" not in demo:
        return 0
    for name, expected in (("joint_states", positions[:, :7]), ("gripper_states", positions[:, 7:])):
        observed = demo[f"obs/{name}"]
        if observed.shape != expected.shape or not np.array_equal(observed[:-1], expected[1:]):
            raise ValueError(f"{source}: post-action {name} differs from the next recorded state")
    return len(positions) - 1


def verify_camera_v3_cache(out: Path, data_root: Path, *,
                           max_records: int | None = None) -> dict[str, Any]:
    """Stream every v3 episode back: actions, frames, wrist mask, poses, visibility.

    Compare actions and boundary chunks to the source HDF5 demo, decode both
    views of every frame and validate the recorded visibility and pose audits.
    This does not rerun the simulator or compute new segmentation masks.
    """
    import h5py

    from aefd.data.cache import read_episode
    from aefd.data.pairset import action_chunk

    out = Path(out)
    payload, digest = read_manifest(out / "train.json", "train")
    if payload["protocol"] != PROTOCOL_V3 or (out / "dev.json").exists():
        raise ValueError(f"{out}: expected a v3 training manifest without a development split")
    records = payload["records"]
    if not records:
        raise ValueError(f"{out}: empty v3 training manifest")
    if max_records is not None:
        records = records[: int(max_records)]
    elif {path.relative_to(out) for path in (out / "train").rglob("*.npz")} != {
        Path(row["file"]) for row in records
    }:
        raise ValueError(f"{out}: training files do not match the v3 manifest")
    check_splits(records, [], protocol=PROTOCOL_V3,
                 min_target_pixels=payload.get("settings", {}).get("min_target_pixels", 1))
    hdf5_root = Path(data_root) / "hdf5"
    suites: dict[str, dict[str, Any]] = {}
    total_actions = total_poses = total_visibility = total_frames = 0
    open_handles: dict[str, Any] = {}
    checked = 0
    try:
        for row in records:
            short = short_name(row["suite"])
            entry = suites.setdefault(short, {
                "files": 0, "demos": 0, "frames": 0, "images": 0,
                "camera_classes": dict.fromkeys(PLUS_CLASSES, 0),
                "redraw_total": 0, "redrawn_demos": 0,
                "actions_exact": 0, "action_chunks_exact": 0, "camera_poses_verified": 0,
                "xml_verified": 0, "pre_action_grippers_exact": 0, "post_action_transitions_exact": 0,
                "visibility_verified": 0, "wrist_masked": True,
            })
            path = out / row["file"]
            if not path.is_file():
                raise ValueError(f"{path}: missing v3 episode")
            hdf5 = Path(row["hdf5"])
            if not hdf5.is_file():
                hdf5 = v3_suite_directory(hdf5_root, short) / Path(row["hdf5"]).name
            if not hdf5.is_file():
                raise ValueError(f"{row['task']}::{row['demo']}: source HDF5 missing at {row['hdf5']}")
            key = str(hdf5)
            handle = open_handles.get(key)
            if handle is None:
                handle = h5py.File(hdf5, "r")
                open_handles[key] = handle
            demo = handle[f"{HDF5_DEMO_GROUP}/{row['demo']}"]
            expected_actions = np.asarray(demo["actions"][()], dtype=np.float32)
            with np.load(path, allow_pickle=False) as archive:
                names = set(archive.files)
                proprio = archive["proprio"]
                frames = int(row["frames"])
                actions = np.asarray(archive["actions"])
                if (frames < 1 or frames != len(demo["states"]) or actions.shape != (frames, 7)
                        or proprio.shape != (frames, 8)):
                    raise ValueError(f"{path}: frame or array shape disagrees with manifest")
                entry["post_action_transitions_exact"] += _verify_source_v3(demo, row, proprio)
                entry["pre_action_grippers_exact"] += frames
                entry["xml_verified"] += 1
                if int(archive["n_variants"]) != 1 or "states" in names:
                    raise ValueError(f"{path}: v3 episode must hold one training variant and no dev states")
                if str(archive["task"]) != row["task"] or str(archive["suite"]) != row["suite"]:
                    raise ValueError(f"{path}: task or suite differs from manifest")
                if int(archive["seed"]) != int(row["seed"]):
                    raise ValueError(f"{path}: episode seed differs from manifest")
                plan = json.loads(str(archive["var0_params"]))
                check_plan_v3(plan)
                if str(archive["var0_cat"]) != "camera" or plan != row["perturbation"]:
                    raise ValueError(f"{path}: stored camera plan differs from manifest")
                if (actions.dtype != np.float32 or not np.isfinite(actions).all()
                        or not np.array_equal(actions, expected_actions)):
                    raise ValueError(f"{path}: stored actions differ from HDF5 FP32 values")
                total_actions += 1
                entry["actions_exact"] += 1
                for image_key in names:
                    if image_key.startswith(("img_", "var0_img_")):
                        rest = image_key.split("img_", 1)[1]
                        camera = rest.removesuffix("offsets").removesuffix("blob")
                        if camera != "agentview_image":
                            raise ValueError(f"{path}: wrist image stream present: {camera}")
                for prefix in ("img_", "var0_img_"):
                    key_name = prefix + "agentview_image"
                    if key_name in names:
                        if archive[key_name].shape[0] != frames:
                            raise ValueError(f"{path}: {key_name} frame count differs")
                    elif key_name + "offsets" in names:
                        offsets = archive[key_name + "offsets"]
                        if len(offsets) != frames + 1:
                            raise ValueError(f"{path}: {key_name} frame count differs")
                    else:
                        raise ValueError(f"{path}: missing {key_name} frames")
                decoded = read_episode(path, camera_names=("agentview_image",))
                if decoded.length != frames or len(decoded.variants) != 1:
                    raise ValueError(f"{path}: decoded episode shape differs")
                variant_images = decoded.variants[0]["images"]
                if set(decoded.images) != {"agentview_image"} or set(variant_images) != {"agentview_image"}:
                    raise ValueError(f"{path}: expected only the agent-view camera")
                for index in (0, frames - 1):
                    indices = np.minimum(index + np.arange(10), frames - 1)
                    if not np.array_equal(action_chunk(decoded.actions, index, 10), expected_actions[indices, :7]):
                        raise ValueError(f"{path}: incorrect action chunk at frame {index}")
                    entry["action_chunks_exact"] += 1
                side = int(row["resolution"])
                for index in range(frames):
                    clean = np.asarray(decoded.images["agentview_image"].frame(index))
                    perturbed = np.asarray(variant_images["agentview_image"].frame(index))
                    if clean.shape != (side, side, 3) or perturbed.shape != clean.shape:
                        raise ValueError(f"{path}: invalid decoded frame shape at index {index}")
                    if np.array_equal(clean, perturbed):
                        raise ValueError(f"{path}: identical views at frame {index}")
                # check_splits above verifies measured poses and target pixels for every record.
                total_poses += 1
                entry["camera_poses_verified"] += 1
                total_visibility += 1
                entry["visibility_verified"] += 1
            entry["files"] += 1
            entry["demos"] += 1
            entry["frames"] += frames
            entry["images"] += 2 * frames
            entry["camera_classes"][plan["camera"]["class"]] += 1
            redraws = int(plan["camera"]["redraw_count"])
            entry["redraw_total"] += redraws
            if redraws:
                entry["redrawn_demos"] += 1
            total_frames += frames
            checked += 1
            if max_records is not None and checked >= max_records:
                break
    finally:
        for handle in open_handles.values():
            handle.close()
    return {
        "protocol": PROTOCOL_V3,
        "train_manifest_sha256": digest,
        "records": checked,
        "suites": suites,
        "totals": {
            "files": sum(entry["files"] for entry in suites.values()),
            "demos": sum(entry["demos"] for entry in suites.values()),
            "frames": total_frames,
            "images": 2 * total_frames,
            "actions_exact": total_actions,
            "xml_verified": sum(entry["xml_verified"] for entry in suites.values()),
            "pre_action_grippers_exact": sum(entry["pre_action_grippers_exact"] for entry in suites.values()),
            "post_action_transitions_exact": sum(entry["post_action_transitions_exact"] for entry in suites.values()),
            "action_chunks_exact": sum(entry["action_chunks_exact"] for entry in suites.values()),
            "decoded_images": 2 * total_frames,
            "camera_poses_verified": total_poses,
            "visibility_verified": total_visibility,
        },
    }


def _main_camera_v3(args) -> int:
    out = Path(args.out)
    if args.verify:
        report = verify_camera_v3_cache(out, args.data_root)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.merge:
        build = merge_camera_v3(out, commit=args.commit,
                                data_root=Path(args.data_root) if args.data_root else None)
        LOG.info("merged %d camera-v3 episode(s) over %d task(s) into %s",
                 build["totals"]["demos"], build["totals"]["tasks"], out)
        return 0
    if args.seed != CAMERA_V3_SEED:
        raise ValueError(f"v3 camera sampling is pinned to seed {CAMERA_V3_SEED}, got --seed {args.seed}")
    data_root = Path(args.data_root)
    hdf5_root = data_root / "hdf5"
    entries = v3_task_entries(hdf5_root, args.suites)
    if not entries:
        raise ValueError(f"no LIBERO task HDF5 files found under {hdf5_root} for suites {args.suites}")
    demo_indices: dict[str, dict[tuple[str, str], int]] = {}
    weights: dict[str, dict[str, int]] = {}
    for entry in entries:
        short = entry["short"]
        if short not in demo_indices:
            demo_indices[short] = v3_suite_demo_indices(hdf5_root, short)
        lengths = v3_demo_lengths(entry["hdf5"])
        values = sorted(lengths.values())
        frames = sum(values[: int(args.limit_demos)]) if args.limit_demos else sum(values)
        entry["frames"] = frames
        weights.setdefault(short, {})[entry["task"]] = int(frames)
    mine = plan_jobs(weights, args.world)[args.rank]
    if args.limit_tasks:
        mine = mine[: args.limit_tasks]
    settings = {
        "seed": CAMERA_V3_SEED,
        "resolution": int(args.resolution),
        "quality": int(args.quality),
        "limit_demos": int(args.limit_demos),
    }
    if args.min_target_pixels != 1:
        settings["min_target_pixels"] = args.min_target_pixels
    lookup = {(entry["short"], entry["task"]): entry for entry in entries}
    LOG.info("rank %d/%d: %d task(s)", args.rank, args.world, len(mine))
    started = time.perf_counter()
    for short, task, _frames in mine:
        entry = lookup[(short, task)]
        suite = entry["suite"]
        report_path = _report_path(out, suite, task)
        if report_path.is_file():
            recorded = json.loads(report_path.read_text())
            if recorded.get("protocol") != PROTOCOL_V3:
                raise ValueError(
                    f"{out}: incompatible protocol {recorded.get('protocol')!r} at {report_path}; "
                    f"choose a fresh --out for {PROTOCOL_V3}")
            if recorded.get("settings", settings) != settings:
                raise ValueError(f"{out}: paired cache settings changed, choose a fresh --out")
            if _report_complete_v3(out, recorded):
                LOG.info("[%s/%s] already built, skipping", short, task)
                continue
        began = time.perf_counter()
        report = build_task_camera_v3(
            out=out, hdf5_root=hdf5_root, short=short, suite=suite, task=task,
            hdf5=entry["hdf5"], task_index=entry["task_index"],
            demo_indices=demo_indices[short], limit_demos=args.limit_demos,
            min_target_pixels=args.min_target_pixels,
            resolution=args.resolution, seed=CAMERA_V3_SEED, quality=args.quality)
        report |= {"suite": suite, "rank": args.rank, "settings": settings,
                   "seconds": round(time.perf_counter() - began, 1)}
        write_json_atomic(report_path, report)
        LOG.info("[%s/%s] %d episode(s), %d frame(s), %d rejected, %.1fs",
                 short, task, report["episodes_kept"], report["frames"],
                 len(report["rejected"]), time.perf_counter() - began)
    LOG.info("rank %d/%d done in %.1f min", args.rank, args.world, (time.perf_counter() - started) / 60)
    return 0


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
        if report.get("protocol") == PROTOCOL_V3:
            raise ValueError(
                f"incompatible paired protocol {PROTOCOL_V3!r} in a {PROTOCOL!r} merge; pass --version v3")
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
    parser.add_argument("--version", choices=("v2", "v3"), default="v2",
                        help="paired cache protocol: v2 fixed joint or v3 camera-only")
    parser.add_argument("--suites", nargs="+", default=list(SUITES))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--limit-tasks", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--merge", action="store_true", help="only fold reports into manifests")
    mode.add_argument("--verify", action="store_true",
                      help="read back an existing v3 cache, print JSON and leave all cache files untouched")
    parser.add_argument("--paraphrase-file", type=Path,
                        default=Path(__file__).resolve().parents[2] / "data/paraphrases_libero_v1.json")
    parser.add_argument("--seed", type=int, default=None,
                        help="perturbation seed (v2 default 0, v3 pinned to 42)")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--dev-fraction", type=float, default=0.1)
    parser.add_argument("--limit-demos", type=int, default=0,
                        help="v3 only: first N demos per task (for a separate small sample)")
    parser.add_argument("--min-target-pixels", type=int, default=V3_MIN_TARGET_PIXELS,
                        help="v3 build: minimum first-frame area per target, capped by its clean area")
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--commit", default="unknown")
    args = parser.parse_args(argv)
    if args.verify and args.version != "v3":
        parser.error("--verify requires --version v3")
    if args.world < 1 or not 0 <= args.rank < args.world or args.limit_tasks < 0 or args.limit_demos < 0:
        parser.error("invalid --rank, --world, --limit-tasks or --limit-demos")
    if not 0 <= args.dev_fraction < 1:
        parser.error("--dev-fraction must be in [0, 1)")
    if args.resolution < 1 or not 0 <= args.quality <= 100:
        parser.error("--resolution must be positive and --quality in [0, 100]")
    if args.version == "v3":
        if args.min_target_pixels < 1:
            parser.error("--min-target-pixels must be positive")
        if args.seed is None:
            args.seed = CAMERA_V3_SEED
        if args.seed != CAMERA_V3_SEED:
            parser.error(f"v3 camera sampling is pinned to --seed {CAMERA_V3_SEED}")
    elif args.seed is None:
        args.seed = 0
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.version == "v3":
        return _main_camera_v3(args)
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
