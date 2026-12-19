"""Build the offline cache of same-state re-render pairs (docs/AEFD.md §2, §6).

One stored episode is a whole demonstration re-imaged from its own recorded MuJoCo states: a
*clean* branch (the renderer with nothing applied) and ``K`` *perturbed* branches (camera,
lighting or background), always through the same `~aefd.data.render.LiberoSceneRenderer` at the
same state. That is what makes a pair share one physical state and one action chunk: the two
observations are two *renderings* of one simulator state, not two frames of a video.

Why the clean branch is a render and not the recorded LeRobot frame: a re-render at the
*original* camera pose differs from the recorded frame by MAE 3.34-4.22, which is 30-50% of a
mild camera perturbation (docs/AEFD.md §2). Mixing a recorded clean branch with a rendered perturbed one
puts that gap inside the pair, so both branches come from the same renderer.

Per task, the inputs are:

* LeRobot episodes and HDF5 demos paired by frame count
  (:func:`aefd.data.index.pair_demos_with_episodes`) -- the HDF5 copy and the copy the videos
  were rendered from disagree on a handful of episode lengths, and pairing by index would be
  right for most episodes and silently wrong for the rest;
* ``states[t]``, the flattened MuJoCo state of frame ``t`` (:func:`aefd.data.index.read_states`,
  :func:`aefd.data.index.resolve_state_window`);
* the demo's recorded ``obs/ee_states`` + ``obs/gripper_states`` and ``actions``, which are the
  raw simulator-space arrays the policy's state vector and action labels are built from
  (``aefd.data.space`` converts them to the dataset space at read time, not here).

One variant is one perturbation applied to every frame of the episode, because the stored
layout carries one category per variant (``var<k>_cat``): ``var<k>_img_<camera>`` is
``(T, H, W, 3)``. The perturbation for a sample is chosen per access by
`aefd.data.pairset.PairedDataset`, not here.

What is written is exactly what `aefd.data.cache.write_episode` writes and
`~aefd.data.cache.read_episode` reads, so the training process needs numpy and PIL only: no
simulator, no EGL, no torch.

Runs where LIBERO and EGL are installed::

    MUJOCO_GL=egl python render_cache.py \\
        --lerobot-root "$DATA_ROOT/libero_goal_no_noops_1.0.0_lerobot" \\
        --hdf5-root    "$LIBERO_HOME/libero/libero/datasets" \\
        --suite        libero_goal_no_noops_1.0.0_lerobot \\
        --out          "$CACHE/libero_goal_pairs_v2" --variants 4 --seed 0

``--suite`` is the LeRobot dataset directory name, because that is what
:mod:`aefd.data.index` derives the HDF5 file, the per-task demo directory and the bddl suite
name from.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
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
    read_env_args,
    read_lerobot_episode_arrays,
    read_lerobot_episodes,
    read_states,
    resolve_hdf5_path,
    resolve_state_window,
    task_from_hdf5_path,
)
from aefd.data.pairs import DEFAULT_CONFIG as PAIR_DEFAULT_CONFIG
from aefd.data.pairs import PairedExample, PairedPerturbationSampler
from aefd.data.render import LiberoSceneRenderer
from aefd.data.space import ACTION_LAYOUT, STATE_LAYOUT

LOG = logging.getLogger(__name__)

#: ``source`` field of every stored episode: how the frames were produced.
SOURCE = "same_state_render"

#: Name of the yield report written next to the episodes.
MANIFEST = "manifest.json"

#: Full offline taxonomy (docs/AEFD.md §2): render categories (camera, lighting, background),
#: image-domain categories (sensor, appearance), and combined (render + image-domain).
ALL_SHARES = dict(PAIR_DEFAULT_CONFIG["category_probs"])

#: HDF5 observation arrays the recorded 8-wide proprioception is made of: end-effector pose and
#: the two finger positions (``aefd.data.space.STATE_LAYOUT``).
PROPRIO_OBS = ("ee_states", "gripper_states")


@dataclass
class SameStateEpisode:
    """One episode as `aefd.data.cache.write_episode` expects it.

    The attribute names are the ones ``write_episode`` reads, so the fields double as the
    record of what a stored episode is.
    """

    suite: str
    task: str
    source: str
    seed: int
    proprio: np.ndarray
    actions: np.ndarray
    images: dict[str, np.ndarray] = field(default_factory=dict)
    perturbed_variants: list[dict] = field(default_factory=list)
    #: flattened MuJoCo states, stored only when the consumer needs init states (dev pairs)
    states: np.ndarray | None = None


# ---------------------------------------------------------------- HDF5 arrays
def read_demo_proprio(hdf5: Path, demo: str) -> np.ndarray:
    """``(T, 8)`` simulator-space proprioception: end-effector pose + two finger positions."""
    import h5py

    arrays = []
    with h5py.File(hdf5, "r") as handle:
        for key in PROPRIO_OBS:
            path = f"{HDF5_DEMO_GROUP}/{demo}/obs/{key}"
            if path not in handle:
                raise ValueError(f"{hdf5}::{path} missing; cannot build the state vector")
            arrays.append(np.asarray(handle[path][()], dtype=np.float64))
    proprio = np.concatenate(arrays, axis=1)
    if proprio.shape[1] != len(STATE_LAYOUT):
        raise ValueError(
            f"{hdf5}::{demo}: {'+'.join(PROPRIO_OBS)} is {proprio.shape[1]}-wide, "
            f"expected {len(STATE_LAYOUT)} ({STATE_LAYOUT})"
        )
    return proprio


def read_demo_actions(hdf5: Path, demo: str) -> np.ndarray:
    """``(T, 7)`` OSC command the demonstration sent, in simulator space."""
    import h5py

    with h5py.File(hdf5, "r") as handle:
        path = f"{HDF5_DEMO_GROUP}/{demo}/actions"
        if path not in handle:
            raise ValueError(f"{hdf5}::{path} missing; a pair needs an action chunk")
        actions = np.asarray(handle[path][()], dtype=np.float64)
    if actions.shape[1] != len(ACTION_LAYOUT):
        raise ValueError(
            f"{hdf5}::{demo}/actions is {actions.shape[1]}-wide, expected {len(ACTION_LAYOUT)}"
        )
    return actions


# ------------------------------------------------------------------- the env
def resolve_bddl_file(hdf5: Path) -> Path:
    """The bddl task file this demo was recorded from, as recorded in the file itself.

    Two spellings exist and both are the same path relative to LIBERO's package root:
    ``model_file`` (LIBERO's ``create_dataset.py``) and ``bddl_file`` (the regenerated no-noops
    files, which prefix it with the internal ``chiliocosm/`` submodule name instead).
    """
    env = read_env_args(hdf5)
    recorded = env.get("model_file") or env.get("bddl_file")
    if not recorded:
        raise ValueError(f"{hdf5} records neither model_file nor bddl_file in env_args: cannot open its scene")
    path = Path(recorded)
    if path.is_absolute():
        candidates = [path]
    else:
        libero_home = os.environ.get("LIBERO_HOME")
        if libero_home is None:
            raise ValueError(
                f"{hdf5} records a relative scene {recorded!r}; set LIBERO_HOME to resolve it")
        root = Path(libero_home) / "libero" / "libero"
        candidates = [root / path, root / Path(*path.parts[1:])]
        # The recorded name comes from the LIBERO version the demos were generated with; the local
        # install may spell the same task differently (`open the middle layer of the drawer` vs
        # `open the middle drawer of the cabinet`). The file's own name is the task, and the suite
        # is its directory, so the local install can serve the same task under its own spelling.
        # The file's own name is the task and its directory is the suite, so the local install can
        # serve the same task under its own spelling -- with or without a scene prefix
        # (`LIVING_ROOM_SCENE5_...`), and possibly under a different suite name (`libero_100` there,
        # `libero_10` here).
        suite = hdf5.parent.name.removesuffix("_no_noops")
        stem = task_from_hdf5_path(hdf5).replace(" ", "_")
        candidates.append(root / "bddl_files" / suite / f"{stem}.bddl")
        candidates.extend(sorted((root / "bddl_files" / suite).glob(f"*_{stem}.bddl")))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"{hdf5} records {recorded!r}, but {', '.join(str(candidate) for candidate in candidates)} missing")


def build_env(bddl_file: Path, resolution: int, *, wrist_mask: bool = False, reset: bool = True):
    """One offline-render LIBERO env, sized to the training resolution."""
    from libero.libero.envs import OffScreenRenderEnv

    cameras = {"camera_names": ["agentview"]} if wrist_mask else {}
    env = OffScreenRenderEnv(bddl_file_name=str(bddl_file), **cameras,
                             camera_heights=int(resolution),
                             camera_widths=int(resolution))
    if reset:
        env.reset()
    return env


def build_renderer(env) -> LiberoSceneRenderer:
    """The renderer for one task's scene, with the task's own objects protected."""
    objects = [obj.name for obj in env.env.objects]
    return LiberoSceneRenderer(env, protected_objects=objects)


# --------------------------------------------------------------- the episode
def _workspace_z(renderer: LiberoSceneRenderer) -> float:
    """Height of the scene's workspace surface (floor, coffee table, desk or tabletop)."""
    env = getattr(getattr(renderer, "env", None), "env", None)
    for attr in ("workspace_offset", "table_offset"):
        offset = getattr(env, attr, None)
        if offset is not None and len(offset) >= 3:
            return float(offset[2])
    raise ValueError(
        "cannot determine workspace surface height from renderer.env.env "
        "(expected workspace_offset or table_offset)"
    )


def refine_camera_perturbation(
    example: PairedExample,
    renderer: LiberoSceneRenderer | None,
    rng: np.random.Generator,
) -> PairedExample:
    """Upgrade a camera draw to a LIBERO-plus-aligned orbit/distance/rotation when camera pose is available."""
    if renderer is None:
        return example
    if example.render is None or example.render.category != "camera":
        return example
    cam_id = getattr(renderer, "camera_ids", {}).get("agentview")
    model = getattr(renderer, "model", None)
    if cam_id is None or model is None or not hasattr(model, "cam_pos") or not hasattr(model, "cam_quat"):
        return example
    cam_pert = sample_camera_perturbation(
        rng,
        model.cam_pos[cam_id],
        model.cam_quat[cam_id],
        _workspace_z(renderer),
    )
    severity = cam_pert.severity if example.category == "camera" else example.severity
    return PairedExample(
        category=example.category,
        severity=severity,
        applied=example.applied,
        render=cam_pert,
        images=example.images,
        detail=example.detail,
    )


def draw_perturbations(
    sampler: PairedPerturbationSampler,
    count: int,
    task: str,
    *,
    renderer: LiberoSceneRenderer | None = None,
) -> list[PairedExample]:
    """``count`` offline variant plans across render, image-domain and combined categories."""
    requests = []
    for _ in range(count):
        example = sampler.sample([], task, renderer=True)
        example = refine_camera_perturbation(example, renderer, sampler.rng)
        requests.append(example)
    return requests


def _apply_variant_image_ops(
    frame_dict: dict[str, np.ndarray],
    cameras: Sequence[str],
    example: PairedExample,
    sampler: PairedPerturbationSampler,
) -> dict[str, np.ndarray]:
    """Apply sensor (agentview only, matching LIBERO-plus) or appearance (all cameras) ops."""
    has_sensor = "sensor" in example.applied
    has_appearance = "appearance" in example.applied
    if not has_sensor and not has_appearance:
        return frame_dict
    out = dict(frame_dict)
    targets = ["agentview_image"] if (has_sensor and "agentview_image" in out) else list(cameras)
    pil_in = [Image.fromarray(np.asarray(out[cam], dtype=np.uint8), "RGB") for cam in targets]
    pil_out = sampler.apply_image_ops(pil_in, example)
    for cam, img in zip(targets, pil_out, strict=True):
        out[cam] = np.asarray(img, dtype=np.uint8)
    return out


def render_episode(
    *,
    renderer: LiberoSceneRenderer,
    sampler: PairedPerturbationSampler,
    suite: str,
    task: str,
    seed: int,
    states: np.ndarray,
    proprio: np.ndarray,
    actions: np.ndarray,
    variants: int,
) -> SameStateEpisode:
    """Render the clean branch and ``variants`` perturbed branches of every frame of one demo.

    Every frame is rendered, so the stored episode is the whole demonstration. Pure render
    variants re-render the simulator state; pure image-domain variants (``sensor``, ``appearance``)
    transform the already-rendered clean frames with zero extra MuJoCo renders; ``combined``
    variants re-render first and then apply the image-domain transform on top.
    """
    if len(proprio) != len(states) or len(actions) != len(states):
        raise ValueError(
            f"{task}: {len(states)} states, {len(proprio)} proprio rows, {len(actions)} actions; "
            "the frame <-> state mapping does not hold for this demo"
        )
    window = resolve_state_window(states, range(len(states)), 0)
    if window is None:
        raise ValueError(f"{task}: states do not cover frames 0..{len(states) - 1}")
    examples = draw_perturbations(sampler, variants, task, renderer=renderer)
    cameras = [f"{name}_image" for name in renderer.camera_keys]

    clean: dict[str, list[np.ndarray]] = {camera: [] for camera in cameras}
    perturbed: list[dict[str, list[np.ndarray]]] = [
        {camera: [] for camera in cameras} for _ in examples
    ]
    changed_any = [False] * len(examples)
    for state in window:
        rendered = renderer.render(state)
        missing = [camera for camera in cameras if camera not in rendered]
        if missing:
            raise KeyError(f"{task}: the scene rendered no {missing}; got {sorted(rendered)}")
        for camera in cameras:
            clean[camera].append(rendered[camera])
        for position, example in enumerate(examples):
            if example.needs_render:
                renderer.apply(example.render)
                try:
                    changed = renderer.render(state)
                finally:
                    renderer.restore()
            else:
                changed = rendered
            changed = _apply_variant_image_ops(changed, cameras, example, sampler)
            for camera in cameras:
                if not changed_any[position] and not np.array_equal(changed[camera], rendered[camera]):
                    changed_any[position] = True
                perturbed[position][camera].append(changed[camera])
    for did_change in changed_any:
        if did_change:
            sampler.effective += 1
        else:
            sampler.fallbacks["identity"] += 1
    return SameStateEpisode(
        suite=suite,
        task=task,
        source=SOURCE,
        seed=seed,
        proprio=np.asarray(proprio, dtype=np.float64),
        actions=np.asarray(actions, dtype=np.float64),
        images={camera: np.stack(clean[camera]) for camera in cameras},
        perturbed_variants=[
            {
                "images": {camera: np.stack(perturbed[position][camera]) for camera in cameras},
                "perturbation": {
                    "category": example.category,
                    "severity": example.severity,
                    "parameters": (
                        example.render.parameters
                        if example.render is not None
                        else dict(example.detail)
                    ),
                    "applied": list(example.applied),
                    **({"detail": dict(example.detail)} if example.detail else {}),
                },
            }
            for position, example in enumerate(examples)
        ],
    )


# --------------------------------------------------------------- the builder
def category_counts(episode: SameStateEpisode) -> Counter[str]:
    return Counter(variant["perturbation"]["category"] for variant in episode.perturbed_variants)


def build_task(
    *,
    out: Path,
    hdf5_root: Path,
    suite: str,
    task: str,
    episodes: Sequence[LeRobotEpisode],
    episode_states: Mapping[int, np.ndarray] | None,
    episode_actions: Mapping[int, np.ndarray] | None,
    variants: int,
    resolution: int,
    seed: int,
    sampler: PairedPerturbationSampler,
    action_tolerance: float | None = 0.05,
) -> dict[str, Any]:
    """Render every paired episode of one task and return its yield report."""
    hdf5 = resolve_hdf5_path(hdf5_root, suite, task)
    demos = list_demos(hdf5)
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
        action_tolerance=action_tolerance,
    )
    LOG.info("[%s] %d demo(s), %d episode(s), %d paired", task, len(demos), len(task_episodes), len(pairs))

    kept: list[str] = []
    frames = 0
    counts: Counter[str] = Counter()
    env = build_env(resolve_bddl_file(hdf5), resolution)
    try:
        renderer = build_renderer(env)
        LOG.info("[%s] renderer %s", task, renderer.describe())
        for demo, lerobot_episode in pairs:
            states = demo_states[demo]
            if len(states) < 1:
                raise ValueError(f"{task}: demo {demo} has no frames")
            # The stored proprio is the state the *training* stream will feed the policy, which is
            # the LeRobot episode's own `observation.state`, not the HDF5 copy's: the two files were
            # produced by different runs, so their orientations differ by up to 0.47 while the
            # actions agree to 1e-8. The HDF5 `states` still drive the simulation below, because
            # those are the states the recorded frames were rendered from.
            stored_proprio = (episode_states[lerobot_episode.episode_index]
                              if episode_states is not None
                              and lerobot_episode.episode_index in episode_states
                              else demo_proprio[demo])
            episode = render_episode(
                renderer=renderer,
                sampler=sampler,
                suite=suite,
                task=task,
                seed=seed,
                states=states,
                proprio=stored_proprio,
                actions=demo_actions[demo],
                variants=variants,
            )
            path = write_episode(out, episode, lerobot_episode.episode_index)
            kept.append(path.name)
            frames += len(episode.proprio)
            counts.update(category_counts(episode))
            LOG.info(
                "[%s] episode %d (%s): %d frames x %d variant(s) -> %s",
                task, lerobot_episode.episode_index, demo, len(episode.proprio), variants, path.name,
            )
    finally:
        env.close()

    return {
        "task": task,
        "hdf5": str(hdf5),
        "demos": len(demos),
        "episodes": len(task_episodes),
        "paired": len(pairs),
        "episodes_kept": len(kept),
        "frames": frames,
        "variants": variants,
        "by_category": dict(sorted(counts.items())),
        "files": kept,
        "unmatched_demos": unmatched_demos,
        "unmatched_episodes": unmatched_episodes,
    }


def prepare_out(out: Path, overwrite: bool) -> None:
    """Clear a previous build, or refuse to mix two of them."""
    out = Path(out)
    existing = sorted(out.glob("*.npz")) if out.is_dir() else []
    if existing and not overwrite:
        raise FileExistsError(f"{out} already holds {len(existing)} episode(s); pass --overwrite to rebuild")
    for path in existing:
        path.unlink()
    manifest = out / MANIFEST
    if manifest.is_file():
        manifest.unlink()
    out.mkdir(parents=True, exist_ok=True)


def write_manifest(out: Path, manifest: dict[str, Any]) -> Path:
    path = Path(out) / MANIFEST
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--lerobot-root", type=Path, required=True,
                        help="the suite's LeRobot dataset directory (videos + meta/episodes.jsonl)")
    parser.add_argument("--hdf5-root", type=Path, required=True,
                        help="dir with <suite>.hdf5 or <suite>/<task>_demo.hdf5")
    parser.add_argument("--suite", required=True,
                        help="LeRobot dataset directory name, e.g. libero_goal_no_noops_1.0.0_lerobot")
    parser.add_argument("--out", type=Path, required=True, help="directory for the .npz episodes")
    parser.add_argument("--variants", type=int, default=4, help="perturbed branches per frame (K)")
    parser.add_argument("--resolution", type=int, default=224, help="render resolution, square")
    parser.add_argument("--seed", type=int, default=0, help="perturbation seed")
    parser.add_argument("--tasks", default=None,
                        help="comma-separated task strings to build; default: every task in the suite")
    parser.add_argument("--overwrite", action="store_true", help="rebuild over an existing --out")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.variants < 1:
        raise ValueError(f"--variants must be >= 1, got {args.variants}: a cache with no perturbed branch is no pair")
    prepare_out(args.out, args.overwrite)

    sampler = PairedPerturbationSampler({"category_probs": ALL_SHARES}, seed=args.seed)
    manifest: dict[str, Any] = {
        "suite": args.suite,
        "lerobot_root": str(args.lerobot_root),
        "hdf5_root": str(args.hdf5_root),
        "out": str(args.out),
        "source": SOURCE,
        "resolution": args.resolution,
        "variants": args.variants,
        "seed": args.seed,
        "perturbation_seed": sampler.seed,
        "category_shares": dict(sampler.category_probs),
        "tasks": {},
        "totals": {"episodes_kept": 0, "frames": 0, "by_category": {}},
    }
    lerobot_episodes = read_lerobot_episodes(args.lerobot_root)
    lerobot_states, lerobot_actions = read_lerobot_episode_arrays(args.lerobot_root, lerobot_episodes)
    tasks = sorted({task for episode in lerobot_episodes for task in episode.tasks})
    if args.tasks:
        wanted = [name.strip() for name in args.tasks.split(",") if name.strip()]
        unknown = [name for name in wanted if name not in tasks]
        if unknown:
            raise ValueError(f"--tasks names not in {args.suite}: {unknown}; it holds {tasks[:4]}...")
        tasks = wanted
    for task in tasks:
        report = build_task(
            out=args.out,
            hdf5_root=args.hdf5_root,
            suite=args.suite,
            task=task,
            episodes=lerobot_episodes,
            episode_states=lerobot_states,
            episode_actions=lerobot_actions,
            variants=args.variants,
            resolution=args.resolution,
            seed=args.seed,
            sampler=sampler,
        )
        manifest["tasks"][task] = report
        totals = manifest["totals"]
        totals["episodes_kept"] += report["episodes_kept"]
        totals["frames"] += report["frames"]
        for category, count in report["by_category"].items():
            totals["by_category"][category] = totals["by_category"].get(category, 0) + count
        write_manifest(args.out, manifest)

    manifest["perturbation_stats"] = sampler.stats(renderer=True)
    path = write_manifest(args.out, manifest)
    LOG.info("wrote %d episode(s) over %d task(s) to %s (%s)",
             manifest["totals"]["episodes_kept"], len(tasks), args.out, path.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
