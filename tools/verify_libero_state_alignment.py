#!/usr/bin/env python3
"""Prove (or disprove) that LeRobot LIBERO frame t corresponds to HDF5 ``states[t]``.

Every Level-1/Level-2 data path in docs/PAIRED_FLOW_SD.md starts from a restored MuJoCo
state: camera/lighting/background re-rendering, robot-init retargeting, object-layout
retargeting. If the frame -> state mapping is off by one, an "observation-only" change
silently carries one step of robot motion and every downstream sample is wrong in a way
no loss curve shows.

Three gates, each answering a different question, cheapest first.

**Gate 1 - demo <-> episode (no MuJoCo).** The local data descends from OpenVLA's
``regenerate_libero_dataset.py``. That regeneration was replayed, so a few episodes are a
frame or two longer or shorter than in the copy that produced the LeRobot dataset.
Pairing by *frame count* (not by index) keeps the ones that agree and hands back the rest.

**Gate 2 - frame <-> state (no MuJoCo, decisive).** The HDF5 stores the frames next to the
states, so the question "is LeRobot frame t the same moment as states[t]" can be answered
with no renderer at all: compare ``obs/agentview_rgb[t + offset]`` against LeRobot frame
``t``. Residual error is only the video re-encode (~2.5/255 measured), so a wrong episode
stands out by a factor of four rather than by noise. Offsets and the 180-degree rotation
are both scanned -- LIBERO's eval rotates the render "to match train preprocessing", and a
check that forgets it reports a correct mapping as misaligned.

**Gate 3 - renderer (needs MuJoCo/EGL).** Re-render ``states[t]`` and compare against the
HDF5's *own* frame for the same t. This is the only gate that needs a simulator, and it
validates the thing the camera/lighting work actually depends on: that this MuJoCo build
reproduces the recorded view from the recorded state.

Frames are chosen from the highest-motion part of the episode, because on a near-static
opening frame an off-by-one passes any threshold.

Verdicts: ``aligned``, ``contradictory`` (wrong mapping, or the offset lies outside the
scanned window), ``ambiguous`` (no discriminating power). Ambiguous is a third state on
purpose and exits 2: a check that could not fail is not a check that passed.

Exit codes: 0 aligned, 1 contradictory, 2 inconclusive, 3 missing input.

Usage:
    export LIBERO_HOME=... MUJOCO_GL=egl
    python tools/verify_libero_state_alignment.py \
        --hdf5-root    "$LIBERO_HOME/libero/libero/datasets" \
        --lerobot-root "$DATA_ROOT/libero_goal_no_noops_1.0.0_lerobot" \
        --task "put the cream cheese in the bowl" --episodes 4 --frames 12

    # gates 1-2 only (no simulator):
    ... --skip-render
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ride_vla.data.libero_state_index import (  # noqa: E402
    VERDICT_ALIGNED,
    VERDICT_AMBIGUOUS,
    VERDICT_CONTRADICTORY,
    bddl_suite_name,
    decide_alignment,
    episodes_for_task,
    expected_hdf5_name,
    frame_store_frames,
    hdf5_frames,
    lerobot_episode_frames,
    list_demos,
    pair_demos_with_episodes,
    read_env_args,
    read_lerobot_episodes,
    read_states,
    resolve_hdf5_path,
    resolve_state_window,
    score_offsets,
    select_motion_frames,
    task_from_hdf5_path,
)

#: LeRobot camera column -> MuJoCo observation key returned by ``_get_observations``.
CAMERAS = {
    "observation.images.image": "agentview_image",
    "observation.images.wrist_image": "robot0_eye_in_hand_image",
}

EXIT_ALIGNED, EXIT_CONTRADICTORY, EXIT_AMBIGUOUS, EXIT_MISSING = 0, 1, 2, 3


def parse_offsets(spec: str) -> list[int]:
    """``-2..2`` or ``-1,0,1``."""
    if ".." in spec:
        low, high = spec.split("..")
        return list(range(int(low), int(high) + 1))
    return [int(part) for part in spec.split(",") if part.strip()]


def scan(frames, source_frames, indices, offsets, *, min_contrast):
    """Offset scan of ``source_frames[t + offset]`` against ``frames[t]`` for each index."""
    rendered = {}
    for offset in offsets:
        window = resolve_state_window(source_frames, indices, offset)
        if window is not None:
            rendered[offset] = [window[i] for i in range(len(indices))]
    scores, orientation = score_offsets(frames, rendered)
    return decide_alignment(
        scores, orientation=orientation, min_contrast=min_contrast,
        window=(min(offsets), max(offsets)),
    )


def assign_pairs_by_pixels(
    demo_lengths, episodes, *, hdf5, load_episode_frames, camera, frames, offsets,
):
    """Choose demo<->episode assignments using pixels, with frame count as a cheap filter.

    Length alone is not enough and the failure is silent: on
    ``libero_goal/put_the_cream_cheese_in_the_bowl`` three demos have a length shared by
    two or three episodes, so a greedy length match picks an arbitrary one. Measured, the
    wrong picks score MAE ~11 against the HDF5's own frames while the right one scores
    ~2.6 -- a factor of four, i.e. decisive, but only if someone looks.

    Returns ``(pairs, unmatched_demos, unmatched_episodes, notes)``.
    """
    by_length_demo: dict[int, list[str]] = {}
    for demo in sorted(demo_lengths, key=lambda name: int(name.split("_")[-1])):
        by_length_demo.setdefault(demo_lengths[demo], []).append(demo)
    by_length_episode: dict[int, list] = {}
    for episode in episodes:
        by_length_episode.setdefault(episode.length, []).append(episode)

    pairs, unmatched_demos, notes = [], [], []
    for length, demos in by_length_demo.items():
        candidates = list(by_length_episode.get(length, []))
        if not candidates:
            unmatched_demos.extend(f"{demo}: {length} states, no episode of that length" for demo in demos)
            continue
        if len(demos) == 1 and len(candidates) == 1:
            pairs.append((demos[0], candidates[0]))
            continue
        # Ambiguous group: score every (demo, candidate) pair on a few high-motion frames.
        scored = []
        for demo in demos:
            recorded = hdf5_frames(hdf5, demo, camera)
            indices, _ = select_motion_frames(recorded, frames, (min(offsets), max(offsets)))
            reference = recorded[indices]
            for episode in candidates:
                frames_all = load_episode_frames(episode.episode_index)
                if len(frames_all) != length:
                    continue
                score = float(np.abs(
                    reference.astype(np.float32)
                    - np.flip(frames_all[indices], axis=(-3, -2)).astype(np.float32)
                ).mean())
                scored.append((score, demo, episode))
        scored.sort(key=lambda item: item[0])
        taken_demos, taken_episodes = set(), set()
        for score, demo, episode in scored:
            if demo in taken_demos or episode.episode_index in taken_episodes:
                continue
            taken_demos.add(demo)
            taken_episodes.add(episode.episode_index)
            pairs.append((demo, episode))
            notes.append(f"{demo} <-> episode {episode.episode_index} (MAE {score:.2f}, chosen among "
                         f"{len(candidates)} episodes of {length} frames)")
        unmatched_demos.extend(f"{demo}: {length} states, lost the pixel comparison" for demo in demos if demo not in taken_demos)
    matched = {episode.episode_index for _, episode in pairs}
    unmatched_episodes = [
        f"episode {episode.episode_index}: {episode.length} frames, not chosen"
        for episode in episodes if episode.episode_index not in matched
    ]
    return pairs, unmatched_demos, unmatched_episodes, notes


def build_renderer(bddl_file: Path, resolution: int, camera_key: str):
    """``state -> (H, W, 3) uint8`` for one camera, via LIBERO's own restore path."""
    try:
        from libero.libero.envs import OffScreenRenderEnv
    except Exception as exc:  # noqa: BLE001 - EGL/robosuite import failures are opaque
        print(
            "Cannot import libero.libero.envs.OffScreenRenderEnv "
            f"({type(exc).__name__}: {exc}).\n"
            "The eval harness solves this with PYTHONPATH=$LIBERO_HOME plus a working EGL "
            "device; see tools/check_egl.py and scripts/eval_libero.sh.",
            file=sys.stderr,
        )
        raise SystemExit(EXIT_MISSING) from exc

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_file),
        camera_heights=resolution,
        camera_widths=resolution,
    )

    def render(state):
        obs = env.regenerate_obs_from_state(state)
        if camera_key not in obs:
            raise KeyError(f"{camera_key} not in observations; got {sorted(obs)}")
        return obs[camera_key]

    return env, render


def resolve_bddl(args, suite: str, hdf5: Path) -> Path | None:
    bddl_root = args.bddl_root or (
        Path(os.environ["LIBERO_HOME"]) / "libero" / "libero" if "LIBERO_HOME" in os.environ else None
    )
    model_file = read_env_args(hdf5).get("model_file")
    if model_file:
        candidate = Path(model_file)
        if not candidate.is_absolute() and bddl_root is not None:
            candidate = bddl_root / candidate
        if candidate.is_file():
            return candidate
    if bddl_root is None:
        return None
    task_stem = task_from_hdf5_path(hdf5).replace(" ", "_")
    for suite_name in (bddl_suite_name(suite), expected_hdf5_name(suite)[: -len(".hdf5")]):
        candidate = bddl_root / "bddl_files" / suite_name / f"{task_stem}.bddl"
        if candidate.is_file():
            return candidate
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hdf5-root", type=Path, required=True, help="dir with <suite>.hdf5 or <suite>/<task>_demo.hdf5")
    parser.add_argument("--lerobot-root", type=Path, required=True, help="the suite's LeRobot dataset dir")
    parser.add_argument("--suite", default=None, help="default: inferred from --lerobot-root")
    parser.add_argument("--task", default=None, help="task string, for the per-task layout")
    parser.add_argument("--frame-store", type=Path, default=None, help="pre-decoded frames (optional, faster)")
    parser.add_argument("--camera", default="observation.images.image", choices=sorted(CAMERAS))
    parser.add_argument("--episodes", type=int, default=3, help="episodes to check in gates 2-3")
    parser.add_argument("--frames", type=int, default=12, help="high-motion frames per episode")
    parser.add_argument("--offsets", default="-2..2")
    parser.add_argument("--resolution", type=int, default=256, help="LIBERO renders training data at 256")
    parser.add_argument("--min-contrast", type=float, default=1.5)
    parser.add_argument("--min-motion", type=float, default=0.5)
    parser.add_argument("--max-rerender-mae", type=float, default=12.0,
                        help="gate 3: a re-render this far from the recorded frame means the "
                             "simulator does not reproduce the recording")
    parser.add_argument("--min-pair-rate", type=float, default=0.8,
                        help="fraction of demos that must match an episode by frame count")
    parser.add_argument("--bddl-root", type=Path, default=None, help="defaults to $LIBERO_HOME/libero/libero")
    parser.add_argument("--pair-by", default="pixels", choices=("length", "pixels"),
                        help="pixels (default) disambiguates episodes that share a frame count")
    parser.add_argument("--skip-render", action="store_true", help="gates 1-2 only (no MuJoCo)")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    suite = args.suite or args.lerobot_root.name
    try:
        hdf5 = resolve_hdf5_path(args.hdf5_root, suite, args.task)
    except FileNotFoundError as exc:
        print(f"MISSING demo file: {exc}", file=sys.stderr)
        print(
            "  The LeRobot conversion keeps only observation.state[8], which cannot restore a "
            "simulator. Fetch the per-task HDF5 (OpenVLA regenerate_libero_dataset.py output, "
            "256x256, no-ops removed, e.g. HF clip-rt/modified_libero_hdf5) into --hdf5-root.",
            file=sys.stderr,
        )
        return EXIT_MISSING

    task = args.task or (task_from_hdf5_path(hdf5) if hdf5.parent != args.hdf5_root else None)
    episodes = read_lerobot_episodes(args.lerobot_root)
    if task:
        episodes = episodes_for_task(episodes, task)
        if not episodes:
            print(f"No LeRobot episode carries the task {task!r}", file=sys.stderr)
            return EXIT_MISSING

    # ---------------------------------------------------------------- gate 1
    demos = list_demos(hdf5)
    demo_lengths = {demo: int(read_states(hdf5, demo).shape[0]) for demo in demos}
    cache: dict[int, np.ndarray] = {}

    def load_episode_frames(episode_index: int):
        if episode_index not in cache:
            if args.frame_store is not None:
                cache[episode_index] = frame_store_frames(args.frame_store, suite, args.camera, episode_index)
            else:
                cache[episode_index] = lerobot_episode_frames(args.lerobot_root, args.camera, episode_index)
        return cache[episode_index]

    notes: list[str] = []
    if args.pair_by == "pixels":
        pairs, unmatched_demos, unmatched_episodes, notes = assign_pairs_by_pixels(
            demo_lengths, episodes, hdf5=hdf5, load_episode_frames=load_episode_frames,
            camera=args.camera, frames=args.frames, offsets=parse_offsets(args.offsets),
        )
    else:
        pairs, unmatched_demos, unmatched_episodes = pair_demos_with_episodes(demo_lengths, episodes)
    rate = len(pairs) / max(1, len(demos))
    gate1 = {
        "hdf5": str(hdf5),
        "task": task,
        "demos": len(demos),
        "episodes": len(episodes),
        "paired": len(pairs),
        "pair_rate": round(rate, 3),
        "pair_by": args.pair_by,
        "notes": notes[:10],
        "unmatched_demos": unmatched_demos[:10],
        "unmatched_episodes": unmatched_episodes[:10],
        "ok": rate >= args.min_pair_rate,
    }
    print(json.dumps({"gate1_demo_episode_pairing": gate1}, indent=2))
    if not gate1["ok"]:
        print(
            f"\nGate 1 FAILED: only {len(pairs)}/{len(demos)} demos ({rate:.0%}) match an episode by "
            f"frame count, below --min-pair-rate {args.min_pair_rate:.0%}.",
            file=sys.stderr,
        )
        return EXIT_CONTRADICTORY
    print(f"Gate 1 passed: {len(pairs)}/{len(demos)} demos matched by frame count.\n")

    offsets = parse_offsets(args.offsets)
    worst = EXIT_ALIGNED
    results: dict[str, list[dict]] = {"gate2_frame_state": [], "gate3_renderer": []}

    # ---------------------------------------------------------------- gate 2
    checked: list[tuple[str, object]] = []
    for demo, episode in pairs[: args.episodes]:
        frames_all = load_episode_frames(episode.episode_index)
        indices, energy = select_motion_frames(frames_all, args.frames, (min(offsets), max(offsets)))
        if energy < args.min_motion:
            print(f"[{demo}] motion {energy:.2f} < {args.min_motion}: not usable", file=sys.stderr)
            worst = max(worst, EXIT_AMBIGUOUS)
            continue
        recorded = hdf5_frames(hdf5, demo, args.camera)
        report = scan(frames_all[indices], recorded, indices, offsets, min_contrast=args.min_contrast)
        entry = {
            "demo": demo, "episode_index": episode.episode_index, "motion": round(energy, 3),
            "frames": indices, **report.as_dict(),
        }
        results["gate2_frame_state"].append(entry)
        print(json.dumps(entry))
        if report.verdict == VERDICT_CONTRADICTORY:
            worst = max(worst, EXIT_CONTRADICTORY)
        elif report.verdict == VERDICT_AMBIGUOUS:
            worst = max(worst, EXIT_AMBIGUOUS)
        else:
            checked.append((demo, episode))

    if not results["gate2_frame_state"]:
        print("Gate 2: no episode could be checked.", file=sys.stderr)
        return EXIT_MISSING

    # ---------------------------------------------------------------- gate 3
    if not args.skip_render and checked:
        bddl_file = resolve_bddl(args, suite, hdf5)
        if bddl_file is None:
            print(f"Cannot locate the bddl file for {hdf5.name}; pass --bddl-root.", file=sys.stderr)
            worst = max(worst, EXIT_MISSING)
        else:
            env, render = build_renderer(bddl_file, args.resolution, CAMERAS[args.camera])
            try:
                state_dim = len(env.get_sim_state())
                for demo, episode in checked[: max(1, args.episodes // 2)]:
                    states = read_states(hdf5, demo)
                    if states.shape[1] != state_dim:
                        print(
                            f"[{demo}] state width {states.shape[1]} != live sim {state_dim}: recorded "
                            "with a different model, cannot be restored.",
                            file=sys.stderr,
                        )
                        worst = max(worst, EXIT_CONTRADICTORY)
                        continue
                    recorded = hdf5_frames(hdf5, demo, args.camera)
                    indices, energy = select_motion_frames(
                        recorded, args.frames, (min(offsets), max(offsets)))
                    rerendered = np.stack([render(state) for state in states[indices]])
                    # Zero offset only: gate 2 already fixed the frame<->state offset, so
                    # what is left is purely "does this simulator reproduce this view".
                    mae = float(np.abs(
                        np.asarray(recorded[indices], dtype=np.float32)
                        - rerendered.astype(np.float32)
                    ).mean())
                    entry = {
                        "demo": demo, "state_dim": state_dim, "frames": indices,
                        "rerender_mae": round(mae, 3),
                        "ok": mae <= args.max_rerender_mae,
                    }
                    results["gate3_renderer"].append(entry)
                    print(json.dumps({"gate3_renderer": entry}))
                    if not entry["ok"]:
                        worst = max(worst, EXIT_CONTRADICTORY)
            finally:
                try:
                    env.close()
                except Exception:  # noqa: BLE001 - close is best effort
                    pass

    if args.json_out:
        args.json_out.write_text(json.dumps({"gate1": gate1, **results}, indent=2, default=str))

    gate2_verdicts = {entry["verdict"] for entry in results["gate2_frame_state"]}
    print()
    if worst == EXIT_ALIGNED and gate2_verdicts == {VERDICT_ALIGNED}:
        found = sorted({entry["best_offset"] for entry in results["gate2_frame_state"]})
        orientation = results["gate2_frame_state"][0]["orientation"]
        print(f"ALIGNED. LeRobot frame t <-> states[t + {found[0]}], orientation {orientation}.")
        if found != [0]:
            print("NOTE: the offset is not 0. The index must carry it, not assume it.")
    else:
        print(f"NOT aligned: {sorted(gate2_verdicts)}. Do not build on this mapping.", file=sys.stderr)
    return worst


if __name__ == "__main__":
    raise SystemExit(main())
