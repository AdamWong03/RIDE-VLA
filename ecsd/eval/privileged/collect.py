"""Verify all input pairs and traces, then export compact episode and control-event tables."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.audit import validate
from ecsd.eval.privileged.geometry import AXIAL, split_rotation
from ecsd.eval.privileged.manifest import SEED, TEXT_STUDIES, TEXT_VIEWS, read, registry_files, seed_for, write_csv
from ecsd.eval.privileged.pixels import wrist_difference
from ecsd.eval.privileged.retrieval import effective, routed
from ecsd.eval.privileged.rollout import (
    CHANNELS,
    COUPLED,
    FIRST_CHUNK,
    TIMING,
    TRANSFER,
    compose,
    prompt_for,
    raw_file,
    result_file,
    transfer,
)
from ecsd.eval.privileged.run import directory
from ecsd.eval.privileged.stats import load_csv, rounded

MATCH = (
    "uid",
    "task",
    "track",
    "suite",
    "seed",
    "branch",
    "env_seed",
    "budget",
    "camera",
    "start_physics",
    "start_controller",
    "start_rng",
    "start_clean",
    "start_perturbed",
    "start_action_seed",
)


# The two policy-image hashes already include the wrist. Also compare the raw
# wrist and scene images, sampling clock and sensor keys on every shared prefix.
PREFIX = (
    "physics",
    "controller",
    "state",
    "time",
    "camera_time",
    "rng",
    "robot",
    "wrist",
    "raw_clean",
    "clean",
    "perturbed",
    "sensor_seed",
    "action_seed",
    "used_seed",
)


def first(mask):
    positions = np.flatnonzero(mask)
    return int(positions[0]) if len(positions) else None


def first_matching_start(base, traces):
    """Use the earliest exact initial input. Ignore all later steps and outcomes."""
    matches = []
    for trace in traces:
        changed = {k for k in PREFIX if not np.array_equal(base[k][0], trace[k][0])}
        if changed - {"wrist", "clean", "perturbed"}:
            raise ValueError(f"Initial state differs outside the wrist: {sorted(changed)}")
        if changed and "wrist" not in changed:
            raise ValueError("Different policy images at identical wrist and front pixels")
        matches.append(not changed)
    if not any(matches):
        raise ValueError("Missing exact start")
    return matches.index(True)


def check_wrist_prefix(control, trace):
    """Only wrist pixels and the resulting policy inputs may differ at the first discrepancy."""
    j = wrist_difference(control, trace)
    for field in (*PREFIX, "normalized"):
        stop = j if field in ("clean", "perturbed", "wrist", "normalized") else j + 1
        if not np.array_equal(control[field][:stop], trace[field][:stop]):
            raise ValueError(f"Changed replay prefix: {field}")
    stop = 5 * j + 1
    for field in ("measured", "contacts"):
        if not np.array_equal(control[field][:stop], trace[field][:stop]):
            raise ValueError(f"Changed replay prefix: {field}")
    return j


def first_matching_null(control, traces, key):
    """For an identity camera transformation require the entire existing trajectory."""
    matches = []
    for trace in traces:
        if not np.array_equal(trace["auxiliary"], trace[key]):
            raise ValueError("Axial null control changed pixels")
        if np.array_equal(trace["wrist"], control["wrist"]):
            for field in (*PREFIX, "normalized", "actions", "contacts", "measured", "terminal", "end_state", "success"):
                if not np.array_equal(control[field], trace[field]):
                    raise ValueError(f"Changed null control at identical wrist: {field}")
            matches.append(True)
            continue
        check_wrist_prefix(control, trace)
        matches.append(False)
    if not any(matches):
        raise ValueError("Missing exact null control")
    return matches.index(True)


def replay_source(root, repeats, row, base, audit, *, split, seed, model, view):
    paths = []
    for folder in [root, *repeats]:
        d = directory(folder, "e1", split, seed, model, view)
        if folder == root or result_file(d, row, None).is_file():
            paths.append(d)
    if len(paths) == 1:
        return paths[0]
    traces = []
    for d in paths:
        out = json.loads(result_file(d, row, None).read_text())
        if out["model"] != model or out["view"] != view or out["seed"] != seed or out["branch"] is not None:
            raise ValueError("Wrong replay record")
        with np.load(raw_file(d, row, None)) as data:
            z = dict(data)
        validate(row, out, z)
        traces.append(z)
    control = None
    if view in AXIAL:
        source, key = ("p", "perturbed") if view == "swing" else ("c", "clean")
        d = directory(root, "e1", split, seed, model, source)
        with np.load(raw_file(d, row, None)) as original:
            control = dict(original)
        chosen = first_matching_null(control, traces, key)
    elif view == "late":
        control = base
        chosen = first_matching_late(control, traces)
    else:
        chosen = first_matching_start(base, traces)
    if control is not None and not chosen:
        raise ValueError("Unexpected repeat of an already exact control")
    j = wrist_difference(control, traces[0]) if control is not None else 0
    fields = ("physics", "controller", "rng", "raw_clean", "wrist", "perturbed", "clean")
    for i, z in enumerate(traces):
        # A second unmatched attempt may already have ended at the first
        # attempt's discrepancy. Report its own first discrepancy in that case.
        index = wrist_difference(control, z) if control is not None and len(z["wrist"]) <= j else j
        audit.append(
            {
                "uid": row["uid"],
                "model": model,
                "view": view,
                "round": i,
                "selected": int(i == chosen),
                "success": int(z["success"]),
                "steps": len(z["measured"]) - 1,
                **({"j": index, "reference_wrist": control["wrist"][index]} if control is not None else {}),
                **{k: z[k][index] for k in fields},
            }
        )
    return paths[chosen]


def verify_first_chunk(trace, reference, branch):
    """Both continuations must reach the same next query or terminate identically."""
    for k in ("normalized", "actions", "used_seed"):
        if not np.array_equal(trace[k][0], reference[k][0]):
            raise ValueError(f"Different first chunk {k}")
    end = 5 * (branch + 1) + 1
    for k in ("measured", "contacts"):
        if not np.array_equal(trace[k][:end], reference[k][:end]):
            raise ValueError(f"Different first chunk {k}")
    for k in PREFIX:
        if not np.array_equal(trace[k][:2], reference[k][:2]):
            raise ValueError(f"Different post-chunk {k}")
    if len(trace["actions"]) == 1:
        for k in ("terminal", "end_state", "success"):
            if not np.array_equal(trace[k], reference[k]):
                raise ValueError(f"Different terminal {k}")


def verify_channels(view, trace, sources, branch):
    """Match the source of the arm motion up to the first different executed gripper sign."""
    candidates = trace["candidates"]
    normalized, commands = compose(view, candidates)
    if not np.array_equal(trace["actions"], commands) or not np.array_equal(trace["normalized"], normalized):
        raise ValueError("Wrong executed channels")
    for i, source in enumerate(sources):
        for field, data in (("actions", candidates[..., 7:]), ("normalized", candidates[..., :7])):
            if not np.array_equal(data[0, i], source[field][0]):
                raise ValueError(f"Unmatched initial {field}")
    index = int(view.endswith("motion"))
    source = sources[index]
    start = branch * 5
    steps = len(trace["measured"]) - 1 - start
    signs = np.sign(candidates[:, :, :5, -1])
    different = (signs[:, 0] != signs[:, 1]).ravel()[:steps]
    switch = first(different)
    n = len(commands) if switch is None else switch // 5 + 1
    end = start + (steps if switch is None else switch) + 1
    for field in PREFIX:
        if not np.array_equal(trace[field][:n], source[field][:n]):
            raise ValueError(f"Changed state before first grip difference: {field}")
    if not np.array_equal(candidates[:n, index, :, 7:], source["actions"][:n]):
        raise ValueError("Changed motion source before first grip difference")
    for field in ("measured", "contacts"):
        if not np.array_equal(trace[field][:end], source[field][:end]):
            raise ValueError(f"Changed physical prefix: {field}")
    if switch is None:
        for field in ("terminal", "end_state", "success"):
            if not np.array_equal(trace[field], source[field]):
                raise ValueError(f"Changed terminal without grip difference: {field}")
    return switch, int(different.sum())


def verify_transfer(view, trace, sources, branch):
    candidates = trace["candidates"]
    norm, actions = transfer(view, candidates)
    if not np.array_equal(actions, trace["actions"]) or not np.array_equal(norm, trace["normalized"]):
        raise ValueError("Wrong transferred movement")
    if len(sources) != 3:
        raise ValueError("Missing transfer controls")
    for i, source in enumerate(sources):
        if (
            not np.array_equal(candidates[0, i, :, :7], source["normalized"][0])
            or not np.array_equal(candidates[0, i, :, 7:], source["actions"][0])
            or any(not np.array_equal(trace[k][0], source[k][0]) for k in PREFIX)
        ):
            raise ValueError(f"Unmatched transfer source {i} at branch {branch}")
    if view == "redraw_absolute":
        pair = dict(trace, candidates=candidates[:, [0, 2]])
        verify_channels("motion", pair, (sources[0], sources[2]), branch)
    n = len(trace["measured"]) - 1 - 5 * branch

    def outside(x):
        arm = x[:, :5, :6].reshape(-1, 6)[:n]
        return int((np.abs(arm) > 1).any(axis=1).sum())

    return {"steps": n, "outside": outside(actions), "outside_original": outside(candidates[:, 0, :, 7:])}


def verify_coupled(view, trace, sources):
    if not np.array_equal(trace["flow_mask"], np.full(len(trace["actions"]), COUPLED[view])):
        raise ValueError("Wrong Euler mask")
    controls = trace["flow_controls"]
    if controls.shape != (2, 10, 14):
        raise ValueError("Missing native field controls")
    for obs, v in zip(sources, controls, strict=True):
        for k in PREFIX:
            if not np.array_equal(trace[k][0], obs[k][0]):
                raise ValueError("Different coupled decision state")
        if not np.array_equal(v[:, :7], obs["normalized"][0]) or not np.array_equal(v[:, 7:], obs["actions"][0]):
            raise ValueError("Different coupled control prediction")


def verify_switch(arm, trace, original):
    """The first changed decision still sees exactly the original physical state."""
    seen = np.maximum.accumulate(trace["contacts"] != 0)[trace["step"]]
    if not np.array_equal(trace["chose_clean"], seen if arm == "late" else ~seen):
        raise ValueError("Wrong contact schedule")
    j = first(seen)
    n = len(seen) if j is None else j
    steps = len(trace["contacts"]) if j is None else int(trace["step"][j]) + 1
    for k in PREFIX:
        if not np.array_equal(trace[k][: n + 1], original[k][: n + 1]):
            raise ValueError(f"Changed switching state: {k}")
    for k in ("actions", "normalized"):
        if not np.array_equal(trace[k][:n], original[k][:n]):
            raise ValueError(f"Changed prefix: {k}")
    for k in ("measured", "contacts"):
        if not np.array_equal(trace[k][:steps], original[k][:steps]):
            raise ValueError(f"Changed physical prefix: {k}")
    if j is None and not np.array_equal(trace["terminal"], original["terminal"]):
        raise ValueError("Different terminal despite no switch")
    return None if j is None else int(trace["step"][j])


def first_matching_late(control, traces):
    """Keep the original perturbed trajectory as the reference for both E1 and E2."""
    matches = []
    for trace in traces:
        try:
            verify_switch("late", trace, control)
        except ValueError:
            seen = np.maximum.accumulate(trace["contacts"] != 0)[trace["step"]]
            if not np.array_equal(trace["chose_clean"], seen):
                raise
            j = check_wrist_prefix(control, trace)
            if seen[:j].any():
                raise ValueError("Wrist discrepancy after the switch") from None
            matches.append(False)
        else:
            matches.append(True)
    if not any(matches):
        raise ValueError("Missing exact late switch")
    return matches.index(True)


def timing_pair(clean, early):
    """Prefer the original clean control, then the repeated pair. Never inspect success."""
    if len(clean) != len(early):
        raise ValueError("Repeat both timing arms")
    for k in range(len(early)):
        choices = [(0, 0)] if k == 0 else [(0, k), (k, k), (k, 0)]
        for i, j in choices:
            try:
                verify_switch("early", early[j], clean[i])
            except ValueError:
                continue
            return i, j
    raise ValueError("No matched early pair")


def timing_sources(row, root, repeats, audit):
    views = ("c", "early")
    roots = [root]
    for r in repeats:
        if any(raw_file(directory(r, "e1", "primary", SEED, "fm30", v), row, None).exists() for v in views):
            roots.append(r)
    if len(roots) == 1:
        return {}
    paths = {v: [directory(r, "e1", "primary", SEED, "fm30", v) for r in roots] for v in views}
    traces = {"c": [], "early": []}
    for v, pair in paths.items():
        for d in pair:
            with np.load(raw_file(d, row, None)) as f:
                z = dict(f)
            out = json.loads(result_file(d, row, None).read_text())
            if out["view"] != v or out["model"] != "fm30" or out["seed"] != SEED:
                raise ValueError("Wrong timing record")
            validate(row, out, z)
            traces[v].append(z)
    j = wrist_difference(traces["c"][0], traces["early"][0])
    c, early = timing_pair(traces["c"], traces["early"])
    if (c, early) == (0, 0):
        raise ValueError("Unexpected repeat of an already matched pair")
    chosen = {"c": c, "early": early}
    for v, versions in traces.items():
        for i, z in enumerate(versions):
            audit.append(
                {
                    "uid": row["uid"],
                    "j": j,
                    "view": v,
                    "round": f"repeat_{i}" if i else "initial",
                    "used_timing": int(i == chosen[v]),
                    "success": int(z["success"]),
                    "steps": len(z["measured"]) - 1,
                    **{k: z[k][j] for k in ("physics", "controller", "wrist", "raw_clean", "perturbed", "clean")},
                }
            )
    return {v: paths[v][i] for v, i in chosen.items()}


def events(row, arm, out, z, base):
    j = out["branch"] or 0
    start = 5 * j
    steps = out["steps"] - start
    executed = z["actions"][:, :5].reshape(-1, 7)[:steps]
    closed = executed[:, 6] > 0
    contact = z["contacts"][start:]
    robot = z["measured"][start:]
    previous = bool(base["actions"][j - 1, 4, 6] > 0) if j else False
    switches = closed != np.r_[previous, closed[:-1]]
    delta = executed[:5] - base["actions"][j, : len(executed[:5])]
    different_grip = (executed[:5, 6] > 0) != (base["actions"][j, : len(executed[:5]), 6] > 0)
    distance = float(np.linalg.norm(np.diff(robot[:, :3], axis=0), axis=-1).sum())
    return {
        "uid": row["uid"],
        "branch": out["branch"],
        "arm": arm,
        "track": row["track"],
        "success": int(out["success"]),
        "steps_remaining_used": steps,
        "time_to_success_s": steps * 0.05 if out["success"] else None,
        "start_in_contact": int(contact[0]),
        "contact_before": int(z["contacts"][:start].any()),
        "start_closed_cmd": int(previous),
        "start_aperture": float(abs(robot[0, 6] - robot[0, 7])),
        "first_close": first(closed & switches),
        "first_open": first(~closed & switches),
        "grip_switches": int(switches.sum()),
        "first_contact": first(contact != 0),
        "first_bilateral": first(contact == 3),
        "in_contact_steps": int(np.count_nonzero(contact[1:])),
        "bilateral_steps": int((contact[1:] == 3).sum()),
        "eef_path_m": distance,
        "first_motion_divergence": first(np.any(delta[:, :6] != 0, axis=-1)),
        "first_motion_rms": float(np.sqrt(np.mean(delta[:, :6] ** 2))),
        "first_grip_divergence": first(different_grip),
    }


def pose(row, cam, ref):
    r0 = np.asarray(ref["xmat"]).reshape(3, 3)
    r1 = np.asarray(cam["xmat"]).reshape(3, 3)
    _, _, twist, swing = split_rotation(r0.T @ r1)
    return {
        "uid": row["uid"],
        "view": row["view"],
        "resolution": cam["resolution"],
        "fovy": cam["fovy"],
        "translation_m": np.linalg.norm(np.subtract(cam["xpos"], ref["xpos"])),
        "twist_deg": twist,
        "swing_deg": swing,
        **{
            f"{label}_{key}_{i}": v
            for label, src in (("native", cam), ("nominal", ref))
            for key in ("xpos", "quat")
            for i, v in enumerate(src[key])
        },
    }


def collect(args):
    manifest_name, registry = registry_files(args.study)
    manifest = read(args.docs / manifest_name)
    chosen = {r["uid"]: r for r in manifest if r["split"] == args.split}
    if args.camera_only:
        chosen = {uid: r for uid, r in chosen.items() if r["track"] == "camera"}
    meta = json.loads((args.root / registry).read_text())
    tasks = load_csv(args.branches) if args.branches else [{"uid": uid} for uid in chosen]
    phase = "e2" if args.branches else args.study
    arms = args.arms
    rerenders = []
    starts = []
    nulls = []
    late = []
    if args.late_replay and (
        phase != "e1" or args.split != "reserve" or args.seed != SEED or not {"fm30_p", "fm30_late"} <= set(arms)
    ):
        raise ValueError("Late switch repeats require the original reserve terms")
    if args.null_replay and (
        phase != "e1"
        or not args.camera_only
        or args.start_replay
        or args.timing_replay
        or arms[:2] != ["fm30_p", "fm30_c"]
        or set(arms[2:]) != {"fm30_swing", "fm30_twist"}
    ):
        raise ValueError("Null control repeats require the four ordered camera arms")
    if args.start_replay and (phase != "e1" or args.timing_replay):
        raise ValueError("Start rerenders require an ordinary E1 block")
    if args.timing_replay and (
        phase != "e1"
        or args.seed != SEED
        or args.split != "primary"
        or set(arms) != {"fm30_p", "fm30_c", "fm30_early", "fm30_late"}
    ):
        raise ValueError("Rerendered controls are exclusive to the four-arm timing table")
    if len(arms) != len(set(arms)):
        raise ValueError("Duplicated arms")
    text_views = {arm.split("_", 1)[1] for arm in arms}.intersection(TEXT_VIEWS)
    if text_views:
        if phase != "language":
            raise ValueError("Retrieved prompt is only defined on language episodes")
        choice = bool(text_views - {"retrieved"})
        chosen = {r["uid"]: r for r in routed(args.root, chosen.values(), meta, choice=choice)}
    samples = []
    logs = []
    stages = []
    cameras = []
    checked = Counter()
    reused = 0
    for t in tasks:
        uid = t["uid"]
        row = chosen[uid]
        override = timing_sources(row, args.root, args.timing_replay, rerenders) if args.timing_replay else {}
        branch = int(t["branch"]) if args.branches else None
        result = {"split": args.split, "seed": args.seed, **t}
        ref = None
        seen = set()
        home = directory(args.root, args.study, args.split, args.seed, "fm30", "p")
        with np.load(raw_file(home, row, None)) as data:
            base = dict(data)
        if args.branches and bool(base["success"]) != bool(int(t["original_success"])):
            raise ValueError("Mismatched selection")
        for arm in arms:
            model, requested = arm.split("_", 1)
            view = effective(row, requested)
            if requested in TEXT_VIEWS:
                result[arm + "_source"] = view
                result[arm + "_reused"] = int((model, view) in seen)
                reused += result[arm + "_reused"]
            seen.add((model, view))
            dest = override.get(view) or directory(args.root, phase, args.split, args.seed, model, view)
            repeats, audit = args.start_replay, starts
            if view == "late":
                repeats, audit = args.late_replay, late
            elif view in AXIAL:
                repeats, audit = (args.null_replay if abs(cameras[-1]["twist_deg"]) < 1e-10 else None), nulls
            if repeats:
                dest = replay_source(
                    args.root, repeats, row, base, audit, split=args.split, seed=args.seed, model=model, view=view
                )
            out = json.loads(result_file(dest, row, branch).read_text())
            if (
                out["uid"] != uid
                or out["seed"] != args.seed
                or out["branch"] != branch
                or out["model"] != model
                or out["view"] != view
                or out["env_seed"] != seed_for(args.seed, uid, "env")
                or out["prompt"] != prompt_for(meta[uid]["prompt"], row, requested)
            ):
                raise ValueError(("Wrong source", arm, uid))
            if ref is None:
                ref = out
                if phase == "e1":
                    path = args.root / "calibration" / row["suite"] / (row["task"] + ".json")
                    cameras.append(pose(row, out["camera"], json.loads(path.read_text())))
            mismatch = [k for k in MATCH if out[k] != ref[k]]
            if mismatch:
                raise ValueError(("Input mismatch", uid, branch, arm, mismatch))
            with np.load(raw_file(dest, row, branch)) as f:
                trace = dict(f)
            validate(row, out, trace)
            if view in COUPLED:
                paths = [directory(args.root, phase, args.split, args.seed, model, v) for v in ("redraw", "redraw_c")]
                with np.load(raw_file(paths[0], row, branch)) as p, np.load(raw_file(paths[1], row, branch)) as c:
                    verify_coupled(view, trace, (p, c))
                checked["paired_velocity_audits"] += 1
            if view in CHANNELS:
                pair = ("redraw", "redraw_c") if view.startswith("redraw") else ("p", "c")
                paths = [directory(args.root, phase, args.split, args.seed, model, v) for v in pair]
                with np.load(raw_file(paths[0], row, branch)) as p, np.load(raw_file(paths[1], row, branch)) as c:
                    switch, count = verify_channels(view, trace, (p, c), branch)
                result[arm + "_first_sign_change"] = switch
                result[arm + "_changed_signs"] = count
                checked["channel_audits"] += 1
                checked["same_sign_throughout"] += int(switch is None)
            if view in TRANSFER:
                sources = []
                for m, v in (("fm30", "redraw"), ("fm20", "redraw"), ("fm20", "redraw_c")):
                    reference = directory(args.root, phase, args.split, args.seed, m, v)
                    with np.load(raw_file(reference, row, branch)) as f:
                        sources.append(dict(f))
                for key, value in verify_transfer(view, trace, sources, branch).items():
                    checked[view + "_" + key] += value
                checked["transfer_audits"] += 1
            if view in TIMING:
                prefix = "p" if view == "late" else "c"
                original = override.get(prefix) or directory(args.root, phase, args.split, args.seed, model, prefix)
                with np.load(raw_file(original, row, None)) as f:
                    result[arm + "_switch"] = verify_switch(view, trace, f)
                checked["switch_audits"] += 1
            if "atoms" in trace:
                from ecsd.eval.privileged.stages import markers

                progress = markers(trace, out["steps"])
                if progress["goal_met"] != int(out["success"]):
                    raise ValueError("Goal mismatch")
                # Do not attribute a placement that was already true at reset to the policy.
                alt = trace["alternatives"]
                progress["initial_alternatives"] = int(alt[0].sum())
                progress["new_alternative"] = int((alt[1:] & ~alt[:-1]).any())
                stages.append({"uid": uid, "arm": arm, **progress})
            if view in AXIAL:
                if len(trace["auxiliary"]) != out["replans"]:
                    raise ValueError("Missing camera intervention")
                if abs(cameras[-1]["twist_deg"]) < 1e-10:
                    source_view, key = ("p", "perturbed") if view == "swing" else ("c", "clean")
                    original = directory(args.root, phase, args.split, args.seed, model, source_view)
                    with np.load(raw_file(original, row, None)) as f:
                        try:
                            first_matching_null(dict(f), [trace], key)
                        except ValueError as error:
                            raise ValueError(f"Axial null check failed for {uid} {view}: {error}") from error
                    checked["axial_nulls"] += 1
            for k in ("physics", "controller", "rng", "perturbed", "clean", "action_seed"):
                if trace[k][0] != out["start_" + k] or trace[k][0] != base[k][branch or 0]:
                    raise ValueError(("Unmatched branch", uid, branch, arm, k))
            if phase == "e2" and arm == "fm30_p":
                for key in ("actions", "normalized", *PREFIX):
                    if not np.array_equal(base[key][branch:], trace[key]):
                        raise ValueError(("Control divergence", uid, branch, key))
                for key in ("terminal", "end_state", "measured", "contacts", "success"):
                    if not np.array_equal(base[key], trace[key]):
                        raise ValueError(("Control divergence", uid, branch, key))
            if phase == "e2" and view in FIRST_CHUNK:
                original = directory(args.root, phase, args.split, args.seed, model, FIRST_CHUNK[view])
                with np.load(raw_file(original, row, branch)) as f:
                    verify_first_chunk(trace, f, branch)
                checked["first_chunk_audits"] += 1
            checked["replans"] += out["replans"]
            checked["episodes"] += 1
            checked["steps_including_replay"] += out["steps"]
            checked["elapsed_worker_s"] += out["seconds"]
            checked[row["track"] + "_frames"] += out["replans"]
            checked["same_pixels"] += int((trace["perturbed"] == trace["clean"]).sum())
            logs.append(events(row, arm, out, trace, base))
            result[arm] = int(out["success"])
            result[arm + "_steps"] = out["steps"]
        samples.append(result)
        if len(samples) % 50 == 0:
            print("checked", len(samples), "/", len(tasks), flush=True)
    write_csv(args.out, samples)
    if rerenders:
        write_csv(args.out.with_name("switch_replay.csv"), rerenders)
    if starts:
        write_csv(args.out.with_name(args.out.stem + "_start_replay.csv"), starts)
    if nulls:
        write_csv(args.out.with_name(args.out.stem + "_null_replay.csv"), nulls)
    if late:
        write_csv(args.out.with_name(args.out.stem + "_late_replay.csv"), late)
    if stages:
        write_csv(args.out.with_name(args.out.stem + "_stages.csv"), stages)
    write_csv(args.root / (args.out.stem + "_events.csv"), rounded(logs))
    if phase == "e2":
        write_csv(args.out.with_name(args.out.stem + "_events.csv"), rounded(logs))
    elif args.cameras:
        write_csv(args.cameras, cameras)
    print(dict(checked), "reused", reused)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--split", default="primary")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--branches", type=Path)
    parser.add_argument("--study", default="e1", choices=("e1", *TEXT_STUDIES))
    parser.add_argument("--cameras", type=Path)
    parser.add_argument("--camera-only", action="store_true")
    parser.add_argument("--timing-replay", type=Path, nargs="+", help="Chronological roots with both timing arms")
    parser.add_argument("--start-replay", type=Path, nargs="+", help="E1 rerenders, ordered by acquisition time")
    parser.add_argument("--null-replay", type=Path, nargs="+", help="Rerenders of zero-twist camera controls, in order")
    parser.add_argument("--late-replay", type=Path, nargs="+", help="Late repeats against the original P history")
    collect(parser.parse_args())


if __name__ == "__main__":
    main()
