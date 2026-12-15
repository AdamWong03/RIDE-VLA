"""One native episode, or a continuation after an exactly verified action prefix."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ecsd.eval import cluster, libero_env, workqueue
from ecsd.eval.privileged.geometry import AXIAL
from ecsd.eval.privileged.manifest import TEXT_STUDIES, TEXT_VIEWS, seed_for
from ecsd.eval.privileged.observe import episode, state_keys
from ecsd.eval.privileged.setup import digest

TIMING = ("early", "late")
FIRST_CHUNK = {"one": "c", "delayed": "p", "redraw_one": "redraw_c", "redraw_delayed": "redraw"}
CHANNELS = ("motion", "grip", "redraw_motion", "redraw_grip")
TRANSFER = ("redraw_delta", "redraw_absolute")
COUPLED = {"redraw_flow_front": 1, "redraw_flow_back": 2, "redraw_flow_physical": 3}


def unit_for(row: dict, branch: int | None) -> workqueue.Unit:
    suffix = "" if branch is None else f"_j{branch}"
    return workqueue.Unit(row["suite"] + suffix, row["task_id"], 1)


def raw_file(dest: Path, row: dict, branch: int | None) -> Path:
    return dest / "raw" / (unit_for(row, branch).name + ".npz")


def result_file(dest: Path, row: dict, branch: int | None) -> Path:
    return dest / "results" / (unit_for(row, branch).name + ".json")


def prompt_for(prompt: str, row: dict, view: str) -> str:
    """Only the additional 2x2 experiment drops the exact machine-generated suffix."""
    if view in TEXT_VIEWS:
        return row[view]
    if row.get("track") in TEXT_STUDIES:
        return row["canonical"] if view in {"c", "redraw_c"} else prompt
    if view not in {"text", "both", "redraw_text", "redraw_both"}:
        return prompt
    suffix = " view " + row["view"].replace("_", " ") + " initstate 0"
    if row["noise"]:
        suffix += f" noise {row['noise']}"
    if not prompt.endswith(suffix) or prompt == suffix:
        raise ValueError(f"Unexpected descriptor in {prompt}")
    return prompt.removesuffix(suffix)


def intervention(view, j, branch, seed, uid, *, touched=False):
    """Select the observation and action stream independently at an absolute replan index."""
    clean = view in {"c", "both", "redraw_c", "redraw_both"}
    if view in FIRST_CHUNK:
        if branch is None or j < branch:
            raise ValueError("Missing or invalid continuation point")
        clean = (j == branch) == (FIRST_CHUNK[view] in {"c", "redraw_c"})
    if view in TIMING:
        clean = touched if view == "late" else not touched
    draw = seed + int(view.startswith("redraw"))
    return clean, seed_for(draw, uid, "action", j)


def save(dest: Path, row: dict, branch: int | None, outcome: dict, trace: dict) -> None:
    path = raw_file(dest, row, branch)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    with partial.open("wb") as f:
        np.savez_compressed(f, **trace)
    partial.replace(path)
    path = result_file(dest, row, branch)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(outcome, sort_keys=True) + "\n")
    partial.replace(path)


def finger_ids(env):
    geoms = env.robots[0].gripper.important_geoms
    return {
        env.sim.model.geom_name2id(n): mask
        for side, mask in (("left_finger", 1), ("right_finger", 2))
        for n in geoms[side]
    }


def contact(env, fingers) -> int:
    """Bitmask for finger contacts with other geoms at control-step boundaries (not a grasp label)."""
    flags = 0
    for c in env.sim.data._data.contact:
        a, b = int(c.geom1), int(c.geom2)
        if (a in fingers) != (b in fingers):
            flags |= fingers.get(a, 0) | fingers.get(b, 0)
    return flags


def observed_step(env, command, commands):
    """Observe the real OSC input and scaled delta, leaving the action and return value intact."""
    ctrl = env.robots[0].controller
    if "scale_action" in vars(ctrl) or not ctrl.use_delta or not ctrl.use_ori or ctrl.impedance_mode != "fixed":
        raise ValueError("Expected the native fixed-impedance OSC pose controller")
    original = ctrl.scale_action
    seen = []

    def capture(delta):
        value = np.asarray(delta).copy()
        result = original(delta)
        seen.append(np.stack((value, result)))
        return result

    ctrl.scale_action = capture
    try:
        result = env.step(command)
    finally:
        del ctrl.scale_action
    if len(seen) != 1 or seen[0].shape != (2, 6):
        raise ValueError("Expected exactly one scaled six-axis command per step")
    commands.append(seen[0])
    return result


def issue(actor, actions, fingers, measured, contacts, monitor=None, commands=None):
    """Log each executed step, including a success halfway through a chunk."""
    for a in actions[:5]:
        command = a.tolist()
        step = actor.env.step(command) if commands is None else observed_step(actor.env, command, commands)
        obs, _, actor.done, _ = step
        actor.observation = obs
        actor.steps += 1
        measured.append(libero_env.robot_state(obs))
        contacts.append(contact(actor.env, fingers))
        if monitor is not None:
            monitor.capture(actor.done)
        if actor.finished:
            return


class ReplayPixelsError(RuntimeError):
    """Only a render differs. No physical, controller, clock or RNG divergence is retried."""


def verify(info: dict, original: dict, j: int, uid: str) -> None:
    mismatches = [key for key, x in info.items() if not np.array_equal(x, original[key][j])]
    if mismatches:
        message = f"Prefix mismatch {uid} at replan {j} for {mismatches}"
        if set(mismatches) <= {"clean", "perturbed", "wrist", "raw_clean"}:
            raise ReplayPixelsError(message)
        raise RuntimeError(message)


def predict(sock, observations, robot, prompt, seed):
    cluster.send(sock, [(pixels, robot, prompt, seed) for pixels in observations])
    payload = cluster.receive(sock)
    if payload is None or payload.shape != (len(observations), 10, 14) or not np.isfinite(payload).all():
        raise RuntimeError("Invalid policy response")
    return payload


def query(sock, pixels, robot, prompt, seed):
    payload = predict(sock, [pixels], robot, prompt, seed)
    return payload[0, :, :7], payload[0, :, 7:]


def paired_query(sock, p, c, robot, prompt, key, mask, *, initial):
    codes = (mask, 0, 7) if initial else (mask,)
    cluster.send(sock, [(pixels, robot, prompt, key, k) for k in codes for pixels in (p, c)])
    out = cluster.receive(sock)
    if out is None or out.shape != (2 * len(codes), 10, 14) or not np.isfinite(out).all():
        raise ValueError("Invalid paired prediction")
    if not np.array_equal(out[::2], out[1::2]):
        raise ValueError("Paired rows did not share the final state")
    return out[::2]


def compose(view, candidates):
    """Take the same channels in normalized and controller coordinates. Both predictions use the current state."""
    if view not in CHANNELS or candidates.shape[-3:] != (2, 10, 14):
        raise ValueError("Expected two full action chunks in P, C order")
    motion = int(view.endswith("motion"))
    result = candidates[..., motion, :, :].copy()
    result[..., 6::7] = candidates[..., 1 - motion, :, 6::7]
    return result[..., :7], result[..., 7:]


def transfer(view, candidates):
    """Keep the current FM30(P) grip and change only movement, without a fitted scale."""
    if view not in TRANSFER or candidates.shape[-3:] != (3, 10, 14):
        raise ValueError("Expected FM30(P), FM20(P), FM20(C)")
    u, a, b = (candidates[..., i, :, :] for i in range(3))
    # Both models have the same affine normalization. Calculate the normalized
    # diagnostic and the controller command separately to avoid round trips.
    result = u.copy()
    for section in (slice(6), slice(7, 13)):
        motion = b[..., section].astype(float)
        if view == "redraw_delta":
            motion = u[..., section].astype(float) + (motion - a[..., section])
        result[..., section] = motion
    return result[..., :7], result[..., 7:]


def run_one(
    *,
    root: Path,
    plus: Path,
    meta: dict,
    row: dict,
    seed: int,
    model: str,
    view: str,
    sock,
    branch: int | None = None,
    source: Path | None = None,
    query_rgb=False,
):
    start = time.monotonic()
    uid = row["uid"]
    original = None
    if branch is not None:
        with np.load(raw_file(source, row, None)) as saved:
            original = dict(saved)
        if not 0 <= branch < len(original["step"]):
            raise ValueError("Branch must start at a nonterminal query")
    records = []
    measured = []
    contacts = []
    commands = None
    if branch is not None and (
        (model == "fm30" and view in (*TRANSFER, "redraw", "redraw_motion"))
        or (model == "fm20" and view in ("redraw", "redraw_c"))
    ):
        commands = []
    extra = {}
    previous = None
    auxiliary = view if view in AXIAL else None
    control = original is not None and model == "fm30" and view == "p"
    wrist_hashes = None
    if original is not None:
        wrist_hashes = original["wrist"] if control else original["wrist"][: branch + 1]
    with episode(
        root, plus, row, meta, seed, extra_view=auxiliary, query_rgb=query_rgb, wrist_hashes=wrist_hashes
    ) as pair:
        actor = pair.actor
        if view in (*CHANNELS, *TRANSFER) and type(actor.env.robots[0].gripper).__name__ != "PandaGripper":
            raise ValueError("The channel audit assumes a sign-controlled PandaGripper")
        monitor = None
        if row["track"] in TEXT_STUDIES and row["suite"] in {"libero_object", "libero_spatial"}:
            from ecsd.eval.privileged.stages import Progress

            monitor = Progress(actor.env, row["suite"])
        prompt = prompt_for(actor.prompt, row, view)
        fingers = finger_ids(actor.env)
        measured.append(libero_env.robot_state(actor.observation))
        contacts.append(contact(actor.env, fingers))
        while not actor.finished:
            j = actor.steps // 5
            p, c, info = pair.views()
            if original is not None and (j <= branch or control):
                verify(info, original, j, uid)
                if j < branch:
                    issue(actor, original["actions"][j], fingers, measured, contacts)
                    continue
                if j == branch:
                    for key, values in (("measured", measured), ("contacts", contacts)):
                        if not np.array_equal(values, original[key][: len(values)]):
                            raise RuntimeError(f"Prefix {key} diverged at {uid} j={j}")
                    extra.update(branch_p=p, branch_c=c)
            clean, key = intervention(view, j, branch, seed, uid, touched=any(contacts))
            if view in TIMING:
                info["chose_clean"] = clean
                if view == "late" and "switch_p" not in extra:
                    if not clean:
                        previous = (p, c)
                    else:
                        # Both states precede any change in the executed history. The
                        # previous tail and this front cover the same action times.
                        extra.update(switch_p=p, switch_c=c)
                        if previous is not None:
                            extra.update(previous_p=previous[0], previous_c=previous[1])
            pixels = c if clean else p
            if auxiliary:
                pixels = pair.extra_pixels(p)
                info["auxiliary"] = digest(pixels)
            if view in COUPLED:
                code = COUPLED[view]
                result = paired_query(sock, p, c, info["robot"], prompt, key, code, initial=j == branch)
                info["flow_mask"] = code
                if j == branch:
                    extra["flow_controls"] = result[1:]
                norm, actions = result[0, :, :7], result[0, :, 7:]
            elif view in CHANNELS:
                info["candidates"] = predict(sock, [p, c], info["robot"], prompt, key)
                norm, actions = compose(view, info["candidates"])
            elif view in TRANSFER:
                info["candidates"] = predict(sock, [p, p, c], info["robot"], prompt, key)
                norm, actions = transfer(view, info["candidates"])
            else:
                norm, actions = query(sock, pixels, info["robot"], prompt, key)
            info.update(normalized=norm, actions=actions, used_seed=key)
            records.append(info)
            if control and not np.array_equal(actions, original["actions"][j]):
                raise RuntimeError(f"FM control action mismatch {uid} j={j}")
            issue(actor, actions, fingers, measured, contacts, monitor, commands)
        if not records:
            raise RuntimeError("Episode terminated before the branch")
        if monitor is not None:
            extra.update(monitor.arrays())
        if commands is not None:
            extra["osc_commands"] = np.asarray(commands)
        trace = {k: np.asarray([r[k] for r in records]) for k in records[0]}
        trace.update(
            measured=np.asarray(measured),
            contacts=np.asarray(contacts, dtype=np.uint8),
            terminal=np.asarray(state_keys(actor.env)),
            end_state=actor.env.get_sim_state(),
            success=np.bool_(actor.done),
            **extra,
        )
        if control and any(
            not np.array_equal(trace[k], original[k])
            for k in ("measured", "contacts", "terminal", "end_state", "success")
        ):
            raise RuntimeError(f"FM control terminal mismatch {uid}")
        outcome = {
            "uid": uid,
            "model": model,
            "view": view,
            "seed": seed,
            "branch": branch,
            "env_seed": actor.seed,
            "track": row["track"],
            "suite": row["suite"],
            "task": row["task"],
            "prompt": prompt,
            "budget": actor.max_steps,
            "steps": actor.steps,
            "success": bool(actor.done),
            "replans": len(records),
            "camera": pair.native,
            "terminal_time": float(actor.env.sim.data.time),
            "start_physics": records[0]["physics"],
            "start_controller": records[0]["controller"],
            "start_rng": records[0]["rng"],
            "start_perturbed": records[0]["perturbed"],
            "start_clean": records[0]["clean"],
            "start_action_seed": records[0]["action_seed"],
        }
    outcome["seconds"] = round(time.monotonic() - start, 3)
    return outcome, trace
