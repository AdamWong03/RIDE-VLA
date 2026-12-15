"""Trace whether unused velocity outputs affect executed channels through later Euler updates."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.manifest import SEED, read, seed_for, write_csv
from ecsd.eval.privileged.stats import Clusters, interval, load_csv, ratio, rounded

MODELS = ("fm30", "sd30")
N = 8
MASKS = ("p", "front", "back", "physical", "padding", "front_padding", "back_padding", "c")


def groups():
    group = np.full((10, 32), 4, dtype=np.int32)
    group[:5, :7] = 1
    group[5:, :7] = 2
    return group


def integrate(p, c, noise, times):
    """Every mask gets its own trajectory and fresh field evaluations at every step."""
    import torch

    if noise.shape[1:] != (10, 32) or times.shape != (10,):
        raise ValueError("Expected a ten-step pi0.5 trajectory")
    group = torch.as_tensor(groups(), device=noise.device)
    chunks = []
    for code in range(8):
        x = noise
        active = (group & code) != 0
        for t in times:
            if code == 0:
                v = p(x, t)
            elif code == 7:
                v = c(x, t)
            else:
                v = torch.where(active, c(x, t), p(x, t))
            x = x - 0.1 * v
        chunks.append(x)
    return torch.stack(chunks, dim=1)


def sample(policy, batch):
    import torch

    from ecsd.eval.privileged.graph import embedded
    from ecsd.flow import denoise_step, prefix_cache

    def field(side):
        observation, eps = policy.inputs_for([r[side] for r in batch])
        embs, pad, att = embedded(policy.model, observation)
        cache = prefix_cache(policy.model, embs, pad, att)

        def velocity(x, t):
            return denoise_step(policy.model, pad, cache, x, t.expand(len(x)))

        return velocity, eps

    p, noise = field(3)
    c, other = field(4)
    if not torch.equal(noise, other):
        raise ValueError("Different initializations")
    keys = [(r[0], r[1]) for r in batch]
    stored = []
    for _, _, file, _, _, expected, _ in batch:
        with np.load(file) as z:
            ref = {k: z[k] for k in ("xp", "xc", "times")}
            for v in ("p", "c"):
                if not np.array_equal(ref["x" + v][:, :7], expected[v]):
                    raise ValueError("Unverified original control")
                ref["draw_" + v] = z["draw_" + v][:N]
        stored.append(ref)
    grid = stored[0]["times"]
    if any(not np.array_equal(z["times"], grid) for z in stored):
        raise ValueError("Different Euler grids")
    times = torch.as_tensor(grid, device=noise.device)
    outputs = [integrate(p, c, noise, times)]
    for k in range(N):
        draw = policy.noise(seed_for(SEED, f"{u}|probe|{j}", "action", k) for u, j in keys)
        outputs.append(integrate(p, c, draw, times))
    result = torch.stack(outputs, dim=1).cpu().numpy()
    if result.shape != (len(batch), N + 1, 8, 10, 32) or not np.isfinite(result).all():
        raise ValueError("Invalid mixed outputs")
    for i, z in enumerate(stored):
        for index, view in ((0, "p"), (7, "c")):
            if not np.array_equal(z["x" + view], result[i, 0, index]):
                raise ValueError(("Different original output", keys[i], view))
            if not np.array_equal(z["draw_" + view], result[i, 1:, index, :, :7]):
                raise ValueError(("Different independent outputs", keys[i], view))
    return result


def probe(args):
    import torch

    from ecsd.eval.libero_plus import unnormalize_actions
    from ecsd.eval.privileged.fields import requests
    from ecsd.eval.privileged.policy import WIDTH, Frozen

    start = time.monotonic()
    model = args.model
    policy = Frozen(model, args.root / "load.lock", args.docs / "weights.json")
    index = {r["uid"]: r for r in read(args.docs / "manifest.csv") if r["split"] == "primary"}
    branches = load_csv(args.docs / "branches.csv")
    source = requests(args, index, branches, resume=False)
    out = args.root / "coupling" / model
    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for i in range(0, len(branches), WIDTH):
            rows = [next(source) for _ in range(min(WIDTH, len(branches) - i))]
            predictions = sample(policy, rows + [rows[0]] * (WIDTH - len(rows)))
            for (uid, j, *_), z in zip(rows, predictions[: len(rows)], strict=True):
                path = out / f"{uid}_j{j}.npz"
                np.savez_compressed(path, x=z, actions=unnormalize_actions(z[..., :7], policy.stats))
            print(model, i + len(rows), "verified", round(time.monotonic() - start, 2), "s", flush=True)


MEASURES = ("motion", "command", "grip", "sign")


def observations(x, actions):
    """Keep averages over coordinates for movement and counts over time for gripper signs."""
    if x.shape != (N + 1, 8, 10, 32) or actions.shape != (N + 1, 8, 10, 7):
        raise ValueError("Incomplete field intervention")
    if not np.isfinite(x).all() or not np.isfinite(actions).all():
        raise ValueError("Nonfinite field intervention")
    for name, index in (("original", slice(1)), ("fresh", slice(1, None))):
        z = x[index, :, :5].astype(float)
        a = actions[index, :, :5].astype(float)
        arrays = {"motion": z[..., :6], "command": a[..., :6], "grip": a[..., 6]}
        for i, mask in enumerate(MASKS):
            record = {"draw": name, "mask": mask}
            for side, ref in (("p", 0), ("c", 7)):
                for key, v in arrays.items():
                    record[key + "_" + side] = format(((v[:, i] - v[:, ref]) ** 2).mean(), ".12g")
                record["sign_" + side] = int(np.sum((a[:, i, :, 6] > 0) != (a[:, ref, :, 6] > 0)))
            yield record


def collect(root, branches):
    for row in branches:
        uid, j = row["uid"], int(row["branch"])
        for model in MODELS:
            with np.load(root / "coupling" / model / f"{uid}_j{j}.npz") as z:
                for rec in observations(z["x"], z["actions"]):
                    yield {"uid": uid, "branch": j, "model": model, **rec}


def summary(branches, data):
    """Compare every intervention with both native endpoints on exactly the same states."""
    index = {(r["uid"], int(r["branch"]), r["model"], r["draw"], r["mask"]): r for r in data}
    if len(index) != len(data) or len(index) != len(branches) * len(MODELS) * 2 * len(MASKS):
        raise ValueError("Incomplete coupling table")
    for track in ("combined", "camera", "sensor"):
        block = [r for r in branches if track == "combined" or r["track"] == track]
        design = Clusters(block, population=False)
        for model in MODELS:
            for draw in ("original", "fresh"):
                ids = [(r["uid"], int(r["branch"]), model, draw) for r in block]
                for key in MEASURES:
                    grid = np.asarray(
                        [[[index[(*i, mask)][key + "_" + side] for side in ("p", "c")] for mask in MASKS] for i in ids],
                        dtype=float,
                    )
                    if not np.isfinite(grid).all() or (grid < 0).any():
                        raise ValueError("Invalid distances")
                    control = grid[:, 7, 0]
                    if grid[:, 0, 0].any() or grid[:, 7, 1].any() or not np.array_equal(grid[:, 0, 1], control):
                        raise ValueError("Unmatched native endpoints")
                    scale = design.total(control)
                    for m, mask in enumerate(MASKS[1:7], start=1):
                        changed, error = [design.total(v) for v in grid[:, m].T]
                        relative = 100 * ratio(error, scale)
                        low, high = interval(relative[1:])
                        yield {
                            "track": track,
                            "model": model,
                            "draw": draw,
                            "part": key,
                            "mask": mask,
                            "states": len(block),
                            "tasks": design.clusters,
                            "draws_per_state": 1 if draw == "original" else N,
                            "full": format(scale[0], ".10g"),
                            "from_p": format(changed[0], ".10g"),
                            "from_c": format(error[0], ".10g"),
                            "from_p_pct": 100 * changed[0] / scale[0] if scale[0] else None,
                            "from_c_pct": relative[0] if scale[0] else None,
                            "lo": low,
                            "hi": high,
                            "closer_than_p": int((grid[:, m, 1] < control).sum()),
                        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--docs", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--model", choices=MODELS)
    mode.add_argument("--collect", action="store_true")
    parser.set_defaults(seed=SEED, split="primary", draws=32)
    args = parser.parse_args()
    if (args.model or args.collect) and not args.root:
        parser.error("Collecting or measuring requires --root")
    if args.model:
        probe(args)
        return
    branches = load_csv(args.docs / "branches.csv")
    data = args.docs / "coupling.csv"
    if args.collect:
        write_csv(data, list(collect(args.root, branches)))
    write_csv(args.docs / "coupling_summary.csv", rounded(list(summary(branches, load_csv(data)))))


if __name__ == "__main__":
    main()
