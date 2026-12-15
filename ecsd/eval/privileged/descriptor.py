"""Probe benchmark descriptors on the same stored physical states and Gaussian draws."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.directions import summarize
from ecsd.eval.privileged.manifest import SEED, read, seed_for, write_csv
from ecsd.eval.privileged.rollout import prompt_for, raw_file
from ecsd.eval.privileged.stats import Clusters, interval, load_csv, ratio, rounded


def choose(uid, prompt, bare, suffixes, tokenize):
    """Change numerical metadata only. Match the actual token count including the task."""

    def length(text):
        tokens, mask = tokenize(text)
        if len(tokens) != len(mask) or mask.all():
            raise ValueError("Truncated or full prompt")
        return int(mask.sum())

    n = length(prompt)
    others = sorted({bare + s for s in suffixes if bare + s != prompt and length(bare + s) == n})
    if not others or not prompt.startswith(bare + " view "):
        raise ValueError(f"No token-matched alternative for {uid}")
    replacement = others[seed_for(SEED, uid, "descriptor") % len(others)]
    return replacement, {
        "uid": uid,
        "replacement": replacement[len(bare) + 1 :],
        "tokens": n,
        "bare_tokens": length(bare),
        "choices": len(others),
    }


def prompts(root, rows, ids, tokenize):
    catalog = json.loads((root / "catalog.json").read_text())
    bank = {}
    pairs = {}
    for uid, row in rows.items():
        prompt = catalog[uid]["prompt"]
        bare = prompt_for(prompt, row, "text")
        bank.setdefault(row["track"], set()).add(prompt[len(bare) :])
        pairs[uid] = (prompt, bare)
    for uid in sorted(ids):
        original, bare = pairs[uid]
        other, meta = choose(uid, original, bare, bank[rows[uid]["track"]], tokenize)
        yield uid, (original, bare, other), meta


def measure(args, rows, branches, texts, model):
    from ecsd.eval.privileged.fields import path_for
    from ecsd.eval.privileged.policy import Frozen
    from ecsd.eval.privileged.run import directory

    start = time.monotonic()
    policy = None
    source = directory(args.root, "e2", "primary", SEED, "fm30", "p")
    for i, point in enumerate(branches):
        uid, j = point["uid"], int(point["branch"])
        path = args.root / "descriptors" / model / (uid + f"_j{j}.npz")
        if path.exists():
            with np.load(path) as data:
                if tuple(data["texts"]) != texts[uid]:
                    raise ValueError("Descriptor changed on resume")
                out = data["out"]
        else:
            if policy is None:
                policy = Frozen(model, args.root / "load.lock", args.docs / "weights.json", graph=True)
            with np.load(raw_file(source, rows[uid], j)) as raw:
                images = [np.ascontiguousarray(raw["branch_" + v]) for v in ("p", "c")]
                robot = raw["robot"][0]
            seeds = [seed_for(SEED, f"{uid}|probe|{j}", "action", k) for k in range(8)]
            queries = [(im, robot, prompt, s) for prompt in texts[uid] for im in images for s in seeds]
            out = policy(queries).reshape(3, 2, 8, 10, 14)[:, :, :, :, :7]
        with np.load(path_for(args.root, "primary", SEED, model, uid, j)) as expected:
            if out.shape != (3, 2, 8, 10, 7) or any(
                not np.array_equal(out[0, k], expected["draw_" + v][:8]) for k, v in enumerate(("p", "c"))
            ):
                raise ValueError(f"{uid} {j} {model} changed original draws")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream, texts=texts[uid], out=out)
            tmp.replace(path)
        if (i + 1) % 8 == 0 or i + 1 == len(branches):
            print(model, i + 1, "matched", round(time.monotonic() - start, 2), "s", flush=True)
        yield point, out[:, :, :, :5, :6].astype(float)


def changes(out):
    (p, c), (a, b), (u, v) = out
    # Each row compares Y to X. X is a measured intervention, never an action label.
    yield "numbers_p", a - p, u - p
    yield "numbers_c", b - c, v - c
    yield "image_only", b - p, c - p
    yield "text_only", b - p, a - p
    yield "image_bare", c - p, b - a
    yield "image_other", c - p, v - u


def sensitivity(x, y, task):
    per_state = ratio(y, x)
    finite = per_state[np.isfinite(per_state)]
    leave = []
    for k in np.unique(task):
        mask = task != k
        if x[mask].sum() > 0:
            leave.append(y[mask].sum() / x[mask].sum())
    return {
        "y_smaller": int((y < x).sum()),
        "defined": len(finite),
        "median_ratio": np.median(finite) if len(finite) else None,
        "delete_task_min": min(leave, default=None),
        "delete_task_max": max(leave, default=None),
    }


def evaluate(groups):
    rows, energy = [], []
    for model, data in groups.items():
        for record, out in data:
            for key, x, y in changes(out):
                rows.append((record, model, key, x, y))
        for track in ("camera", "sensor", "combined"):
            block = [r for r in data if track == "combined" or r[0]["track"] == track]
            design = Clusters([r[0] for r in block], population=False)
            for key in ("numbers_p", "numbers_c", "image_only", "image_bare"):
                xy = [(x, y) for _, out in block for k, x, y in changes(out) if k == key]
                x, y = np.array(xy).swapaxes(0, 1)
                squares = [np.square(d).mean(axis=(1, 2, 3)) for d in (x, y, x - y)]
                a, b, c = map(design.mean, squares)
                part = ratio(b, a)
                lo, hi = interval(part[1:])
                energy.append(
                    {
                        "model": model,
                        "track": track,
                        "probe": key,
                        "n": len(block),
                        "tasks": design.clusters,
                        "x_mse": format(a[0], ".9g"),
                        "y_mse": format(b[0], ".9g"),
                        "difference_mse": format(c[0], ".9g"),
                        "ratio": part[0],
                        "lo": lo,
                        "hi": hi,
                        **sensitivity(*squares[:2], design.index),
                    }
                )
    results = list(summarize(rows, population=False))
    for r in results:
        r["model"] = r.pop("units")
    return rounded(results), rounded(energy)


def main():
    from ecsd.model import make_tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--check-text", action="store_true")
    args = parser.parse_args()
    rows = {r["uid"]: r for r in read(args.docs / "manifest.csv")}
    branches = load_csv(args.docs / "branches.csv")
    ids = {r["uid"] for r in branches}
    bank = list(prompts(args.root, rows, ids, make_tokenizer(200).tokenize))
    texts = {uid: words for uid, words, _ in bank}
    details = [record for _, _, record in bank]
    print(len(texts), "matched descriptors, min options", min(r["choices"] for r in details))
    if args.check_text:
        return
    outputs = {m: list(measure(args, rows, branches, texts, m)) for m in ("fm20", "fm30")}
    directions, energy = evaluate(outputs)
    write_csv(args.docs / "descriptor_pairs.csv", details)
    write_csv(args.docs / "descriptor_directions.csv", directions)
    write_csv(args.docs / "descriptor_energy.csv", energy)


if __name__ == "__main__":
    main()
