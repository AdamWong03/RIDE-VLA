"""Compare both fields on the perturbed path, then probe the action distribution with fresh paired draws."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ecsd.eval.libero_plus import unnormalize_actions
from ecsd.eval.privileged.graph import embedded
from ecsd.eval.privileged.manifest import SEED, read, seed_for
from ecsd.eval.privileged.policy import WIDTH, Frozen
from ecsd.eval.privileged.rollout import raw_file
from ecsd.eval.privileged.run import directory
from ecsd.eval.privileged.stats import load_csv
from ecsd.eval.privileged.weights import MODELS
from ecsd.flow import denoise_step, prefix_cache, sample_with_path


def path_for(root, split, seed, model, uid, j):
    return root / "fields" / split / f"s{seed}" / model / f"{uid}_j{j}.npz"


def requests(args, rows, branches, *, resume=True):
    meta = json.loads((args.root / "catalog.json").read_text())
    source = directory(args.root, "e2", args.split, args.seed, "fm30", "p")
    for item in branches:
        uid, j = item["uid"], int(item["branch"])
        file = path_for(args.root, args.split, args.seed, args.model, uid, j)
        if resume and file.exists():
            with np.load(file) as z:
                if len(z["draw_p"]) != args.draws:
                    raise ValueError("Independent draw count changed")
            continue
        row = rows[uid]
        with np.load(raw_file(source, row, j)) as z:
            common = (z["robot"][0], meta[uid]["prompt"], int(z["action_seed"][0]))
            p = (z["branch_p"], *common)
            c = (z["branch_c"], *common)
        expected = {}
        for view in ("p", "c"):
            arm = directory(args.root, "e2", args.split, args.seed, args.model, view)
            path = raw_file(arm, row, j)
            if path.exists():
                with np.load(path) as f:
                    expected[view] = f["normalized"][0]
            elif args.model in ("fm30", "released", "sd30"):
                raise FileNotFoundError(path)
        anchor = None
        if args.model != "fm30":
            with np.load(path_for(args.root, args.split, args.seed, "fm30", uid, j)) as z:
                if len(z["draw_p"]) != args.draws:
                    raise ValueError("FM30 and comparison draw counts differ")
                anchor = z["path_p"]
        yield uid, j, file, p, c, expected, anchor


def measure(model, observation, noise):
    pred, path, times = sample_with_path(model, observation, noise)
    embs, pad, att = embedded(model, observation)
    cache = prefix_cache(model, embs, pad, att)

    def velocity(x, t):
        return denoise_step(model, pad, cache, x, t.expand(len(x)))

    own = torch.stack([velocity(x, t) for x, t in zip(path, times, strict=True)])
    following = torch.cat([path[1:], pred[None]], dim=0)
    if not torch.equal(path - 0.1 * own, following):
        raise RuntimeError("Recomputed field does not reproduce all Euler states")
    return pred, path, times, velocity, own


@torch.inference_mode()
def batch(policy, items, args):
    n = len(items)
    items = items + [items[0]] * (WIDTH - n)
    obs_p, eps = policy.inputs_for([r[3] for r in items])
    obs_c, eps_c = policy.inputs_for([r[4] for r in items])
    if not torch.equal(eps, eps_c):
        raise RuntimeError("Different flow initializations")
    xp, path_p, times, vp, own_p = measure(policy.model, obs_p, eps)
    xc, path_c, _, vc, own_c = measure(policy.model, obs_c, eps)
    cross = torch.stack([vc(x, t) for x, t in zip(path_p, times, strict=True)])
    arrays = {
        "xp": xp,
        "xc": xc,
        "path_p": path_p.transpose(0, 1),
        "path_c": path_c.transpose(0, 1),
        "vp": own_p.transpose(0, 1),
        "vc_on_p": cross.transpose(0, 1),
        "vc": own_c.transpose(0, 1),
    }
    if args.model != "fm30":
        # Teacher identity and changed observation can be separated only at common (x,t).
        fm_path = torch.as_tensor(np.stack([r[6] for r in items], axis=1), device=eps.device)
        if not torch.equal(fm_path[0], eps):
            raise ValueError("Different initial noise on FM30 path")
        for name, velocity in (("vp_on_fm", vp), ("vc_on_fm", vc)):
            output = torch.stack([velocity(x, t) for x, t in zip(fm_path, times, strict=True)])
            arrays[name] = output.transpose(0, 1)
    # The independent draws never use the action key on which this state/outcome was selected.
    draws = {"p": [], "c": []}
    for k in range(args.draws):
        noise = policy.noise(seed_for(args.seed, f"{uid}|probe|{j}", "action", k) for uid, j, *_ in items)
        for key, field in (("p", vp), ("c", vc)):
            x = noise
            for t in times:
                x = x - 0.1 * field(x, t)
            draws[key].append(x[:, :, :7])
    for key, values in draws.items():
        arrays["draw_" + key] = torch.stack(values, dim=1)
    data = {k: x[:n].cpu().numpy() for k, x in arrays.items()}
    time_grid = times.cpu().numpy()
    for i, (_, _, file, _, _, expected, _) in enumerate(items[:n]):
        payload = {k: x[i] for k, x in data.items()}
        payload["times"] = time_grid
        for view in ("p", "c"):
            norm = payload["x" + view][:, :7]
            if view in expected and not np.array_equal(norm, expected[view]):
                raise RuntimeError(f"{file.name} {view} did not reproduce branch action")
            payload["action_" + view] = unnormalize_actions(norm, policy.stats)
            payload["cmd_" + view] = unnormalize_actions(payload["draw_" + view], policy.stats)
        file.parent.mkdir(parents=True, exist_ok=True)
        temporary = file.with_suffix(".tmp")
        with temporary.open("wb") as f:
            np.savez_compressed(f, **payload)
        temporary.replace(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--split", default="primary")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--branches", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=32)
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("At least two independent probe draws are required")
    print("device", os.environ.get("CUDA_VISIBLE_DEVICES"), args.model, args.draws)
    policy = Frozen(args.model, args.root / "load.lock", args.docs / "weights.json")
    rows = {r["uid"]: r for r in read(args.docs / "manifest.csv") if r["split"] == args.split}
    branches = load_csv(args.branches)
    it = requests(args, rows, branches)
    start = time.monotonic()
    for i in range(0, len(branches), WIDTH):
        chunk = [req for _ in range(WIDTH) if (req := next(it, None)) is not None]
        if not chunk:
            break
        batch(policy, chunk, args)
        print(i + len(chunk), "branches", round(time.monotonic() - start, 1), "s", flush=True)


if __name__ == "__main__":
    main()
