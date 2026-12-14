"""Separate same-state field shifts, path dependence, and paired action-distribution shifts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.manifest import write_csv
from ecsd.eval.privileged.stats import load_csv

GROUPS = {
    "front_motion": (slice(5), slice(6)),
    "front_grip": (slice(5), slice(6, 7)),
    "back_motion": (slice(5, 10), slice(6)),
    "back_grip": (slice(5, 10), slice(6, 7)),
}


def distribution(p, c):
    """E||p-c||² = ||E(p-c)||² + Var(p-c). Unbiased components, averaged over coordinates."""
    if p.shape != c.shape or len(p) < 2:
        raise ValueError("Need repeated paired draws")
    delta = p.astype(float) - c.astype(float)
    total = (delta**2).mean()
    scatter = delta.var(axis=0, ddof=1).mean()
    return {
        "paired_mse": total,
        "mean_shift_sq": total - scatter,
        "paired_var": scatter,
        "redraw_mse": 2 * p.astype(float).var(axis=0, ddof=1).mean(),
        "clean_redraw_mse": 2 * c.astype(float).var(axis=0, ddof=1).mean(),
    }


def sign_gap(p, c):
    """At each action index, the marginal close-probability gap is a lower bound for this coupling."""
    p, c = p > 0, c > 0
    gap = abs(p.mean(axis=0) - c.mean(axis=0))
    return {
        "flip": (p != c).mean(),
        "close_gap": gap.mean(),
        "paired_close_only": (c & ~p).mean(),
        "paired_open_only": (p & ~c).mean(),
        "chunk_flip": (p != c).any(axis=1).mean(),
    }


def metrics(z):
    vp = z["vp"].astype(float)
    vc = z["vc"].astype(float)
    direct = z["vc_on_p"].astype(float) - vp
    end = z["xc"].astype(float) - z["xp"].astype(float)
    if not np.allclose(-0.1 * (vc - vp).sum(axis=0), end, atol=3e-6, rtol=1e-5):
        raise ValueError("Euler endpoint does not match the integrated velocity")
    curve = []
    summary = []
    for k, t in enumerate(z["times"]):
        result = {"k": k, "flow_time": round(float(t), 3)}
        for name, (h, d) in GROUPS.items():
            result[name] = np.mean(direct[k, h, d] ** 2)
        curve.append(result)
    draws_p, draws_c = z["draw_p"], z["draw_c"]
    for name, (h, d) in GROUPS.items():
        effect = -0.1 * direct[:, h, d].sum(axis=0)
        delta = end[h, d]
        result = {
            "part": name,
            "field_mse": np.mean(direct[:, h, d] ** 2),
            "direct_mse": np.mean(effect**2),
            "path_response_mse": np.mean((delta - effect) ** 2),
            "endpoint_mse": np.mean(delta**2),
            "direct_dot_endpoint": np.mean(effect * delta),
            "draws": len(draws_p),
            **distribution(draws_p[:, h, d], draws_c[:, h, d]),
        }
        if name.endswith("grip"):
            result.update(sign_gap(z["cmd_p"][:, h, 6], z["cmd_c"][:, h, 6]))
        summary.append(result)
    return curve, summary


def compare_on_fm_path(fm, other):
    """Project the candidate clean field's change onto its view and same-input components."""
    if not np.array_equal(fm["times"], other["times"]) or not np.array_equal(fm["path_p"][0], other["path_p"][0]):
        raise ValueError("Mismatched sampler grid or initial noise")
    f = fm["vp"].astype(float)
    fclean = fm["vc_on_p"].astype(float)
    p = other["vp_on_fm"].astype(float)
    c = other["vc_on_fm"].astype(float)
    out = []
    for name, (h, d) in GROUPS.items():
        # All four velocities see exactly FM30's perturbed Euler coordinates.
        where = (slice(None), h, d)
        identity = (p - f)[where]
        view = (c - p)[where]
        total = (c - f)[where]
        fm_view = (fclean - f)[where]
        out.append(
            {
                "part": name,
                "total_mse": np.mean(total**2),
                "same_view_mse": np.mean(identity**2),
                "candidate_view_mse": np.mean(view**2),
                "candidate_view_dot_total": np.mean(view * total),
                "fm_view_mse": np.mean(fm_view**2),
                "fm_view_dot_same_view": np.mean(fm_view * identity),
                "fm_view_dot_candidate_view": np.mean(fm_view * view),
            }
        )
    return out


def main():
    from ecsd.eval.privileged.fields import path_for
    from ecsd.eval.privileged.rollout import raw_file
    from ecsd.eval.privileged.run import directory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--label", default="e2")
    args = parser.parse_args()
    curves = []
    rows = []
    shared = []
    verified = 0
    for r in load_csv(args.results):
        uid, j = r["uid"], int(r["branch"])
        with np.load(path_for(args.root, r["split"], int(r["seed"]), "fm30", uid, j)) as data:
            anchor = dict(data)
        for model in args.models:
            file = path_for(args.root, r["split"], int(r["seed"]), model, uid, j)
            if model == "fm30":
                probe = anchor
            else:
                with np.load(file) as data:
                    probe = dict(data)
            # Some diagnostic fields were recorded before the corresponding
            # continuations. Validate against the actual first decisions here too.
            for view in ("p", "c"):
                if model + "_" + view not in r:
                    continue
                folder = directory(args.root, "e2", r["split"], int(r["seed"]), model, view)
                suite, suffix = uid.rsplit("-", 1)
                with np.load(raw_file(folder, {"suite": suite, "task_id": int(suffix)}, j)) as actual:
                    if not np.array_equal(actual["normalized"][0], probe["x" + view][:, :7]) or not np.array_equal(
                        actual["actions"][0], probe["action_" + view]
                    ):
                        raise ValueError(("Different sampled command", uid, j, model, view))
                    verified += 1
            curve, summary = metrics(probe)
            keys = {
                "uid": uid,
                "branch": j,
                "model": model,
                "track": r["track"],
                "original_success": r["original_success"],
                "fm30_clean": r["fm30_c"],
            }
            curves.extend({**keys, **c} for c in curve)
            rows.extend({**keys, **s} for s in summary)
            if model != "fm30":
                shared.extend({**keys, **s} for s in compare_on_fm_path(anchor, probe))
    for name, table in (("field_steps", curves), ("signals", rows), ("shared_path", shared)):
        if not table:
            continue
        cols = dict.fromkeys(k for r in table for k in r)
        compact = [
            {k: format(r[k], ".9g") if isinstance(r.get(k), float | np.floating) else r.get(k) for k in cols}
            for r in table
        ]
        write_csv(args.results.parent / f"{args.label}_{name}.csv", compact)
    print("verified commands", verified)


if __name__ == "__main__":
    main()
