"""Recompute the paired NOSD follow-up using only local CSVs and NumPy.

Run the file directly. No torch, checkpoint, GPU, network or simulator is used.
Rows in development tables average four frames of one source demonstration.
Intervals resample whole tasks, keeping all conditions and noises together.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 20261217
REPS = 5000
WEIGHT = 0.07
MODELS = ("fm30_student", "sd30_student", "fm30_ema", "sd30_ema")
GROUPS = ("vision", "projector", "language", "expert", "total")


def read(name):
    with (HERE / (name + ".csv")).open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def col(rows, field):
    return np.array([float(r[field]) for r in rows])


def by(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return groups


def grouped(rows, clusters, features, weights=None):
    """Point & bootstrap means. Cluster sums include all repeated observations."""
    names = list(features)
    weights = np.ones(len(rows)) if weights is None else weights
    _, inv = np.unique(clusters, return_inverse=True)
    count = np.bincount(inv, weights)
    assert len(rows) == len(inv) == len(weights)
    assert np.all(count > 0)
    values = np.stack([count, *[np.bincount(inv, weights * features[k]) for k in names]], axis=1)
    gen = np.random.default_rng(SEED)
    total = [values.sum(axis=0, keepdims=True)]
    for i in range(0, REPS, 100):
        draw = gen.integers(len(count), size=(min(100, REPS - i), len(count)))
        total.append(values[draw].sum(axis=1))
    total = np.concatenate(total)
    assert np.isfinite(total).all()
    return dict(zip(names, (total[:, 1:] / total[:, :1]).T, strict=True))


def ci(values, scale=1):
    p, (lo, hi) = values[0] * scale, np.quantile(values[1:] * scale, [0.025, 0.975])
    return f"{p:.6g} [{lo:.6g}, {hi:.6g}]"


def table(name, model):
    rows = sorted([r for r in read(name) if r["model"] == model], key=lambda x: int(x["episode"]))
    assert [int(r["episode"]) for r in rows] == list(range(120)), (name, model)
    return rows


def task_ids():
    development = read("development")
    assert [int(r["episode"]) for r in development] == list(range(120))
    assert len({r["motion_hash"] for r in development}) == 120
    assert np.all(col(development, "wrist_mae") == 0)
    ids = [r["suite"] + "/" + r["task"] for r in development]
    assert len(set(ids)) == 40
    assert set(Counter(ids).values()) == {3}
    for task in by(development, "task").values():
        assert {r["family"] for r in task} == {"distance", "orbit", "rotation"}
    return ids


def exposure():
    """Analytic expectation assuming independent uniform frame and variant draws."""
    r = read("exposure_by_geometry")
    k = col(r, "variants_no_pose_change")
    n = col(r, "frames")
    pairs = 4 * n.sum()
    assert n.sum() == 236713
    assert col(r, "episodes").sum() == 1488
    assert np.dot(k, n) == col(r, "standard_pairs").sum() == 420015
    expected = -np.expm1((30000 * 256) * np.log1p(-0.4 * k / pairs))
    assert np.allclose(n * expected, col(r, "standard_off"))
    print("CACHE fractional coverage")
    print("standard pose per draw", np.dot(k, n) / pairs)
    print("base frames with >=1 standard pose", n[k > 0].sum() / n.sum())
    print("base frames with both poses", n[(k > 0) & (k < 4)].sum() / n.sum())
    print("expected >=1 standard pose without online transforms", np.average(expected, weights=n))
    wrist = col(r, "wrist_identical").sum()
    print("exact wrist per draw without online transforms", 0.4 * wrist / pairs)
    lo, hi = (col(r, "wrist_" + k) for k in ("lower", "upper"))
    assert np.all((lo >= 0) & (lo <= hi) & (hi <= n))
    print("expected base frame coverage with unmodified wrist, bounds", lo.sum() / n.sum(), hi.sum() / n.sum())
    with (HERE.with_name("2026-12-17-online-sg-probe") / "cache.csv").open(encoding="utf-8", newline="") as fp:
        exact = {z["category"]: int(z["equal_wrist"]) for z in csv.DictReader(fp)}
    assert exact.pop("All") == sum(exact.values()) == wrist
    print("camera and sensor among unchanged wrist frames", (exact["camera"] + exact["sensor"]) / wrist)
    for row in read("layouts"):
        if row["suite"] == "all":
            print(
                "layout after",
                row["ticks"],
                "n",
                row["n"],
                "full matches",
                row["equal_state_excl_time"],
                "median nearest RMS (mm)",
                row["median_rms_mm"],
            )
    for row in read("pixels_512"):
        if row["group"] == "all":
            print(
                row["view"],
                "exact front/wrist, both MAEs <1 / <3 / <5 out of 512",
                *(row[k] for k in ("orig_front", "orig_wrist", "below1", "below3", "below5")),
            )


def exposure_signal():
    """Cache-only exploratory slices: does the clean input help where the pose always changes?"""
    r = read("exposure_signal")
    assert int(col(r, "n").sum()) == 3072
    clusters = by(r, "episode")
    assert len(clusters) == 715
    with (HERE.parent / "2026-12-17-online-sg-probe" / "episode_sums.csv").open(encoding="utf-8", newline="") as fp:
        previous = list(csv.DictReader(fp))
    assert len(previous) == len(clusters)
    for key in ("n", "sp", "sn", "tp", "tn", "ap", "an", "contrast", "augfm_contrast"):
        old = {"contrast": "sd_gap", "augfm_contrast": "fm_gap"}.get(key, key)
        # Prior tables did not retain the episode ID. Match the totals and the
        # distribution of episode sums independently of either file's order.
        x = np.sort([col(v, key).sum() for v in clusters.values()])
        np.testing.assert_allclose(x, np.sort(col(previous, old)), rtol=1e-8, atol=1e-10)
    for g in clusters.values():
        assert len({z["k"] for z in g}) == 1
    changed = {(r["suite"], r["task"]): int(r["distinct"]) > 1 for r in read("fixture_coverage")}
    for v in clusters.values():
        assert len({(z["suite"], z["task"]) for z in v}) == 1
    for label, fn in (
        ("all", lambda _: True),
        ("static_varies", lambda z: changed[z["suite"], z["task"]]),
        ("static_control", lambda z: not changed[z["suite"], z["task"]]),
        ("pure_camera", lambda z: z["category"] == "camera"),
        ("other", lambda z: z["category"] != "camera"),
    ):
        for bucket in ("no_standard", "standard_available"):
            rows = [z for z in r if fn(z) and (int(z["k"]) == 0) == (bucket == "no_standard")]
            if not rows:
                continue
            n = col(rows, "n")
            x = grouped(
                rows,
                [r["episode"] for r in rows],
                {k: col(rows, k) / n for k in ("tp", "tn", "ap", "an", "sp", "sn", "contrast", "augfm_contrast")},
                n,
            )
            print(
                "EXPOSURE",
                label,
                bucket,
                int(n.sum()),
                len({z["episode"] for z in rows}),
                "clean teacher %",
                ci(x["tn"] / x["tp"] - 1, 100),
                "clean student %",
                ci(x["sn"] / x["sp"] - 1, 100),
                "clean AugFM %",
                ci(x["an"] / x["ap"] - 1, 100),
                "perturbed SD vs AugFM %",
                ci(x["tp"] / x["ap"] - 1, 100),
                "disagreement SD vs FM %",
                ci(x["contrast"] / x["augfm_contrast"] - 1, 100),
            )


def exposure_trend():
    """Prefix of the same cache sample, shared by all three EMA teacher checkpoints."""
    source = read("exposure_trend")
    assert col(source, "count").sum() == 2048
    assert len(source) == len({q["episode"] for q in source})
    with (HERE.parent / "2026-12-17-online-sg-probe" / "timeline.csv").open(encoding="utf-8", newline="") as fp:
        baseline = list(csv.DictReader(fp))
    for row in baseline:
        for tag, old in (("s", "sp"), ("p", "tp"), ("n", "tn")):
            value = col(source, tag + row["step_k"]).sum() / int(row["rows"])
            assert np.isclose(value, float(row[old]), atol=1e-11, rtol=1e-8)
    for name, keep in (("all", lambda k: True), ("k=0", lambda k: k == 0), ("k>0", lambda k: k > 0)):
        r = [z for z in source if keep(int(z["k"]))]
        w = col(r, "count")
        stats = grouped(
            r,
            [z["episode"] for z in r],
            {key: col(r, key) / w for key in ("p10", "n10", "p20", "n20", "p30", "n30", "s10", "s20", "s30")},
            w,
        )
        print(
            "K trend",
            name,
            len(r),
            int(w.sum()),
            *(ci(stats["n" + step] / stats["p" + step] - 1, 100) for step in ("10", "20", "30")),
        )
        for step in ("10", "20", "30"):
            s, p, n = (stats[tag + step] for tag in ("s", "p", "n"))
            print(
                name,
                step,
                "sp tp tn",
                *(round(v[0], 7) for v in (s, p, n)),
                "T(n) vs S(p) %",
                ci(n / s - 1, 100),
                "T(n)-T(p)",
                ci(n - p),
            )
    for k in range(5):
        r = [z for z in source if int(z["k"]) == k]
        print(
            k,
            len(r),
            *[round((col(r, "n" + s).sum() / col(r, "p" + s).sum() - 1) * 100, 2) for s in ("10", "20", "30")],
        )


def pair_sources():
    """Numerical sequence matches obtained independently of the image stream."""
    rows = read("pair_sources")
    assert len(rows) == 40
    assert {z["task"] for z in rows} == {z["task"] for z in read("development")}

    def total(k):
        return int(col(rows, k).sum())

    assert total("train") == 1488
    assert total("excluded") == 512
    assert total("train_frames") == 236713
    assert np.array_equal(col(rows, "excluded"), col(rows, "length_only") + col(rows, "residual"))
    assert np.all(col(rows, "train") + col(rows, "excluded") == 50)
    assert np.array_equal(sum(col(rows, f"sign_{a}{b}") for a in (0, 1) for b in (0, 1)), col(rows, "train_frames"))
    assert total("different_grip_sign") == total("sign_01") + total("sign_10")
    assert total("different_grip_sign") == total("train_frames")
    assert total("different_motion_rows") == 0
    for k in (
        "train",
        "train_frames",
        "train_terminal",
        "excluded",
        "excluded_frames",
        "excluded_terminal",
        "length_only",
        "residual",
        "val_residual",
        "different_motion_rows",
        "large_motion_rows",
        "different_grip_rows",
        "different_grip_sign",
    ):
        print("SOURCE", k, total(k))
    n = total("train_frames")
    print(
        "Motion absolute mean/max, vs paired numeric file",
        col(rows, "motion_abs_sum").sum() / (6 * n),
        col(rows, "motion_max").max(),
    )
    print(
        "Repetition in 10-step commands, fraction of start frames / targets",
        total("train") * 9 / n,
        total("train") * 45 / (n * 10),
    )
    print(
        "Mean length (equal task), kept/excluded/drawn",
        *(
            np.mean(col(rows, k + "_frames") / d)
            for k, d in [("train", col(rows, "train")), ("excluded", col(rows, "excluded")), ("val", 3)]
        ),
    )


def camera_metrics(model, r, groups, *, cached=False):
    if cached:
        # The letter o refers to offline camera-only perturbation.
        def name(view, use):
            return ("c" if view == "n" else "o") + "_" + use + "_mse6"
    else:

        def name(view, use):
            return "m_" + view + ("_" + use if use != "both" else "")

    fields = {}
    for cam in ("both", "front", "wrist"):
        for v in ("n", "p"):
            fields[v + cam] = col(r, name(v, cam))
        fields["d" + cam] = col(r, cam + "_change" if cached else "change_" + cam)
        fields["g" + cam] = col(r, "c_" + cam + "_grip_err" if cached else "g_n" + ("" if cam == "both" else "_" + cam))
    if not cached:
        for field in ("m_lag_front", "m_lag_wrist", "diff_lag_front", "diff_lag_wrist"):
            fields[field] = col(r, field)
    assert np.all(fields["dwrist"] == 0)
    assert np.array_equal(fields["nwrist"], fields["pwrist"])
    x = grouped(r, groups, fields, col(r, "n") if cached else None)
    print("CACHE" if cached else "DEV", model, "first draw motion MSE, grip error (%)")
    for cam in ("both", "front", "wrist"):
        print(
            cam,
            "nominal",
            ci(x["n" + cam]),
            "shift",
            ci(x["p" + cam]),
            "grip nominal",
            ci(x["g" + cam], 100),
            "movement due to view",
            ci(x["d" + cam]),
        )
    penalty_both = x["pboth"] - x["nboth"]
    penalty_front = x["pfront"] - x["nfront"]
    print(
        "shift penalty both / front / difference", ci(penalty_both), ci(penalty_front), ci(penalty_front - penalty_both)
    )
    print("view MSE ratio front/both", ci(x["dfront"] / x["dboth"]))
    for mode in ("both", "front"):
        print("switch to nominal, motion error (%)", mode, ci(x["n" + mode] / x["p" + mode] - 1, 100))
    print(
        "switch to nominal, difference in relative changes, pp",
        ci(x["nfront"] / x["pfront"] - x["nboth"] / x["pboth"], 100),
    )
    if not cached:
        for cam in ("front", "wrist"):
            print(
                "lag",
                cam,
                "MSE",
                ci(x["m_lag_" + cam]),
                "excess",
                ci(x["m_lag_" + cam] - x["nboth"]),
                "prediction change",
                ci(x["diff_lag_" + cam]),
            )
        print("extra cost of delaying wrist vs front", ci(x["m_lag_wrist"] - x["m_lag_front"]))
    return x


def cameras():
    for model, r in by(read("cache_camera"), "model").items():
        assert len(r) == 221
        assert col(r, "n").sum() == 270
        camera_metrics(model, r, [z["episode"] for z in r], cached=True)
    t = task_ids()
    return {model: camera_metrics(model, table("development_cameras", model), t) for model in MODELS}


def teacher():
    group = task_ids()
    full = {}
    for model in ("sd10", "sd20", "sd30", "fm30"):
        s = table("development_error", model + "_student")
        t = table("development_error", model + "_ema")
        terms = table("development_signal", model)
        for metric in ("v", "a"):
            data = {key + view: col(r, metric + "_" + view) for r, key in [(s, "s"), (t, "t")] for view in "pn"}
            for key in ("same", "total", "dot"):
                data[key] = col(terms, metric + "_" + key)
            data["change"] = col(t, metric + "_change")
            assert np.allclose(2 * data["dot"], data["total"] + data["same"] - data["change"], atol=1e-10)
            x = grouped(s, group, data)
            full[model, metric] = x
            print("DEV", model, metric, "S(p), T(p), T(n), S(n)", *(f"{x[k][0]:.7g}" for k in ("sp", "tp", "tn", "sn")))
            print(
                "relative error (%) EMA / nominal teacher input / nominal student input",
                ci(x["tp"] / x["sp"] - 1, 100),
                ci(x["tn"] / x["tp"] - 1, 100),
                ci(x["sn"] / x["sp"] - 1, 100),
            )
            print("same-input projection (%)", ci(x["dot"] / x["total"], 100))
    for metric in ("v", "a"):
        sd, fm = full["sd30", metric], full["fm30", metric]
        for k in ("sp", "tp", "tn", "change"):
            print("DEV SD vs AugFM (%)", metric, k, ci(sd[k] / fm[k] - 1, 100))
    return full


def sample_replay():
    rank = read("sampler_replay")
    assert len(rank) == 9
    assert rank[-1]["rank"] == "all"
    for measure in ("draws", "unchanged", "sensor_only", "wrist_expected", "paraphrase_selected"):
        v = col(rank, measure)
        assert np.isclose(v[:-1].sum(), v[-1])
    n = float(rank[-1]["draws"])
    assert n == 7_680_000
    print("REPLAY frequency standard extrinsics / sensor-only / rewritten")
    for measure in ("unchanged", "sensor_only", "paraphrase_selected"):
        print(measure, float(rank[-1][measure]) / n)
    h = read("sampler_hist")
    for label in ("pairs", "base", "no_pose", "sensor"):
        k, w = col(h, "draws"), col(h, label)
        assert w.sum() == 236_713 * (4 if label == "pairs" else 1)
        target = {"pairs": "draws", "base": "draws", "no_pose": "unchanged", "sensor": "sensor_only"}[label]
        assert np.dot(k, w) == float(rank[-1][target])
        print(
            label,
            "never",
            w[k == 0].item(),
            "covered",
            np.average(k > 0, weights=w),
            "expected covered without online transforms",
            np.average(1 - 0.6**k, weights=w),
        )


def diagnostics():
    path = HERE.with_name("2026-12-17-online-sg-probe") / "training_diagnostics.csv"
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["step"] for r in rows] == ["2001", "4000"]
    for r in rows:
        weight, sp, tp, tn, fm, sd, ratio, cos = (
            float(r[key])
            for key in (
                "weight",
                "sp",
                "tp",
                "tn",
                "grad_norm_fm",
                "grad_norm_sd_unweighted",
                "weighted_ratio",
                "cosine",
            )
        )
        assert np.isclose(weight * sd / fm, ratio)
        print("LOG", r["step"], "weight", weight, "S(p) T(p) T(n)", sp, tp, tn)
        print(
            "error change % by EMA / view, gradient % actual / at .07, cos",
            *[
                round(v, 6)
                for v in (100 * (tp / sp - 1), 100 * (tn / tp - 1), 100 * ratio, 100 * WEIGHT * sd / fm, cos)
            ],
        )
    print("Teacher fraction on real dimensions")
    for weight in (0.07, 0.15, 0.30):
        r = weight * 32 / 7
        print(weight, "fraction", r / (1 + r), "coefficient", 1 + r)


def gram(row):
    """Validate paired inner products and recover alignment and direction changes."""
    f, s, fs, v, fv, sv = (float(row[k]) for k in ("ff", "ss", "fs", "vv", "fv", "sv"))
    matrix = np.array([[f, fs, fv], [fs, s, sv], [fv, sv, v]])
    assert np.linalg.eigvalsh(matrix).min() > 0
    same = s + v - 2 * sv
    assert same > 0
    ratio = WEIGHT * np.sqrt(s / f)
    cos = fs / np.sqrt(f * s)
    summary = {
        "ratio": ratio,
        "cos": cos,
        "view_ratio": WEIGHT * np.sqrt(v / f),
        "view_cos": fv / np.sqrt(f * v),
        "lag_proj": 1 - sv / s,
    }
    for key, val in summary.items():
        assert np.isclose(val, float(row[key]), rtol=1e-8, atol=1e-11), (row, key)
    summary.update(
        same_cos=(fs - fv) / np.sqrt(f * same),
        same_ratio=WEIGHT * np.sqrt(same / f),
        same_vs_sd=(s - sv) / np.sqrt(s * same),
        fm_energy=float(row["fm_energy"]),
        sd_energy=float(row["sd_energy"]),
    )
    # Compare FM + w SD with FM alone and with FM + w (SD - view) on the *same* batch.
    for w in (WEIGHT, 0.15, 0.30):
        total = f + 2 * w * fs + w * w * s
        alternate = f + 2 * w * (fs - fv) + w * w * same
        shared = total - w * fv - w * w * sv

        def angle(x):
            assert abs(x) < 1 + 1e-8
            return np.rad2deg(np.arccos(np.clip(x, -1, 1)))

        summary[f"from_FM_{w}"] = angle((f + w * fs) / np.sqrt(f * total))
        summary[f"from_same_{w}"] = angle(shared / np.sqrt(total * alternate))
    if int(row["n"]) == 256:
        r, rs, rv = (float(row[k]) for k in ("rr", "rs", "rv"))
        assert np.linalg.eigvalsh([[r, rs, rv], [rs, s, sv], [rv, sv, v]]).min() > 0
        summary.update(
            real_cos=rs / np.sqrt(r * s),
            real_view_cos=rv / np.sqrt(r * v),
            real_ratio=WEIGHT * (32 / 7) * np.sqrt(s / r),
            real_projection=WEIGHT * (32 / 7) * rs / r,
            real_view_projection=WEIGHT * (32 / 7) * rv / r,
            orthogonal_to_real=np.sqrt(1 - rs**2 / (s * r)),
        )
    assert np.isfinite(list(summary.values())).all()
    return matrix, summary


def gradients():
    rows = read("gradient_gram")
    blocks = defaultdict(dict)
    digests = defaultdict(set)
    for row in rows:
        step, n, start = (int(row[k]) for k in ("step", "n", "start"))
        key = (step, n, start)
        group = row["group"]
        assert group not in blocks[key]
        blocks[key][group] = gram(row)
        digests[n, start].add(row["sha"])
    assert set(blocks) == {
        (step, n, offset)
        for step in (10_000, 20_000, 30_000)
        for n, offsets in [(32, (0, 32, 64, 96)), (256, (0, 256))]
        for offset in offsets
    }
    assert all(len(x) == 1 for x in digests.values())
    stats = defaultdict(list)
    for (step, n, _start), values in sorted(blocks.items()):
        assert set(values) == set(GROUPS)
        total = values["total"][0]
        assert np.allclose(total, sum(values[g][0] for g in GROUPS[:-1]), rtol=1e-8, atol=1e-13)
        for group, (m, summary) in values.items():
            assert np.allclose(
                [m[0, 0] / total[0, 0], m[1, 1] / total[1, 1]], [summary["fm_energy"], summary["sd_energy"]]
            )
            stats[step, n, group].append(summary)
    print("GRADIENT median [min,max] across batches. 32-row blocks overlap the first 256.")
    for size in (256, 32):
        for group in GROUPS:
            group_rows = [z for step in (10_000, 20_000, 30_000) for z in stats[step, size, group]]
            print(size, group)
            for key in group_rows[0]:
                y = col(group_rows, key)
                print(f"  {key} {np.median(y):.5f} [{y.min():.5f}, {y.max():.5f}]")
            for step in (10_000, 20_000, 30_000):
                x = stats[step, size, group]
                print(
                    " ",
                    step,
                    "ratio,cos,view_ratio,view_cos,same_proj,same_ratio,same_cos,same_vs_sd",
                    *[
                        tuple(
                            round(z[k], 5)
                            for k in (
                                "ratio",
                                "cos",
                                "view_ratio",
                                "view_cos",
                                "lag_proj",
                                "same_ratio",
                                "same_cos",
                                "same_vs_sd",
                            )
                        )
                        for z in x
                    ],
                )
    print("Max mean numerical MSE across blocks", col(rows, "numerical_mse").max())


def identity():
    rows = read("identity")
    matches = by(rows, "frozen")
    frozen, active = matches["1"], matches["0"]
    assert len(frozen) == 7
    assert len(active) == 5
    assert all(r[m] == r["base"] for m in MODELS for r in frozen)
    assert all(len({r[m] for m in (*MODELS, "base", "release_libero")}) == 6 for r in active)
    print(
        "Frozen tensor slices matching base",
        len(frozen),
        "different from release_libero",
        sum(r["release_libero"] != r["base"] for r in frozen),
    )


def timing():
    # Source observation index minus rendered state index. A negative sign means
    # obs[j-1] matches images rendered from state[j].
    joints = by(read("joints"), "source")
    pixels = by(read("pixels"), "source")
    for source, n in (("train", 40), ("development", 120)):
        j, p = joints[source], pixels[source]
        assert len(j) == n
        assert len(p) == 2 * n
        assert np.all(col(j, "next") == col(j, "transitions"))
        print(
            "CLOCK",
            source,
            "transitions, same index, next state",
            *(int(col(j, k).sum()) for k in ("transitions", "same", "next")),
        )
        for cam, r in by(p, "camera").items():
            assert len(r) == n
            for x in r:
                best = min(range(-2, 3), key=lambda k: float(x[f"mae_{k}"]))
                assert best == int(x["best"])
            print(
                cam,
                "temporal matches",
                dict(Counter(x["best"] for x in r)),
                "median MAE at -2 to +2",
                *[round(np.median(col(r, f"mae_{i}")), 3) for i in range(-2, 3)],
            )
    r = read("dynamics")
    assert len(r) == 120
    for field in ("qpos", "qvel"):
        for x in r:
            assert int(x[field + "_best"]) == min((-1, 0, 1), key=lambda i: float(x[f"{field}_{i}"]))
        print(
            field,
            dict(Counter(x[field + "_best"] for x in r)),
            "median L2 at -1/0/+1",
            *[np.median(col(r, f"{field}_{i}")) for i in (-1, 0, 1)],
        )


def closed():
    rows = read("closed_camera")
    expected = {(m, c, v) for m in MODELS for c in ("both", "front", "wrist") for v in ("c", "o")}
    units = by(rows, "uid")
    assert len(units) == 4
    assert len(rows) == 96
    assert len({r["task"] for r in rows}) == 4
    assert {r["suite"] for r in rows} == {"libero_10", "libero_goal", "libero_object", "libero_spatial"}
    keys = {}
    for uid, group in units.items():
        assert {(r["model"], r["mode"], r["view"]) for r in group} == expected
        for k in ("task", "init", "start", "state_check", "first_noise", "noise_check"):
            assert len({r[k] for r in group}) == 1
        for r in group:
            assert int(r["success"]) == float(r["reward"])
            keys[uid, r["model"], r["mode"], r["view"]] = r
        for model in MODELS:
            ref, check = [keys[uid, model, "wrist", v] for v in ("c", "o")]
            for k in ("success", "steps", "final", "action_trace", "wrist_trace"):
                assert ref[k] == check[k]
            assert float(check["vs_clean"]) == 0
    for model in MODELS:
        print("CLOSED", model, "paired rollout counts. Each paired view uses the same 4 starts.")
        for mode in ("both", "front", "wrist"):
            clean, shift = [[keys[uid, model, mode, v] for uid in units] for v in ("c", "o")]
            c, p = [col(r, "success") for r in (clean, shift)]
            print(
                mode,
                "nominal and shift",
                int(c.sum()),
                int(p.sum()),
                "gained and lost",
                int((p > c).sum()),
                int((p < c).sum()),
                "first 5 shift motion MSE",
                np.mean(col(shift, "vs_clean")),
            )
        for v in ("c", "o"):
            both, front, wrist = [
                [int(keys[uid, model, k, v]["success"]) for uid in units] for k in ("both", "front", "wrist")
            ]
            print(v, "both minus wrist", sum(both) - sum(wrist), "both minus front", sum(both) - sum(front))
    replay = read("standard_replay")
    assert len(replay) == 16
    for row in replay:
        orig = keys[row["uid"], row["model"], row["mode"], row["view"]]
        for k in ("start", "steps", "success", "final"):
            assert orig[k] == row[k]
        assert row["goal"] == orig["success"]
        assert row["same_time"] == row["same_state"] == row["same_result"] == "1"
        assert float(row["reward"]) == float(orig["reward"])
    print("Unaccelerated physics replays", len(replay), "matched")


def fixture_replay():
    """How much of the cache can a single fixed pose represent? Check both camera streams."""
    data = read("fixture_coverage")
    src = {(r["suite"], r["task"]): r for r in read("pair_sources")}
    assert len(data) == len(src) == 40
    task = {(r["suite"], r["task"]): r for r in data}
    assert set(task) == set(src)
    for key, cfg in task.items():
        assert cfg["train"] == src[key]["train"]
        assert cfg["frames"] == src[key]["train_frames"]
        assert int(cfg["fixtures"]) == len(cfg["fixture_keys"].split())
        assert int(cfg["goal_direct"]) == int(bool(cfg["goal_mentions"]))
        assert int(cfg["max_shared"]) <= int(cfg["train"])
        assert int(cfg["max_shared_frames"]) <= int(cfg["frames"])
    varying = [r for r in data if int(r["distinct"]) > 1]
    for name, rows in [
        ("all", data),
        *by(data, "suite").items(),
        ("changed", varying),
        ("named in goal", [r for r in data if int(r["goal_direct"])]),
    ]:
        print(
            "FIXTURE",
            name,
            "tasks / nonconstant",
            len(rows),
            int(np.sum(col(rows, "distinct") > 1)),
            "training episodes / frames",
            int(col(rows, "train").sum()),
            int(col(rows, "frames").sum()),
            "missing exact XML, lower bounds episodes / frames",
            int((col(rows, "train") - col(rows, "max_shared")).sum()),
            int((col(rows, "frames") - col(rows, "max_shared_frames")).sum()),
            "median center displacement / max",
            np.median(col(rows, "median_mm")),
            col(rows, "max_mm").max(),
        )
    assert sum(int(r["frames"]) for r in data) == 236713
    assert sum(int(r["train"]) for r in data) == 1488
    print(
        "FIXTURE same seed, different placements across resets",
        [
            (r["task"], r["first_mm"], r["reset_mm"])
            for r in data
            if float(r["reset_mm"]) > 1e-6 or float(r["reset_deg"]) > 1e-4
        ],
    )
    print("Max repeat camera MAE", col(data, "repeat_max_mae").max())
    assert col(data, "repeat_max_mae").max() < 0.1
    rows = read("fixture_replay")
    assert len(rows) == 80
    for source, group in by(rows, "source").items():
        assert {(r["suite"], r["task"]) for r in group} == set(task)
        assert int(col(group, "n").sum()) == 160
        print(
            "FIXTURE",
            source,
            "native repeat exact / XML repeat exact",
            col(group, "native_repeat_exact").sum(),
            col(group, "xml_repeat_exact").sum(),
        )
        for changed in (False, True):
            part = [r for r in group if (int(task[r["suite"], r["task"]]["distinct"]) > 1) == changed]
            print(
                "FIXTURE",
                source,
                "varying",
                changed,
                "tasks",
                len(part),
                "xml / native exact",
                col(part, "xml_repeat_exact").sum(),
                col(part, "native_repeat_exact").sum(),
            )
            for field in ("sensor_front", "sensor_wrist", "repeat_mae"):
                a, b, c = [col(part, k + "_" + field) for k in ("native", "xml", "other")]
                print(
                    " ",
                    field,
                    "native / xml / swap",
                    a.mean(),
                    b.mean(),
                    c.mean(),
                    "xml better vs native / swap / both",
                    int((b < a).sum()),
                    int((b < c).sum()),
                    int(((b < a) & (b < c)).sum()),
                )
    return task


def fixture_subsets():
    """Explore whether the direction persists on the tasks without variable fixtures."""
    change = {r["suite"] + "/" + r["task"]: int(r["distinct"]) > 1 for r in read("fixture_coverage")}
    tasks = np.array(task_ids())
    for name, included in (
        ("affected", {k for k, v in change.items() if v}),
        ("no_variable_fixtures", {k for k, v in change.items() if not v}),
        ("object_only", {k for k in change if k.startswith("libero_object/")}),
    ):
        select = np.isin(tasks, list(included))
        ids = tasks[select]
        assert len(ids) == 3 * len(included)
        regular = [r for r in read("standard_tasks") if r["suite"] + "/" + r["task"] in included]
        print(
            "FIXTURE SUBGROUP",
            name,
            len(included),
            "standard",
            col(regular, "augfm").sum(),
            col(regular, "nosd").sum(),
            col(regular, "n").sum(),
        )
        data = {}
        for model in MODELS:
            r = table("development_error", model)
            t = table("development_cameras", model)
            for k in ("a_p", "a_n", "a_change", "v_n", "v_p"):
                data[model, k] = col(r, k)[select]
            for k in ("m_p", "m_n", "m_p_front", "m_n_front", "m_n_wrist", "m_lag_wrist", "m_lag_front"):
                data[model, k] = col(t, k)[select]
        x = grouped(ids, ids, data)
        for model in MODELS:
            print(
                "subset",
                model,
                "wrist masked / external masked ratios",
                ci(x[model, "m_n_front"] / x[model, "m_n"]),
                ci(x[model, "m_n_wrist"] / x[model, "m_n"]),
            )
        k = "sd30_ema"
        print(
            "subset T(n) vs T(p) both and scene only percent first draw, difference in pp",
            ci(x[k, "m_n"] / x[k, "m_p"] - 1, 100),
            ci(x[k, "m_n_front"] / x[k, "m_p_front"] - 1, 100),
            ci(x[k, "m_n_front"] / x[k, "m_p_front"] - x[k, "m_n"] / x[k, "m_p"], 100),
        )
        print(
            "subset T(n) vs T(p), S and T(p) movement, 2 draws, velocity percent",
            ci(x[k, "a_n"] / x[k, "a_p"] - 1, 100),
            ci(x[k, "a_p"] / x["sd30_student", "a_p"] - 1, 100),
            ci(x[k, "v_n"] / x[k, "v_p"] - 1, 100),
        )
        print(
            "subset SD relative FM motion, disagreement",
            ci(x[k, "a_p"] / x["fm30_ema", "a_p"] - 1, 100),
            ci(x[k, "a_change"] / x["fm30_ema", "a_change"] - 1, 100),
        )


def fixture_images():
    data = read("fixture_images")
    reference = {(r["suite"], r["task"]): r for r in read("fixture_coverage")}
    train = {(r["suite"], r["task"]): r["demo"] for r in read("fixture_replay") if r["source"] == "train"}
    assert len(data) == len(reference) == len(train) == 40
    assert {(r["suite"], r["task"]) for r in data} == set(reference)
    for r in data:
        key = r["suite"], r["task"]
        assert len({r["demo0"], r["demo1"], train[key]}) == 3
        assert reference[key]["qmark"] == r["fixture_digest"]
    for prefix in ("hdf5", "cache"):
        part = [r for r in data if int(r[prefix + "_pixels"]) > 0]
        n = col(part, prefix + "_pixels")
        print(
            "FIXTURE IMAGES",
            prefix,
            "n tasks, pixels, unchanged fraction",
            len(part),
            n.sum(),
            col(part, prefix + "_unchanged").sum() / n.sum(),
        )
        for field in ("expected", "control", "observed"):
            y = col(part, prefix + "_" + field)
            print(" ", field, "task mean/median, pooled", y.mean(), np.median(y), np.average(y, weights=n))
        print(
            " ",
            prefix,
            "below 1 MAE",
            int((col(part, prefix + "_observed") < 1).sum()),
            "above 10",
            int((col(part, prefix + "_observed") > 10).sum()),
        )
    return data


def format_control():
    rows = read("format_control")
    assert len(rows) == 160
    assert set(by(rows, "model")) == {"sd30_ema", "fm30_ema"}
    keys = ["v_jpeg", "v_live", "a_jpeg", "a_live", "g_jpeg", "g_live", "motion_power", "format_delta"]
    extra = ["xml_jpeg", "xml_live", "stored"]
    keys.extend(f"{m}_{k}" for k in extra for m in ("v", "a", "g"))
    keys.extend(k + "_delta" for k in ("xml_format", "fixture_live", "fixture_jpeg", "vs_real", "xml_vs_real"))
    tasks = {(r["suite"], r["task"]): int(r["distinct"]) > 1 for r in read("fixture_coverage")}
    hashes = set()
    for model, r in by(rows, "model").items():
        m = {}
        for src, g in by(r, "source").items():
            g = sorted(g, key=lambda z: (z["suite"], z["task"]))
            ids = [z["suite"] + "/" + z["task"] for z in g]
            assert len(g) == len(set(ids)) == 40
            hashes.add(tuple((uid, z["input_hash"]) for uid, z in zip(ids, g, strict=True)))
            x = grouped(g, ids, {k: col(g, k) for k in keys})
            m[src] = x
            print("FORMAT", model, src, "motion power", x["motion_power"][0])
            for metric in ("v", "a", "g"):
                print(
                    metric,
                    "cached / live / difference",
                    ci(x[metric + "_jpeg"]),
                    ci(x[metric + "_live"]),
                    ci(x[metric + "_live"] - x[metric + "_jpeg"]),
                )
            print("change in predicted motion MSE", ci(x["format_delta"]))
            print(
                "co-rendered XML jpeg and live, original input, format effect in XML",
                ci(x["a_xml_jpeg"]),
                ci(x["a_xml_live"]),
                ci(x["a_stored"]),
                ci(x["a_xml_live"] - x["a_xml_jpeg"]),
            )
            changed = [z for z in g if tasks[z["suite"], z["task"]]]
            y = grouped(changed, np.arange(len(changed)), {k: col(changed, k) for k in keys})
            print(
                "varying fixtures",
                len(changed),
                "native / XML / actual on original format",
                *[
                    ci(y["a_" + k])
                    for k in (("jpeg", "xml_jpeg", "stored") if src == "train" else ("live", "xml_live", "stored"))
                ],
            )
            print(
                "XML - native action error (live)",
                ci(y["a_xml_live"] - y["a_live"]),
                "XML - original",
                ci(y["a_" + ("xml_jpeg" if src == "train" else "xml_live")] - y["a_stored"]),
            )
            print("fixture delta (live)", ci(y["fixture_live_delta"]), "format delta", ci(y["format_delta"]))
            unchanged = [z for z in g if not tasks[z["suite"], z["task"]]]
            print("non-varying fixtures", len(unchanged), "max live delta", col(unchanged, "fixture_live_delta").max())
            if src == "train":
                for k in ("jpeg", "live"):
                    print("repeat", k, col(g, k + "_replay_exact").sum(), col(g, k + "_replay_mae").mean())
        for k in ("v_live", "a_live", "g_live", "a_jpeg", "a_xml_live", "a_xml_jpeg", "a_stored", "motion_power"):
            print("development - train", k, ci(m["development"][k] - m["train"][k]))
    assert len(hashes) == 1


def contribution(full):
    """Quantify changes in predictions separately from changes in their quality."""
    for name in ("sd10", "sd20", "sd30", "fm30"):
        s = table("development_error", name + "_student")
        t = table("development_error", name + "_ema")
        y = grouped(t, task_ids(), {k + v: col(r, "g_" + v) for k, r in (("s", s), ("t", t)) for v in "pn"})
        print(
            name,
            "grip % S(p), T(p), T(n)",
            *[ci(y[k], 100) for k in ("sp", "tp", "tn")],
            "clean change in pp",
            ci(y["tn"] - y["tp"], 100),
        )
        for m in ("v", "a"):
            x = full[name, m]
            # g_v = T(p)-T(n), g_u = S(p)-u (Euclidean coordinates before multiplication by J^T).
            cos = (x["total"] - x["same"] + x["tp"] - x["tn"]) / (2 * np.sqrt(x["change"] * x["sp"]))
            assert np.max(abs(cos)) <= 1.000001
            print(name, m, "same / view MSE", ci(x["same"]), ci(x["change"]), "cos(view, supervised residual)", ci(cos))
            # Each task contributes three equally weighted episodes.
            errors = col(t, m + "_n") - col(t, m + "_p")
            _, labels = np.unique(task_ids(), return_inverse=True)
            task_totals = np.bincount(labels, errors)
            print("T(n) better at task level", int((task_totals < 0).sum()))
    for m in ("v", "a"):
        for k, role in (("student", "s"), ("ema", "t")):
            # Identical noise across both views. Pair MSE = center MSE + disagreement / 4.
            metrics = {}
            for name in ("sd30", "fm30"):
                r = table("development_error", name + "_" + k)
                x = grouped(
                    r,
                    task_ids(),
                    {
                        "change": col(r, m + "_change"),
                        "center": (col(r, m + "_p") + col(r, m + "_n")) / 2 - col(r, m + "_change") / 4,
                    },
                )
                metrics[name] = x
            for what in ("change", "center"):
                print("SD vs AugFM", m, role, what, ci(metrics["sd30"][what] / metrics["fm30"][what] - 1, 100))


def retime():
    """Self-normalized diagnostic using the *same* frozen outputs under a different time density."""
    groups = by(read("time_weights"), "source")
    for name, (n, clusters) in {"cache": (3072, 715), "development": (480, 40)}.items():
        rows = groups[name]
        assert len(rows) == clusters
        assert col(rows, "n").sum() == n
        ids = [int(r["cluster"]) for r in rows]
        assert ids == list(range(clusters))
        weights = col(rows, "w")
        print("REWEIGHT", name, "row ESS", weights.sum() ** 2 / col(rows, "sqw").sum())
        for prefix in ("", "w"):
            mass = col(rows, "w" if prefix else "n")
            features = {k: col(rows, prefix + k) / mass for k in ("sp", "tp", "tn", "t", "change")}
            x = grouped(rows, ids, features, mass)
            print(
                "mean time",
                x["t"][0],
                "S(p) T(p) T(n)",
                *(x[k][0] for k in ("sp", "tp", "tn")),
                "relative clean %",
                ci(x["tn"] / x["tp"] - 1, 100),
            )


def benchmark():
    rows = read("standard_tasks")
    assert len(rows) == 40
    assert np.all(col(rows, "n") == 50)
    assert len({r["task"] for r in rows}) == 40
    sd, fm = col(rows, "nosd"), col(rows, "augfm")
    assert np.array_equal(sd - fm, col(rows, "net"))
    assert (sd.sum(), fm.sum()) == (1937, 1927)
    x = grouped(rows, np.arange(40), {"difference": sd - fm})
    print(
        "LIBERO 40 tasks. SD wins/ties/losses",
        sum(sd > fm),
        sum(sd == fm),
        sum(sd < fm),
        "SD/FM perfect",
        sum(sd == 50),
        sum(fm == 50),
        "delta pp",
        ci(x["difference"], 2),
    )
    print("SD gains top three and remainder", np.sort(sd - fm)[-3:], np.sort(sd - fm)[:-3].sum())


def physical_prefix():
    """End-effector distances after applying the actual 5-step prefix, in mm."""
    z = read("prefix")
    ref = read("development")
    assert len(z) == len(ref) == 120
    for m, r in zip(z, ref, strict=True):
        for k in ("episode", "suite", "task", "demo", "family"):
            assert m[k] == r[k]
        assert m["index"] in r["frames"].split()
        assert m["input_mark"] != m["shift_mark"]
    for k in ("noise", "state"):
        assert len({r[k] for r in z}) == 120
    keys = [
        "moved",
        "demo_error",
        *(
            k + "_" + metric
            for k in ("sd", "fm")
            for metric in ("n", "p", "n_vs_demo", "p_vs_demo", "drift", "command_delta")
        ),
    ]
    x = grouped(z, task_ids(), {k: col(z, k) for k in keys})
    initial = col(z, "initial")
    assert set(initial).issubset({0, 1})
    assert np.all((col(z, "early") >= 0) & (col(z, "early") <= 5))
    print(
        "PREFIX",
        len(z),
        "starts. Predicate holds on entry",
        int(initial.sum()),
        "action sequences reaching predicate within first 4 steps",
        int(col(z, "early").sum()),
    )
    print("Demonstration movement / cold-start replay distance (mm)", ci(x["moved"]), ci(x["demo_error"]))
    for k in ("drift", "command_delta", "p", "n", "p_vs_demo", "n_vs_demo"):
        a, b = x["fm_" + k], x["sd_" + k]
        print("PREFIX", k, "AugFM", ci(a), "NOSD", ci(b), "diff", ci(b - a), "relative", ci(b / a - 1, 100))
    print("PREFIX change in sensitivity to perturbation", ci((x["sd_p"] - x["sd_n"]) - (x["fm_p"] - x["fm_n"])))
    # Secondary sensitivity check. Keep the original 120 starts as the primary sample.
    subset = [r for r in z if int(r["initial"]) == 0]
    ids = [r["suite"] + "/" + r["task"] for r in subset]
    m = grouped(subset, ids, {k: col(subset, k) for k in keys})
    print("PREFIX excluding initial successes, states / tasks", len(subset), len(set(ids)))
    for k in ("drift", "p", "n"):
        a, b = m["fm_" + k], m["sd_" + k]
        print("PREFIX without initial successes", k, "AugFM", ci(a), "NOSD", ci(b), "diff", ci(b - a))


def prefix_repeat():
    """Same 120 starts with the second saved noise draw. Keep the two measurements paired."""
    a, b = read("prefix"), read("prefix_alt")
    assert len(a) == len(b) == 120
    fixed = {(r["suite"], r["task"]): r for r in read("fixture_images")}
    stable = np.array([int(fixed[r["suite"], r["task"]]["fixtures"]) == 0 for r in a])
    assert stable.sum() == 45
    print(
        "PREFIX updated after fixture audit",
        int(120 - col(a, "first_retained").sum()),
        "median source error",
        np.median(col(a, "demo_error")),
    )
    for x, y in zip(a, b, strict=True):
        assert x["qmark"] == fixed[x["suite"], x["task"]]["fixture_digest"]
        if int(x["first_retained"]):
            assert x["first_qmark"] == x["qmark"]
        for key in (
            "episode",
            "suite",
            "task",
            "demo",
            "index",
            "family",
            "state",
            "shift_mark",
            "input_mark",
            "qmark",
            "first_qmark",
            "first_retained",
            "initial",
            "moved",
            "demo_error",
        ):
            assert x[key] == y[key]
    assert len({r["noise"] for r in a + b}) == 240
    values = {
        k + "_" + v: col(z, k)
        for k in ("fm_drift", "sd_drift", "fm_p", "sd_p", "fm_n", "sd_n", "fm_p_vs_demo", "sd_p_vs_demo")
        for v, z in (("a", a), ("b", b))
    }
    print("PREFIX repeat, early predicate counts", col(b, "early").sum())
    for name, idx in (
        ("all", np.ones(len(a), dtype=bool)),
        ("initially unsolved", col(a, "initial") == 0),
        ("no_variable_fixtures", stable),
        ("with_fixtures", ~stable),
    ):
        ids = np.array(task_ids())[idx]
        x = grouped(ids, ids, {k: v[idx] for k, v in values.items()})
        for metric in ("drift", "p", "n", "p_vs_demo"):
            for use in ("b", "ab"):
                fm, sd = [np.mean([x[arm + "_" + metric + "_" + v] for v in use], axis=0) for arm in ("fm", "sd")]
                print(
                    "PREFIX",
                    name,
                    metric,
                    use,
                    "AugFM",
                    ci(fm),
                    "NOSD",
                    ci(sd),
                    "diff",
                    ci(sd - fm),
                    "rel %",
                    ci(sd / fm - 1, 100),
                )


def explore_amplitude():
    """Post-hoc development analysis. Effects pool three families after ranking within family."""
    r = read("development")
    task = task_ids()
    assert all(len(set(task[i : i + 3])) == 1 for i in range(0, len(task), 3))
    fam = np.array([z["family"] for z in r])
    rank = np.zeros(len(r))
    for name in np.unique(fam):
        use = fam == name
        mag = col(r, "magnitude")[use]
        assert len(set(mag)) == 40
        rank[use] = np.argsort(np.argsort(mag)) / 39 - 0.5
    for role in ("student", "ema"):
        measurements = {}
        for model in ("fm", "sd"):
            t = table("development_error", model + "30_" + role)
            measurements[model + "_n"], measurements[model + "_p"] = col(t, "a_n"), col(t, "a_p")
        d = (measurements["sd_p"] - measurements["sd_n"]) - (measurements["fm_p"] - measurements["fm_n"])
        for label, idx in (("small", rank < 0), ("large", rank > 0)):
            x = grouped(np.array(r)[idx], np.array(task)[idx], {k: v[idx] for k, v in measurements.items()})
            paired = (x["sd_p"] - x["sd_n"]) - (x["fm_p"] - x["fm_n"])
            print(
                "EXPLORATORY",
                role,
                label,
                "change relative to AugFM x1000",
                ci(paired, 1000),
                "perturbed MSE SD vs AugFM %",
                ci(x["sd_p"] / x["fm_p"] - 1, 100),
            )

        def center(y):
            by_task = y.reshape(40, 3)
            return by_task - by_task.mean(1, keepdims=True)

        q = center(rank)
        terms = grouped(r[::3], task[::3], {"xy": (q * center(d)).sum(1), "xx": (q * q).sum(1)})
        print("within-task rank slope x1000", ci(terms["xy"] / terms["xx"], 1000))


def amplitude():
    """Confirm on one non-overlapping omitted demo per available task, both deployment checkpoints."""
    original = (HERE / "amplitude_design.json").read_bytes()
    assert hashlib.sha256(original).hexdigest() == "11fe9f62da7d1bd5d6478b3e5c409efecc279429a6fb0282398254c17cdeb493"
    plan = json.loads(original)
    expected = {(r["suite"], r["name"], r["demo"]) for r in plan["cases"]}
    assert plan["seed"] == SEED
    assert len(expected) == 39
    rows = read("amplitude")
    assert len(rows) == 546
    reference = {(r["suite"], r["task"], r["demo"]) for r in read("development")}
    buckets = by(rows, "model")
    assert set(buckets) == {"sd30_ema", "fm30_ema"}
    ordered = {}
    for model, part in buckets.items():
        ordered[model] = sorted(part, key=lambda r: (r["suite"], r["task"], r["condition"]))
    for a, b in zip(*ordered.values(), strict=True):
        assert all(
            a[k] == b[k]
            for k in ("suite", "task", "demo", "frames", "condition", "motion_hash", "input_hash", "pixel_hash")
        )
        assert (a["suite"], a["task"], a["demo"]) not in reference
    assert np.allclose(col(rows, "a"), (col(rows, "a1") + col(rows, "a2")) / 2)
    assert np.max(col(rows, "wrist_max_mae")) < 0.1
    features = {}
    families = ("distance", "orbit", "rotation")
    names = ("n", *(f"{k}_{v}" for k in families for v in ("low", "high")))
    inputs = None
    for model, r in ordered.items():
        mm = model[:2]
        for condition in names:
            group = [z for z in r if z["condition"] == condition]
            assert len(group) == 39
            units = [(z["suite"], z["task"], z["demo"]) for z in group]
            if inputs is None:
                inputs = units
            assert inputs == units
            for k in ("a", "a1", "a2", "v", "g", "change"):
                features[mm, condition, k] = col(group, k)
    assert len({x[1] for x in inputs}) == 39
    assert set(inputs) == expected
    assert list(families) == plan["order"]
    idx = np.arange(len(inputs))
    x = grouped(inputs, idx, features)
    for k in ("a", "a1", "a2", "v", "g", "change"):
        for family in ("all", *families):
            if k != "a" and family != "all":
                continue
            q = families if family == "all" else [family]
            errors = {}
            for model in ("fm", "sd"):
                for level in ("low", "high"):
                    errors[model, level] = np.mean([x[model, label + "_" + level, k] for label in q], axis=0)
                print(
                    "AMPLITUDE",
                    k,
                    model,
                    family,
                    "nominal / low / high",
                    *[f"{y[0]:.7g}" for y in (x[model, "n", k], errors[model, "low"], errors[model, "high"])],
                )
            diff = (errors["sd", "high"] - errors["sd", "low"]) - (errors["fm", "high"] - errors["fm", "low"])
            print("SD minus AugFM on high-minus-low increment", k, family, ci(diff))
            if k == "a":
                print(
                    "High amplitude SD vs AugFM relative motion %",
                    ci(errors["sd", "high"] / errors["fm", "high"] - 1, 100),
                )


def five_track_mean():
    """Use the five PICA-WAM categories. Draw all evaluation units jointly."""
    rows = read("plus_units")
    tracks = ["Light Conditions", "Background Textures", "Sensor Noise", "Objects Layout", "Camera Viewpoints"]
    identifiers = [r["suite"] + "/" + r["start"].zfill(4) for r in rows]
    assert len(set(identifiers)) == 1005
    labels = np.array([r["category"] for r in rows])
    n = col(rows, "n")
    assert n.sum() == 10030
    assert np.all(n > 0)
    assert col(rows, "fm").sum() == 9051
    assert col(rows, "sd").sum() == 8950
    features = {(t, k): col(rows, k) * (labels == t) for t in tracks for k in ("n", "sd", "fm")}
    x = grouped(rows, identifiers, features)
    value = {k: np.mean([x[t, k] / x[t, "n"] for t in tracks], axis=0) for k in ("sd", "fm")}
    print(
        "PLUS five-track mean, AugFM, NOSD, paired pp",
        ci(value["fm"], 100),
        ci(value["sd"], 100),
        ci(value["sd"] - value["fm"], 100),
    )
    for t in tracks:
        print(t, "SD minus AugFM (pp)", ci((x[t, "sd"] - x[t, "fm"]) / x[t, "n"], 100))


def metric_path():
    """Single time versus final sampled controls. Variance estimated from two independent draws."""
    ids = task_ids()
    keys = [
        "v7",
        "v6",
        "vgrip",
        "physical_velocity",
        "teacher_forced",
        "sample1",
        "sample2",
        "motion",
        "noise_variance",
        "mean_policy_residual",
    ]
    for arm in ("sd", "fm"):
        metrics = {}
        for step in (10, 20, 30):
            name = f"{arm}{step}_ema"
            rows = table("metric_path", name)
            ref = table("development_error", name)
            assert np.allclose(col(rows, "v7"), col(ref, "v_p"))
            assert np.allclose(col(rows, "motion"), col(ref, "a_p"))
            assert np.allclose(col(rows, "motion"), (col(rows, "sample1") + col(rows, "sample2")) / 2)
            assert np.allclose(col(rows, "motion"), col(rows, "noise_variance") + col(rows, "mean_policy_residual"))
            assert np.allclose(col(rows, "v7"), sum(col(rows, f"mass{j}") for j in range(4)))
            assert np.all(sum(col(rows, f"n{j}") for j in range(4)) == 4)
            y = {k: col(rows, k) for k in keys}
            y["early_time"] = col(rows, "mass0") + col(rows, "mass1")
            print("METRIC", name, "means", [(k, round(v.mean(), 7)) for k, v in y.items()])
            print(
                "velocity by time quartile of unit interval",
                *[
                    (
                        int(col(rows, f"n{j}").sum()),
                        round(4 * col(rows, f"mass{j}").sum() / col(rows, f"n{j}").sum(), 6),
                    )
                    for j in range(4)
                ],
            )
            metrics[step] = y
        for step in (10, 20):
            x = grouped(ids, ids, {(i, k): v for i in (step, 30) for k, v in metrics[i].items()})
            for k in keys:
                print(
                    "DELTA",
                    arm,
                    f"30k vs {step}k",
                    k,
                    "relative (%)",
                    ci(x[30, k] / x[step, k] - 1, 100),
                    "absolute x1000",
                    ci(x[30, k] - x[step, k], 1000),
                )
            print(
                "Time < .5 contribution to v7 change (descriptive)",
                ((x[30, "early_time"] - x[step, "early_time"]) / (x[30, "v7"] - x[step, "v7"]))[0],
            )
            print(
                "Variance contribution to mean motion MSE change (descriptive)",
                ((x[30, "noise_variance"] - x[step, "noise_variance"]) / (x[30, "motion"] - x[step, "motion"]))[0],
            )


def main():
    identity()
    benchmark()
    five_track_mean()
    exposure()
    sample_replay()
    exposure_signal()
    exposure_trend()
    pair_sources()
    timing()
    fixture_replay()
    fixture_subsets()
    fixture_images()
    format_control()
    diagnostics()
    cameras()
    results = teacher()
    contribution(results)
    metric_path()
    explore_amplitude()
    amplitude()
    retime()
    gradients()
    closed()
    physical_prefix()
    prefix_repeat()


if __name__ == "__main__":
    main()
