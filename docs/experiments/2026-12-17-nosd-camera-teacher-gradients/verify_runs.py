"""Inspect the original local run files, without PyTorch, network, or model loading.

Run from the project root with normal Python (assertions enabled). Model checks
read only metadata and selected byte ranges, not entire checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.with_name("2026-12-17-online-sg-probe")
ARMS = {"sd": ("ecsd", "aefd"), "fm": ("augfm", "augfm")}
SUITES = {"libero_10", "libero_goal", "libero_object", "libero_spatial"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def verify_training(folder, key):
    cfg = load(folder / "args.json")
    assert cfg["steps"] == 30_000
    assert cfg["seed"] == 42
    assert cfg["batch"] * cfg["accum"] == 256
    assert Path(cfg["data"]).name == "pairs_v2"
    assert Path(cfg["init"]).name == "pi05_base_jax2pt"
    assert cfg["online_aug_prob"] == 0.6
    assert cfg["paraphrase_prob"] == 0.5
    assert cfg["arm"] == ARMS[key][0]
    expected = {int(z["step"]): z for z in table(PREVIOUS / "training_diagnostics.csv")} if key == "sd" else {}
    previous = 0
    rng = {}
    for line in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        step = row["step"]
        assert step > previous
        previous = step
        assert row["ema_updates"] == step
        assert row["ema_decay"] == 0.999
        assert row["reference_forwards_total"] == (max(0, step - 2000) * 32 if key == "sd" else 0)
        assert len(row["rng_fingerprints"]) == 8
        rng[step] = row["rng_fingerprints"]
        if "diagnostics" not in row:
            continue
        ref = expected.pop(step)
        d = row["diagnostics"]
        g, t = d["gradient"], d["teacher"]
        assert t["rows"] == 256
        assert g["rows"] * 8 == 256
        assert g["reduction"] == "cross_rank_mean_before_norm_and_cosine"
        values = {
            "sp": t["student_perturbed"],
            "tp": t["teacher_perturbed"],
            "tn": t["teacher_nominal"],
            "weight": row["sd_weight"],
            "grad_norm_fm": g["grad_norm_fm"],
            "grad_norm_sd_unweighted": g["grad_norm_sd_raw"],
            "weighted_ratio": g["ratio_sd_weighted_over_fm"],
            "cosine": g["cosine"],
        }
        assert all(float(ref[k]) == v for k, v in values.items())
        print("training diagnostic", step, values)
    assert previous == 30000
    assert not expected
    return cfg, rng


def verify_protocol(folder, bench, train):
    protocol = load(folder / "protocol.json")
    ckpt = train / "final_ema"
    assert Path(protocol["checkpoint"]).parts[-2:] == ckpt.parts[-2:]
    st = (ckpt / "model.safetensors").stat()
    assert st.st_size == protocol["weights_bytes"]
    assert st.st_mtime_ns == protocol["weights_mtime_ns"]
    stats = ckpt / "assets/physical-intelligence/libero/norm_stats.json"
    assert hashlib.sha256(stats.read_bytes()).hexdigest() == protocol["norm_stats_sha256"]
    for field, n in {
        "replan_steps": 5,
        "flow_steps": 10,
        "action_horizon": 10,
        "settle_steps": 10,
        "discrete_state": False,
        "image_size": 224,
        "fast_sim": True,
        "env_seed": 7,
    }.items():
        assert protocol[field] == n
    config = folder / "config" / bench / "config.yaml"
    expected = "LIBERO" if bench == "libero" else "LIBERO-plus"
    lines = config.read_text(encoding="utf-8").splitlines()
    for label in ("benchmark_root", "bddl_files", "init_states"):
        (line,) = [s for s in lines if s.startswith(label + ":")]
        assert Path(line.split(":", 1)[1].strip()).parts[-(3 if label == "benchmark_root" else 4)] == expected
    return protocol["norm_stats_sha256"]


def tally(path, bench, key):
    counts = Counter()
    track = Counter()
    tasks = Counter()
    units = {}
    expected_by_track = (
        {
            (r["suite"], int(r["start"]), r["category"]): (int(r["n"]), int(r[key]))
            for r in table(HERE / "plus_units.csv")
        }
        if bench == "libero_plus"
        else {}
    )
    for f in (path / "results").glob("*.json"):
        row = load(f)
        suite, start, n = row["suite"], row["start"], row["count"]
        assert 1 <= n <= 10
        assert (suite, start) not in units
        assert suite in SUITES
        sizes = {}
        total = 0
        for label, vals in row["categories"].items():
            size, ok = vals["total_count"], vals["success_count"]
            assert 0 <= ok <= size
            total += size
            sizes[label] = size
            if bench == "libero_plus":
                assert expected_by_track.pop((suite, start, label)) == (size, ok)
            track[label] += ok
            if bench == "libero":
                assert label == suite
                assert n == 10
                tasks[suite, (start - 1) // 50] += ok
        assert total == n
        counts[suite] += n
        units[suite, start] = (n, sizes)
    assert not expected_by_track
    for suite in SUITES:
        expected = 1
        for name, i in sorted(units):
            if name == suite:
                assert i == expected
                expected += units[name, i][0]
        assert expected - 1 == counts[suite]
        if bench == "libero":
            assert counts[suite] == 500
    n = 2000 if bench == "libero" else 10030
    assert sum(counts.values()) == n
    assert len(units) == (200 if bench == "libero" else 1005)
    score = sum(track.values())
    ref = next(z for z in table(PREVIOUS / "closed_loop.csv") if z["protocol"] == bench and z["group"] == "All")
    assert int(ref["aefd" if key == "sd" else "augfm"]) == score
    if bench == "libero":
        target = table(HERE / "standard_tasks.csv")
        col = "nosd" if key == "sd" else "augfm"
        assert len(target) == 40
        assert len({(z["suite"], z["task_id"]) for z in target}) == 40
        for z in target:
            assert tasks[z["suite"], int(z["task_id"])] == int(z[col]), z
    print(bench, key, "units", len(units), "totals", score, n, "success by track", dict(track))
    return units


def verify_release(folder, bench, expected, norm_sha):
    """Check the older reference evaluation using the same suite and trial blocks."""
    protocol = load(folder / "protocol.json")
    assert Path(protocol["checkpoint"]).name == "pi05_libero_jax2pt"
    assert protocol["norm_stats_sha256"] == norm_sha
    assert (protocol["settle_steps"], protocol["flow_steps"], protocol["replan_steps"]) == (10, 10, 5)
    assert protocol["env_seed"] == 7
    remaining = dict(expected)
    counts, sizes = Counter(), Counter()
    for path in (folder / "results").glob("*.json"):
        r = load(path)
        ns = {track: obs["total_count"] for track, obs in r["categories"].items()}
        assert remaining.pop((r["suite"], r["start"])) == (r["count"], ns)
        for track, obs in r["categories"].items():
            assert 0 <= obs["success_count"] <= ns[track]
            counts[track] += obs["success_count"]
            sizes[track] += ns[track]
    assert not remaining
    if bench == "libero":
        assert counts == {"libero_object": 496, "libero_spatial": 495, "libero_goal": 490, "libero_10": 460}
        assert sum(sizes.values()) == 2000
    else:
        assert (counts["Camera Viewpoints"], sizes["Camera Viewpoints"]) == (1145, 1599)
        assert (sum(counts.values()), sum(sizes.values())) == (8433, 10030)
    print("Release evaluation", bench, "successes", sum(counts.values()), "of", sum(sizes.values()))


def verify_slices(folder, field, rows):
    """Check BF16 tensor slices against the hashes used in the note."""
    with (folder / "model.safetensors").open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        assert 0 < n < 2**20
        hdr = json.loads(f.read(n))
        for r in rows:
            spec = hdr[r["tensor"]]
            assert spec["dtype"] == "BF16"
            start, end = spec["data_offsets"]
            size = min(4096, end - start)
            chunks = []
            for off in sorted({start, start + (end - start - size) // 2, end - size}):
                f.seek(8 + n + off)
                chunks.append(f.read(size))
            assert hashlib.sha256(b"".join(chunks)).hexdigest()[:16] == r[field], (folder, r["tensor"])


def main():
    if not __debug__:
        raise RuntimeError("Please enable assertions for this audit")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--release-eval", action="store_true", help="Also check earlier eval_ref results")
    parser.add_argument("--models", type=Path, help="Local directory with the base and LIBERO releases")
    args = parser.parse_args()
    rows = table(HERE / "identity.csv")
    collected = defaultdict(dict)
    stats = set()
    marks = {}
    for key, (train, evaluation) in ARMS.items():
        src = args.runs / f"direct_base_{train}_s42"
        cfg, marks[key] = verify_training(src, key)
        for suffix in ("", "_ema"):
            ckpt = src / ("final" + suffix)
            kind = "ema" if suffix else "student"
            meta = load(ckpt / "aefd.json")
            assert meta["step"] == 30000
            assert meta["weights"] == kind
            assert Path(meta["init"]["path"]).name == Path(cfg["init"]).name
            assert meta["ema_dtype"] == "fp32"
            if args.models:
                base = (args.models / "pi05_base_jax2pt/model.safetensors").stat()
                assert (meta["init"]["bytes"], meta["init"]["mtime_ns"]) == (base.st_size, base.st_mtime_ns)
            verify_slices(ckpt, key + "30_" + kind, rows)
        for bench in ("libero", "libero_plus"):
            dest = args.runs / f"eval_{evaluation}_s42_fast" / bench
            stats.add(verify_protocol(dest, bench, src))
            collected[bench][key] = tally(dest, bench, key)
    common = marks["sd"].keys() & marks["fm"].keys()
    assert len(common) == 1500
    assert all(marks["sd"][k] == marks["fm"][k] for k in common)
    assert len(stats) == 1
    for bench, values in collected.items():
        assert values["sd"] == values["fm"]
        if args.release_eval:
            verify_release(args.runs / "eval_ref" / bench, bench, values["sd"], next(iter(stats)))
    if args.models:
        verify_slices(args.models / "pi05_base_jax2pt", "base", rows)
        verify_slices(args.models / "pi05_libero_jax2pt", "release_libero", rows)
    print("All file checks passed. Raw per-episode successes and historical policy noise are unavailable.")


if __name__ == "__main__":
    main()
