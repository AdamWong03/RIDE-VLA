import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from aefd.eval import report
from aefd.eval.workqueue import Unit
from aefd.eval.workqueue import report as write_unit


def test_archived_blocks_recover_measured_success_differences():
    path = Path(__file__).parents[1] / "docs/experiments/2026-12-23-posttrain-directvel-review/closed-loop.csv"
    blocks = defaultdict(lambda: defaultdict(lambda: np.zeros(3, dtype=np.int64)))
    with path.open() as handle:
        for row in csv.DictReader(handle):
            block = blocks[row["benchmark"]][row["suite"], row["start"]]
            block += [int(row[k]) for k in ("total", "dec03_fm", "dec03_directvel")]
    assert report.DRAWS == 20_000
    for bench, n, expected, ci in (
        ("libero_plus", 10_030, 156, [0.83, 2.28]),
        ("libero", 2000, 20, [-0.15, 2.20]),
    ):
        result = report.bootstrap(np.stack(list(blocks[bench].values())), ["G1", "G2"], [("G2", "G1")])
        assert result["total"] == n
        contrast = result["contrasts"]["G2-G1"]
        assert contrast["successes"] == expected
        assert contrast["pp"] == pytest.approx(100 * expected / n)
        assert np.round(contrast["ci95"], 2).tolist() == ci


def test_two_categories_in_one_block_stay_together():
    def row(track, g2):
        return {"suite": "libero_goal", "start": 1, "category": track, "total": 5, "G0": 2, "G1": 2, "G2": g2, "G3": 3}

    summary = report.summarize([row("camera", 4), row("sensor", 0)], ["G0", "G1", "G2", "G3"])
    assert summary["contrasts"]["G2-G1"]["ci95"] == [0.0, 0.0]
    assert summary["categories"]["camera"]["contrasts"]["G2-G1"]["pp"] == 40.0


def test_gate_requires_101_successes_and_no_standard_regression():
    gain = {"pp": 100 * 100 / 10030, "ci95": [0.1, 1.9]}
    gap = {"ci95": [-0.1, 1]}
    scores = {
        "libero_plus": {"contrasts": {"G2-G1": gain, "G2-G3": gap}},
        "libero": {"contrasts": {"G2-G1": {"pp": 0.05}}},
    }
    assert report.gate(scores)["decision"] == "stop"
    gain["pp"] = 100 * 101 / 10030
    assert report.gate(scores)["decision"] == "unresolved"
    gap["ci95"] = [0.01, 2.0]
    assert report.gate(scores)["decision"] == "clean_view"
    gap["ci95"] = [-2, -0.01]
    assert report.gate(scores)["decision"] == "same_view"
    gain["ci95"][0] = 0
    assert not report.gate(scores)["passed"]
    gain["ci95"][0] = 0.01
    scores["libero"]["contrasts"]["G2-G1"]["pp"] = 0.0
    assert not report.gate(scores)["passed"]


def test_rejects_incomplete_blocks_and_extra_results(tmp_path, monkeypatch):
    suite = "libero_goal"
    monkeypatch.setattr(report, "SUITES", (suite,))
    monkeypatch.setitem(report.BENCHMARKS, "libero", {suite: 11})
    with pytest.raises(ValueError, match="exactly"):
        report.read_counts(tmp_path, "libero")
    write_unit(tmp_path, Unit(suite, 1, 10), {suite: {"total_count": 9, "success_count": 1}})
    write_unit(tmp_path, Unit(suite, 11, 1), {suite: {"total_count": 1, "success_count": 0}})
    with pytest.raises(ValueError, match="incomplete"):
        report.read_counts(tmp_path, "libero")
    write_unit(tmp_path, Unit(suite, 1, 10), {suite: {"total_count": 10, "success_count": 1}})
    assert len(report.read_counts(tmp_path, "libero")) == 2
    write_unit(tmp_path, Unit(suite, 5, 2), {suite: {"total_count": 2, "success_count": 2}})
    with pytest.raises(ValueError, match="exactly"):
        report.read_counts(tmp_path, "libero")


def test_seed_summary_pairs_the_same_controls_in_all_three_runs():
    tables = [
        [{"suite": "libero_goal", "start": 1, "total": 10, "G0": 9, "G1": i, "G2": i + 1, "G3": i}] for i in (5, 6, 7)
    ]
    result = report.aggregate_seeds(tables)
    assert result["scores"]["G1"] == {"mean": 60.0, "sd": 10.0}
    assert result["contrasts"]["G2-G1"]["ci95"] == pytest.approx([10, 10])


def test_full_report_requires_student_and_pairs_both_exports(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from aefd.calibration import result
    from aefd.data.cache import sha256
    from aefd.eval.libero_plus import parse_args, record_protocol
    from aefd.eval.matrix import evaluation_root
    from aefd.experiment import write_json
    from aefd.recipe import INPUT_CONTRACT, STATS, Arm

    machine = SimpleNamespace(
        init=tmp_path / "init",
        output_root=tmp_path,
        calibration=tmp_path / "calibration.json",
        run=lambda arm, seed: tmp_path / f"{arm}_s{seed}",
    )
    identity = {"init_sha256": "", "norm_sha256": ""}
    suite = "libero_goal"
    monkeypatch.setattr(report, "SUITES", (suite,))
    monkeypatch.setattr(report, "DRAWS", 100)
    for bench in report.BENCHMARKS:
        monkeypatch.setitem(report.BENCHMARKS, bench, {suite: 10})
    for arm in ("G0", Arm.FM, Arm.DIRECT_VEL, Arm.SAME_VIEW):
        for export in ("init",) if arm == "G0" else report.EXPORTS:
            checkpoint = machine.init if arm == "G0" else machine.run(arm, 42) / export
            (checkpoint / STATS).parent.mkdir(parents=True)
            (checkpoint / STATS).write_text("{}")
            weights = checkpoint / "model.safetensors"
            weights.write_text(f"{arm} {export}")
            meta = {"input_contract": INPUT_CONTRACT}
            if arm == "G0":
                identity.update(init_sha256=sha256(weights), norm_sha256=sha256(checkpoint / STATS))
                shared = result(identity, 0.1, 0.2)
                write_json(machine.calibration, shared)
            else:
                meta.update(
                    identity=identity,
                    arm=arm,
                    seed=42,
                    updates=arm.updates,
                    checkpoint=export,
                    weights_sha256=sha256(weights),
                    calibration=shared if arm.distilled else None,
                    teacher_sha256="common" if arm.distilled else None,
                )
            write_json(checkpoint / "aefd.json", meta)
            for bench in report.BENCHMARKS:
                root = evaluation_root(machine, arm, 42, export) / bench
                args = parse_args(["--ckpt", str(checkpoint), "--out", str(root), "--bench", bench, "--suites", suite])
                record_protocol(args, meta)
                n = 8 if arm == "G2" and export == "final_ema" else 7
                counts = {
                    "Camera Viewpoints" if bench == "libero_plus" else suite: {"total_count": 10, "success_count": n}
                }
                write_unit(root, Unit(suite, 1, 10), counts)

    # The last result is a Student block. Missing it must prevent publication of an EMA decision.
    path = next((root / "results").glob("*.json"))
    path.unlink()
    with pytest.raises(ValueError, match="exactly"):
        report.report(machine)
    gate = tmp_path / "report/gate.json"
    assert not gate.exists()
    write_unit(root, Unit(suite, 1, 10), counts)
    report.report(machine)
    assert json.loads(gate.read_text())["decision"] == "clean_view"
    for export, expected in (("final_ema", 10), ("final", 0)):
        folder = tmp_path / "report/s42" / export
        assert len((folder / "units.csv").read_text().splitlines()) == 3
        scores = json.loads((folder / "summary.json").read_text())["libero_plus"]
        assert scores["contrasts"]["G2-G1"]["pp"] == expected
        assert scores["subsets"]["camera_sensor"]["total"] == 10
