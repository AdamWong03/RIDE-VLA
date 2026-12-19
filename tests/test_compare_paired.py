"""Matched PSR contrasts use identical development states and group noise repetitions."""
from __future__ import annotations

import json

import pytest

from aefd.eval.compare_paired import _CONTROLS, compare
from aefd.eval.paired_libero import paired_outcome, record_uid


def _row(index, clean, perturbed):
    row = {"suite": "libero_goal", "task": "open" if index == 0 else "close", "episode_index": index,
           "initial_physics_digest": f"init{index}", "perturbed_initial_physics_digest": f"init{index}",
           "success_clean": clean, "success_perturbed": perturbed, "valid": True,
           "outcome": paired_outcome(clean, perturbed)}
    return row | {"uid": record_uid(row)}


@pytest.fixture
def runs(tmp_path):
    paths = []
    for arm in ("paired_fm", "paired_mse", "paired_msd"):
        for seed in (31, 32):
            path = tmp_path / f"{arm}_{seed}"
            path.mkdir()
            paths.append(path)
            rows = [_row(0, True, arm == "paired_msd" or (arm == "paired_mse" and seed == 31)),
                    _row(1, arm == "paired_mse", True), _row(2, True, True), _row(3, False, False)]
            if arm == "paired_fm" and seed == 31:
                rows[2].update(valid=False, reason="failed reset", outcome="invalid")
            if arm == "paired_msd" and seed == 32:
                rows[3].update(initial_physics_digest="different", perturbed_initial_physics_digest="different")
            protocol = dict.fromkeys(_CONTROLS, 1)
            protocol.update(arm=arm, noise_seed=seed, wrist_mask=True,
                            manifest_uids=[row["uid"] for row in rows] + ["libero_goal/close/4"],
                            sd_schedule={"lambda": 0.07} if arm != "paired_fm" else None,
                            checkpoint=arm, weights_bytes=80, weights_mtime_ns=123)
            (path / "protocol.json").write_text(json.dumps(protocol))
            (path / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return paths


def test_matched_psr_counts_and_noise_cluster_contrasts(runs):
    report = compare(runs)
    assert report["noise_seeds"] == [31, 32]
    assert set(report["valid_uids"]) == {"libero_goal/open/0", "libero_goal/close/1"}
    assert len(report["excluded"]) == 3
    assert "failed reset" in report["excluded"]["libero_goal/close/2"][0]
    assert "differs" in report["excluded"]["libero_goal/close/3"][0]
    assert len(report["excluded"]["libero_goal/close/4"]) == 6
    assert report["arms"]["paired_mse"]["valid"] == 4
    assert report["arms"]["paired_mse"]["psr"] == 0.75
    assert report["arms"]["paired_msd"]["psr"] == 0.5
    assert report["arms"]["paired_fm"]["psr"] == 0
    assert report["contrasts"]["E-C"]["delta_psr"] == 0.5
    delta = report["contrasts"]["E-D"]
    assert delta["initial_states"] == 2
    assert delta["delta_psr"] == -0.25
    assert delta["cluster_se"] == pytest.approx(0.75)
    assert delta["by_task"]["libero_goal/open"]["delta_psr"] == 0.5
    assert delta["by_task"]["libero_goal/close"]["delta_psr"] == -1


@pytest.mark.parametrize(("key", "value", "message"), [
    ("train_controls", {"batch": 4}, "comparison controls"),
    ("world_size", 2, "comparison controls"),
    ("env_seed", 77, "comparison controls"),
    ("scene_setup", "demo_xml_before_init_state", "comparison controls"),
    ("sd_schedule", None, "schedules"),
    ("sd_schedule", {"lambda": 0.3}, "schedules"),
    ("wrist_mask", False, "wrist-masked"),
    ("weights_mtime_ns", 94, "same checkpoint"),
    ("noise_seed", 100, "policy noise seeds"),
])
def test_mismatched_comparison_is_rejected(runs, key, value, message):
    path = runs[-1] / "protocol.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {key: value}))
    with pytest.raises(ValueError, match=message):
        compare(runs)


def test_missing_arm_duplicate_run_and_inconsistent_results_are_rejected(runs):
    with pytest.raises(ValueError, match="missing comparison"):
        compare(runs[:-2])
    with pytest.raises(ValueError, match="duplicate run"):
        compare(runs + runs[:1])
    path = runs[-1] / "results.jsonl"
    first = path.read_text().splitlines()[0]
    path.write_text(first + "\n" + first + "\n")
    with pytest.raises(ValueError, match="duplicate result"):
        compare(runs)
    path.write_text(json.dumps(json.loads(first) | {"outcome": "both_fail"}))
    with pytest.raises(ValueError, match="inconsistent paired outcome"):
        compare(runs)
