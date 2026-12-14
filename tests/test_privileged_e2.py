"""E2 summaries keep outcome selection and correlated branch states explicit."""

import numpy as np
import pytest

from ecsd.eval.privileged.manifest import write_csv
from ecsd.eval.privileged.stats import Clusters, branch_records, e2


def fixture_rows():
    manifest = [
        {"uid": uid, "suite": "s", "task": task, "track": "camera", "split": "primary", "population": 999}
        for uid, task in (("failed", "a"), ("success", "a"), ("other", "b"))
    ]
    selected = [
        {**row, "branch": j, "replans": 6, "original_success": int(row["uid"] == "success"),
         "match_to": "failed" if row["task"] == "a" else "other"}
        for row in manifest for j in (2, 4)
    ]
    outcomes = [
        {**row, "seed": "7", "fm30_p": row["original_success"], "fm30_p_steps": 30,
         "fm30_c": int(row["branch"] == 2), "fm30_c_steps": 30}
        for row in selected
    ]
    return manifest, selected, outcomes


def load_fixture(tmp_path, outcomes=None, selected=None):
    manifest, default_selection, default_outcomes = fixture_rows()
    write_csv(tmp_path / "branches.csv", default_selection if selected is None else selected)
    write_csv(tmp_path / "outcomes.csv", default_outcomes if outcomes is None else outcomes)
    return branch_records(manifest, [tmp_path / "outcomes.csv"], tmp_path / "branches.csv")


def test_e2_keeps_failures_successes_and_denominators_separate(tmp_path):
    rows, arms = load_fixture(tmp_path)
    rates, paired = e2(rows, arms, reps=200)
    failure = next(r for r in paired if r["track"] == "camera" and r["cohort"] == "original_failures")
    success = next(r for r in paired if r["track"] == "camera" and r["cohort"] == "matched_successes")
    assert (failure["n"], failure["episodes"], failure["unique_episodes"], failure["tasks"]) == (4, 2, 2, 2)
    assert (failure["win"], failure["loss"], failure["pp"], failure["rescue_pct"]) == (2, 0, 50, 50)
    assert failure["harm_pct"] is None
    assert (success["n"], success["win"], success["loss"], success["harm_pct"]) == (2, 0, 1, 50)
    assert all("all_delta_pp" not in r and "all_headroom_pp" not in r for r in rates + paired)
    assert set(Clusters(rows, population=False, reps=200).mean(np.array([1, 0, 1, 0, 1, 0]))) == {0.5}


@pytest.mark.parametrize("problem", ["missing", "duplicate", "metadata", "control", "nonbinary"])
def test_e2_rejects_incomplete_mismatched_or_invalid_results(tmp_path, problem):
    _, _, outcomes = fixture_rows()
    if problem == "missing":
        outcomes.pop()
    elif problem == "duplicate":
        outcomes[-1] = outcomes[0]
    elif problem == "metadata":
        outcomes[0]["match_to"] = "wrong"
    elif problem == "control":
        outcomes[0]["fm30_p"] = 1
    else:
        outcomes[0]["fm30_c"] = 2
    with pytest.raises(ValueError, match="incomplete|metadata differs|control outcome differs|Nonbinary"):
        load_fixture(tmp_path, outcomes=outcomes)


def test_e2_rejects_duplicate_selections_and_repeat_files(tmp_path):
    _, selected, _ = fixture_rows()
    with pytest.raises(ValueError, match="Repeated selected"):
        load_fixture(tmp_path, selected=selected + selected[:1])
    manifest, _, _ = fixture_rows()
    load_fixture(tmp_path)
    path = tmp_path / "outcomes.csv"
    with pytest.raises(ValueError, match="Repeated seed"):
        branch_records(manifest, [path, path], tmp_path / "branches.csv")
