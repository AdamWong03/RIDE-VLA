"""The queue that decides how long an evaluation takes.

The failure this replaces is measured: with contiguous per-GPU ranges, a 10030-instance run was
held open by one 210-task range at 161 s/task while the median worker finished in 2 h. These
tests pin the properties that make that impossible -- exclusive claims, a tail bounded by one
unit, a resumed run that redoes only what is missing, and an aggregate that refuses to quietly
report a smaller denominator.
"""

from __future__ import annotations

import json
import os
import time

import pytest

from ecsd.eval import workqueue as q

SUITE = "libero_goal"


def counts(total: int, success: int, category: str = "Camera Viewpoints") -> dict:
    return {category: {"total_count": total, "success_count": success}}


# ------------------------------------------------------------------ cutting
def test_units_cover_every_task_exactly_once():
    cut = q.units(SUITE, 2591, size=10)
    assert cut[0] == q.Unit(SUITE, 1, 10)
    assert cut[-1].start + cut[-1].count - 1 == 2591
    covered = [task for unit in cut for task in range(unit.start, unit.start + unit.count)]
    assert covered == list(range(1, 2592))


def test_the_last_unit_is_short_rather_than_padded():
    cut = q.units(SUITE, 25, size=10)
    assert [unit.count for unit in cut] == [10, 10, 5]


def test_an_empty_suite_is_an_error_not_an_empty_run():
    with pytest.raises(ValueError, match="no tasks"):
        q.units(SUITE, 0)


# ------------------------------------------------------------------ claiming
def test_a_claim_is_exclusive(tmp_path):
    unit = q.Unit(SUITE, 1, 10)
    assert q.claim(tmp_path, unit)
    assert not q.claim(tmp_path, unit)


def test_two_workers_never_receive_the_same_unit(tmp_path):
    candidates = q.units(SUITE, 100, size=10)
    first = list(q.pending(tmp_path, candidates))
    assert len(first) == len(candidates)
    assert len({unit.name for unit in first}) == len(candidates)


def test_a_finished_unit_is_not_offered_again(tmp_path):
    candidates = q.units(SUITE, 30, size=10)
    unit = q.next_unit(tmp_path, candidates)
    q.report(tmp_path, unit, counts(10, 7))
    again = list(q.pending(tmp_path, candidates))
    assert unit not in again
    assert len(again) == 2


def test_an_abandoned_claim_is_reclaimed_by_age(tmp_path):
    unit = q.Unit(SUITE, 1, 10)
    assert q.claim(tmp_path, unit)
    path = tmp_path / "claims" / f"{unit.name}.claim"
    stale = time.time() - q.CLAIM_TTL_SECONDS - 1
    os.utime(path, (stale, stale))
    assert q.claim(tmp_path, unit)


def test_a_heartbeat_keeps_a_slow_unit_alive(tmp_path):
    unit = q.Unit(SUITE, 1, 10)
    assert q.claim(tmp_path, unit)
    path = tmp_path / "claims" / f"{unit.name}.claim"
    stale = time.time() - q.CLAIM_TTL_SECONDS + 60
    os.utime(path, (stale, stale))
    q.heartbeat(tmp_path, unit)
    assert not q.claim(tmp_path, unit)


# ------------------------------------------------------------------ resuming
def test_a_resumed_run_only_offers_what_is_missing(tmp_path):
    candidates = q.units(SUITE, 50, size=10)
    for unit in candidates[:3]:
        assert q.claim(tmp_path, unit)
        q.report(tmp_path, unit, counts(10, 5))
    assert q.claim(tmp_path, candidates[3])
    still_todo = q.missing(tmp_path, candidates)
    assert still_todo == [candidates[4]]


# ------------------------------------------------------------------ aggregation
def test_the_aggregate_is_a_sum_over_units(tmp_path):
    for unit, (total, ok) in zip(q.units(SUITE, 20, size=10), [(10, 8), (10, 6)], strict=True):
        assert q.claim(tmp_path, unit)
        q.report(tmp_path, unit, counts(total, ok))
    totals = q.aggregate(tmp_path, [SUITE])
    assert totals[SUITE]["Camera Viewpoints"] == {"total_count": 20, "success_count": 14}


def test_the_aggregate_refuses_a_suite_with_no_result(tmp_path):
    with pytest.raises(ValueError, match="no result for libero_10"):
        q.aggregate(tmp_path, ["libero_10"])


def test_the_summary_pools_tracks_across_suites(tmp_path):
    for suite in ("libero_goal", "libero_10"):
        unit = q.Unit(suite, 1, 10)
        assert q.claim(tmp_path, unit)
        q.report(tmp_path, unit, counts(10, 5))
    text = q.summary(q.aggregate(tmp_path, ["libero_goal", "libero_10"]))
    assert "libero_goal      5/10 = 50.00%" in text
    # the headline is the seven-category mean, so its digits are not the pooled ones
    assert "track mean 50.00%" in text
    assert "case-weighted 50.00% (10/20)" in text


def test_the_headline_is_the_track_mean_and_the_weighted_rate_sits_beside_it():
    """A reader compares against the paper's 85.7, which is the equal-weight mean."""
    from ecsd.eval import workqueue as queue

    pooled = {"hard": {"total_count": 900, "success_count": 300},
              "easy": {"total_count": 100, "success_count": 90}}
    text = queue.pooled_total(pooled)
    assert "track mean 61.67%" in text          # (300/900 + 90/100) / 2
    assert "case-weighted 39.00%" in text       # 390 / 1000
    assert "over 2 tracks" in text


def test_a_result_is_written_atomically(tmp_path):
    unit = q.Unit(SUITE, 1, 10)
    assert q.claim(tmp_path, unit)
    path = q.report(tmp_path, unit, counts(10, 9))
    assert json.loads(path.read_text())["categories"]["Camera Viewpoints"]["success_count"] == 9
    assert not list((tmp_path / "results").glob("*.tmp"))


def test_per_track_cuts_one_unit_per_track_and_refuses_an_interleaved_one():
    """`--per-track` names a range, so the track has to actually be one."""
    from ecsd.eval import workqueue as queue

    units = queue.units_by_track("goal", ["bg", "bg", "bg", "cam", "cam", "sensor"], size=2)
    assert [unit.name for unit in units] == ["goal_from1_2", "goal_from4_2", "goal_from6_1"]

    with pytest.raises(ValueError, match="not contiguous"):
        queue.units_by_track("goal", ["bg", "cam", "bg"], size=1)


def test_a_dead_owner_does_not_hold_a_claim_for_an_hour(tmp_path):
    """A crashed worker's claim has to be stealable at once, or a resume silently does nothing.

    The age lease alone made a lost unit unclaimable for an hour: the retried run took no work,
    exited 0, and reported success with a unit missing.
    """
    import os
    import socket

    from ecsd.eval import workqueue as queue

    unit = queue.Unit("goal", 1, 4)
    (tmp_path / "claims").mkdir()

    # a pid that cannot exist
    (tmp_path / "claims" / f"{unit.name}.claim").write_text(f"999999 0 {socket.gethostname()}\n")
    assert queue.claim(tmp_path, unit) is True

    # our own pid is alive, so the claim holds
    (tmp_path / "claims" / f"{unit.name}.claim").write_text(f"{os.getpid()} 0 {socket.gethostname()}\n")
    assert queue.claim(tmp_path, unit) is False

    # another host can only be judged by the lease
    (tmp_path / "claims" / f"{unit.name}.claim").write_text("999999 0 somewhere-else\n")
    assert queue.claim(tmp_path, unit) is False


def test_units_for_tracks_cuts_selected_tracks_and_rejects_unknown():
    tracks = ["bg", "bg", "bg", "cam", "cam", "cam", "cam", "cam", "sensor"]
    subset = q.units_for_tracks("goal", tracks, size=2, wanted=["cam"])
    assert [u.name for u in subset] == ["goal_from4_2", "goal_from6_2", "goal_from8_1"]

    by_track = q.units_by_track("goal", tracks, size=2, wanted=["cam", "sensor"])
    assert [u.name for u in by_track] == ["goal_from4_2", "goal_from9_1"]

    with pytest.raises(ValueError, match="unknown track"):
        q.units_for_tracks("goal", tracks, size=2, wanted=["nonexistent"])
