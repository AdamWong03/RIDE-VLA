"""Regression checks for paired frozen-policy diagnostics. No checkpoint or simulator required."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ecsd.eval.privileged.branches import indices, select
from ecsd.eval.privileged.manifest import SEED, describe, grouped_draw, read, seed_for, write_csv
from ecsd.eval.privileged.observe import render_nominal
from ecsd.eval.privileged.rollout import prompt_for, verify
from ecsd.eval.privileged.stats import Clusters, records

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments/2026-12-15-privileged"


def test_frozen_sample_is_stratified_and_disjoint():
    path = DOCS / "manifest.csv"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "e6dfa63727f80df8f7c9456370d58ab2745d78117f77e5da3678a5071aec2c73"
    )
    rows = read(path)
    assert len({r["uid"] for r in rows}) == len(rows) == 714
    primary = [r for r in rows if r["split"] == "primary"]
    for track, n, total in (("camera", 4, 1599), ("sensor", 2, 1601)):
        chosen = [r for r in primary if r["track"] == track]
        assert Counter(Counter((r["suite"], r["task"]) for r in chosen).values()) == {n: 40}
        assert sum(r["population"] / r["sample"] for r in chosen) == total
    assert {r["order"] for r in primary} == set(range(240))


def test_systematic_draw_has_equal_inclusion_for_small_strata():
    rows = [{"subtype": i % 2, "id": i} for i in range(7)]
    counts = Counter()
    for off in range(7):
        rng = SimpleNamespace(permutation=np.arange, integers=lambda _n, offset=off: offset)
        draw = grouped_draw(rows, 4, rng)
        assert len({r["id"] for r in draw}) == 4
        counts.update(r["id"] for r in draw)
    assert list(counts.values()) == [4] * 7


def test_seed_is_addressed_by_absolute_replan():
    def stream(key):
        return [seed_for(SEED, "libero_10-1000", key, j) for j in range(104)]

    draws = stream("action")
    assert len(set(draws)) == 104
    assert set(draws).isdisjoint(stream("sensor"))
    assert draws[46] == seed_for(SEED, "libero_10-1000", "action", 46)
    assert draws[46] != seed_for(SEED + 1, "libero_10-1000", "action", 46)
    assert all(0 <= s < 2**32 for s in stream("env"))


def test_only_observation_variants_and_explicit_text_intervention():
    name = "open_drawer_view_0_0_100_0_0_initstate_0_noise_39"
    task, subtype, view, noise = describe(name, "sensor")
    assert (task, subtype) == ("open_drawer", "fog")
    row = {"view": view, "noise": noise}
    with pytest.raises(ValueError, match="physical"):
        describe(name.replace("initstate_0", "initstate_1"), "sensor")
    with pytest.raises(ValueError, match="sensor"):
        describe(name.replace("100", "140"), "sensor")
    prompt = name.replace("_", " ")
    for v in ("p", "c", "one", "redraw"):
        assert prompt_for(prompt, row, v) == prompt
    for v in ("both", "text"):
        assert prompt_for(prompt, row, v) == "open drawer"
        with pytest.raises(ValueError, match="descriptor"):
            prompt_for("bring the cup into view", row, v)


def test_render_restores_camera_even_if_renderer_raises():
    old = np.array([[1.0, 2.0, 3.0]])
    mat = np.eye(3).reshape(1, 9)
    data = SimpleNamespace(cam_xpos=old.copy(), cam_xmat=mat.copy())
    env = SimpleNamespace(
        sim=SimpleNamespace(model=SimpleNamespace(camera_name2id=lambda _: 0), data=SimpleNamespace(_data=data))
    )
    target = {"xpos": [7, 8, 9], "xmat": np.arange(9)}

    def fail():
        np.testing.assert_array_equal(data.cam_xpos[0], target["xpos"])
        raise RuntimeError("render failure")

    with pytest.raises(RuntimeError, match="render failure"):
        render_nominal(env, target, fail)
    np.testing.assert_array_equal(data.cam_xpos, old)
    np.testing.assert_array_equal(data.cam_xmat, mat)


def test_branch_paths_exclude_terminals_and_reject_drift():
    assert indices(1) == [0]
    assert indices(2) == [0, 1]
    assert indices(44) == [14, 29]
    with pytest.raises(ValueError, match="0"):
        indices(0)
    original = {"state": np.zeros((2, 3)), "controller": ["a", "b"]}
    verify({"state": np.zeros(3), "controller": "b"}, original, 1, "example")
    with pytest.raises(RuntimeError, match="controller"):
        verify({"controller": "a"}, original, 1, "example")


def test_selection_never_reuses_controls_or_crosses_track():
    rows = [
        {"uid": i, "suite": "s", "task": "a", "track": t}
        for i, t in enumerate(("sensor", "camera", "camera", "camera", "camera", "sensor"))
    ]
    outcomes = {i: {"success": i in (0, 3, 5), "replans": 10} for i in range(6)}
    chosen = select(rows, outcomes, cap=2)
    assert [(r["uid"], r["match_to"]) for r in chosen[::2]] == [(1, 1), (3, 1), (2, 2)]
    assert len(chosen) == 6


def test_weighted_transitions_and_resampling_keep_siblings_together():
    rows = [
        {"suite": "s", "task": task, "track": "camera", "population": n}
        for task, n in (("a", 40), ("a", 40), ("b", 10), ("b", 10))
    ]
    weights = Clusters(rows, population=True, reps=500)
    result = weights.pair([0, 1, 1, 0], [1, 1, 0, 0])
    assert [result[k] for k in ("both", "win", "loss", "neither")] == [1] * 4
    assert result["pp"] == pytest.approx(30)
    assert result["rescue_pct"] == pytest.approx(80)
    assert result["harm_pct"] == pytest.approx(20)
    assert result["all_delta_pp"] == pytest.approx(1500 / 10030)
    assert set(weights.mean(np.array([0, 1, 0, 1]))) == {0.5}
    assert weights.pair([1] * 4, [1] * 4)["rescue_pct"] is None
    assert weights.pair([0] * 4, [0] * 4)["harm_pct"] is None


def test_missing_or_duplicated_runs_cannot_enter_pairs(tmp_path):
    manifest = [{"split": "primary", "uid": str(i)} for i in range(2)]
    path = tmp_path / "runs.csv"
    rows = [{**r, "seed": 1, "fm30_p": 1, "fm30_p_steps": 5} for r in manifest]
    write_csv(path, rows[:1])
    with pytest.raises(ValueError, match="incomplete"):
        records(manifest, [path])
    write_csv(path, rows)
    assert records(manifest, [path])[1] == ["fm30_p"]
    with pytest.raises(ValueError, match="Repeated"):
        records(manifest, [path, path])
