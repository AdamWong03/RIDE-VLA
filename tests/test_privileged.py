"""Regression checks for paired frozen-policy diagnostics. No checkpoint or simulator required."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aefd.eval.privileged import e3, observe
from aefd.eval.privileged.branches import indices, select
from aefd.eval.privileged.census import extension
from aefd.eval.privileged.clocks import reversals
from aefd.eval.privileged.clocks import scores as clock_scores
from aefd.eval.privileged.collect import (
    PREFIX,
    first_matching_late,
    first_matching_null,
    first_matching_start,
    timing_pair,
    verify_channels,
    verify_coupled,
    verify_first_chunk,
    verify_switch,
    verify_transfer,
)
from aefd.eval.privileged.cost import job, probe_cost
from aefd.eval.privileged.coupling import groups as output_groups
from aefd.eval.privileged.coupling import integrate, observations
from aefd.eval.privileged.coupling import summary as coupling_summary
from aefd.eval.privileged.descriptor import changes as descriptor_changes
from aefd.eval.privileged.descriptor import choose
from aefd.eval.privileged.descriptor import sensitivity as descriptor_sensitivity
from aefd.eval.privileged.directions import COMPLEMENTS, HALVES, at_switch, forecast_error, moments, projected_energy
from aefd.eval.privileged.directions import summarize as direction_table
from aefd.eval.privileged.factors import contrasts, overlap, suffix_change, summarize, view_gap_change
from aefd.eval.privileged.geometry import camera_pose, split_rotation
from aefd.eval.privileged.goal_stats import condition, vacancy_table
from aefd.eval.privileged.groups import angle_contrasts, groups
from aefd.eval.privileged.items import events as item_events
from aefd.eval.privileged.items import outcome as item_outcome
from aefd.eval.privileged.manifest import SEED, describe, grouped_draw, read, seed_for, write_csv
from aefd.eval.privileged.movement import project
from aefd.eval.privileged.normalize import normalize as normalize_prompts
from aefd.eval.privileged.objects import PARK, classify, exchange, relocate_item, rows_for
from aefd.eval.privileged.observe import hold_rgb, render_nominal
from aefd.eval.privileged.occupancy import nearest
from aefd.eval.privileged.pixels import wrist_difference
from aefd.eval.privileged.prefix import activate
from aefd.eval.privileged.prefix import audit as audit_prefix
from aefd.eval.privileged.prefix import replay as replay_text
from aefd.eval.privileged.profiles import landmarks, metric
from aefd.eval.privileged.progression import points, scores, wire_images
from aefd.eval.privileged.recovery import failure_bands, paired_ranks, recovery
from aefd.eval.privileged.recovery import join as join_support
from aefd.eval.privileged.retrieval import decide, digest, effective, jaccard, rank, routed
from aefd.eval.privileged.rollout import (
    ReplayPixelsError,
    compose,
    intervention,
    observed_step,
    paired_query,
    prompt_for,
    transfer,
    verify,
)
from aefd.eval.privileged.routing import candidates, consensus, decisions, replay_sources
from aefd.eval.privileged.run import predict_triples
from aefd.eval.privileged.setup import digest as image_hash
from aefd.eval.privileged.signals import compare_on_fm_path, distribution, metrics, sign_gap
from aefd.eval.privileged.stages import markers
from aefd.eval.privileged.stats import (
    Clusters,
    branch_sensitivity,
    e2,
    matched_histories,
    records,
    reproducibility,
    transfer_between_seeds,
)
from aefd.eval.privileged.support import all_positions
from aefd.eval.privileged.touch import at_contact, probe_values, report
from aefd.eval.privileged.transfer import shifts
from aefd.eval.privileged.transitions import informative
from aefd.eval.privileged.utility import concentration, first_chunk
from aefd.eval.privileged.verify_tables import check_controls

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


def test_outer_angles_exclude_the_boundary_and_prior_samples():
    ids = [{"uid": k} for k in range(5)]
    poses = [{**r, "swing_deg": 44 + i} for i, r in enumerate(ids)]
    base = [ids[3]]
    full = extension(base, {("camera", 1, 2): ids}, poses)
    assert full[:1] == base
    assert len(base) == 1
    assert [r["uid"] for r in full[1:]] == [2, 4]
    assert all(r["population"] == r["sample"] == 2 and r["split"] == "edge" for r in full[1:])


def test_angle_contrast_requires_coverage_in_both_ranges_within_task():
    base = {"suite": "s", "task": "a", "track": "camera", "twist_deg": -6, "subtype": "orbit_z"}
    low = dict(base, swing_deg=45, fm30_p=1, fm30_c=0)
    high = dict(base, swing_deg=46, fm30_p=0, fm30_c=1)
    rows = [low, high, dict(high, task="b"), dict(high, task="c", subtype="orbit_2d")]
    assert list(groups(low)) == ["orbit_z", "swing<=45", "twist<=6"]
    results = list(angle_contrasts(rows, "primary"))
    # A checkpoint in the first block alone cannot define a pooled contrast.
    partial = [dict(low, sd20_p=0, sd20_c=1), *rows[1:]]
    assert list(angle_contrasts(partial, "primary")) == results
    assert [r["tasks"] for r in results] == [1, 1]
    assert [r["pp"] for r in results] == [200, 200]


def test_angle_policy_contrast_keeps_the_same_tasks_and_weights_in_both_views():
    base = {"suite": "s", "track": "camera", "subtype": "orbit_z", "sd30_p": 1, "sd30_c": 1}
    low = dict(base, task="a", swing_deg=45, fm30_p=1, fm30_c=0)
    high = dict(base, task="a", swing_deg=46, fm30_p=0, fm30_c=1)
    # In task A the SD-FM difference rises by one on P and falls by one on C.
    # Task B has no change. Duplicating A or adding an unmatched task cannot alter their weights.
    rows = [low, high, high, dict(low, task="b"), dict(low, task="b", swing_deg=50), dict(high, task="c")]
    out = {r["view"]: r["pp"] for r in angle_contrasts(rows, "reserve") if r["model"] == "sd30-fm30"}
    assert out == {"p": 50, "c": -50, "c-p": -100}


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
    for v in ("both", "text", "redraw_text", "redraw_both"):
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


def test_only_an_isolated_render_mismatch_can_be_retried():
    original = {"physics": ["a"], "wrist": ["b"]}
    with pytest.raises(ReplayPixelsError):
        verify({"physics": "a", "wrist": "c"}, original, 0, "example")
    with pytest.raises(RuntimeError, match="physics") as caught:
        verify({"physics": "d", "wrist": "c"}, original, 0, "example")
    assert not isinstance(caught.value, ReplayPixelsError)


def test_front_recheck_retries_pixels_only_and_rejects_state_changes_on_both_sides(monkeypatch):
    before = ("physics", "controller", "rng")
    live = np.zeros((3, 3, 3), dtype=np.uint8)
    other = live.copy()
    other[0, 0, 0] = 1
    monkeypatch.setattr(observe, "state_keys", lambda env: env.state)
    monkeypatch.setattr(observe, "camera", lambda env: env.pose)
    env = SimpleNamespace(state=before, pose=1)
    observe.check_restored(env, before, 1, live, live.copy, "case", 7)
    with pytest.raises(ReplayPixelsError, match="case replan 7 channels=1 max=1"):
        observe.check_restored(env, before, 1, live, other.copy, "case", 7, limit=2)
    frames = iter((other, other, live.copy()))
    assert observe.check_restored(env, before, 1, live, lambda: next(frames), "case", 7, limit=2) is None
    assert not live.any()
    with pytest.raises(RuntimeError, match="camera") as err:
        observe.check_restored(env, before, 2, live, lambda: pytest.fail("should not render"), "case", 7)
    assert not isinstance(err.value, ReplayPixelsError)

    def changes_rng():
        env.state = (*before[:2], "new")
        return other

    with pytest.raises(RuntimeError, match="rng") as err:
        observe.check_restored(env, before, 1, live, changes_rng, "case", 7)
    assert not isinstance(err.value, ReplayPixelsError)


def test_first_matching_start_is_outcome_blind_and_does_not_cover_up_physics_drift():
    base = {k: np.array([1, 2]) for k in PREFIX}
    first = dict(base, success=False, wrist=[3, 2], clean=[7, 2], perturbed=[8, 2])
    exact = dict(base, success=False, wrist=[1, 9])
    another = dict(base, success=True)
    assert first_matching_start(base, [first, exact, another]) == 1
    assert first_matching_start(base, [exact, another]) == 0
    with pytest.raises(ValueError, match="Missing exact"):
        first_matching_start(base, [first])
    with pytest.raises(ValueError, match="outside"):
        first_matching_start(base, [dict(first, physics=[3, 2]), exact])
    with pytest.raises(ValueError, match="identical wrist"):
        first_matching_start(base, [dict(first, wrist=[1, 2]), exact])


def test_nested_control_verification_matches_units_and_durations_in_any_order():
    source = [{"uid": "a", "fm30_p_steps": "95"}, {"uid": "b", "fm30_p_steps": "90"}]
    a, b = ({"uid": "a", "steps": "95"}, {"uid": "b", "steps": "90"})
    cols = {"steps": "fm30_p_steps"}
    check_controls(source, [b, a], {"a", "b"}, cols)
    with pytest.raises(ValueError, match="control IDs"):
        check_controls(source, [a, a], {"a", "b"}, cols)
    with pytest.raises(ValueError, match="control for b in steps"):
        check_controls(source, [dict(b, steps="95")], {"b"}, cols)


def test_camera_null_rerender_must_match_the_original_control_through_termination():
    ref = {k: np.arange(3) for k in (*PREFIX, "actions", "normalized")}
    ref.update(step=np.array([0, 5, 10]), contacts=np.arange(16), measured=np.arange(16),
               terminal="end", end_state=[1], success=0)
    exact = dict(ref, auxiliary=ref["clean"])
    # First different wrist and policy inputs at decision 1, then changed
    # action and state. The original happens to succeed while the control failed.
    initial = dict(exact, wrist=[0, 9, 2], clean=[0, 7, 2], auxiliary=[0, 7, 2], actions=[0, 4, 5],
                   physics=[0, 1, 8], success=1)
    assert first_matching_null(ref, [initial, exact, exact], "clean") == 1
    with pytest.raises(ValueError, match="Missing exact"):
        first_matching_null(ref, [initial], "clean")
    with pytest.raises(ValueError, match="Unmatched wrist"):
        first_matching_null(ref, [dict(initial, actions=[8, 4, 5]), exact], "clean")
    with pytest.raises(ValueError, match="Changed replay prefix"):
        first_matching_null(ref, [dict(initial, measured=np.zeros(16)), exact], "clean")
    with pytest.raises(ValueError, match="changed pixels"):
        first_matching_null(ref, [initial, exact], "perturbed")
    with pytest.raises(ValueError, match="identical wrist"):
        first_matching_null(ref, [dict(exact, terminal="changed"), exact], "clean")


def test_wrist_rerender_requires_exact_raw_hash_and_unchanged_state(monkeypatch):
    monkeypatch.setattr(observe, "state_keys", lambda env: tuple(env))
    initial = np.array([1, 2, 3], np.uint8)
    exact = np.array([1, 3, 3], np.uint8)
    target = observe.digest(exact)
    frames = iter([initial, initial, exact, exact])
    assert observe.repeat_wrist([], frames.__next__, target, "uid", 4, limit=2) is exact
    assert observe.repeat_wrist([], frames.__next__, target, "uid", 4) is exact
    exhausted = observe.repeat_wrist([], lambda: initial, target, "uid", 4, limit=3)
    with pytest.raises(ReplayPixelsError):
        verify({"wrist": observe.digest(exhausted)}, {"wrist": [target]}, 0, "uid")
    state = [0]

    def bad_sensor():
        state[0] += 1
        return exact if state[0] == 2 else initial

    with pytest.raises(RuntimeError, match="changed simulator"):
        observe.repeat_wrist(state, bad_sensor, target, "uid", 4)


def test_cost_includes_saved_continuations_from_interrupted_runs_only(tmp_path):
    path = tmp_path / "continue_incomplete_a.log"
    path.write_text(
        "planned Namespace(model='fm30', views=['p', 'motion'], phase='e2', split='primary', seed=3, "
        "gpu=0, workers=8) total 10 missing 8\nloading fm30 abc\norder and padding checks 123\n"
        f"matched wrist s-1 2 17 2 1 {'a' * 64} {'b' * 64}\n"
        f"matched front s-1 2 3 1 1 {'c' * 64} {'d' * 64}\n"
        "ready fm30 40.0 s\nepisode 3 fm30 p s-1 2 19 5.67\nepisode 5 fm30 motion s-1 2 25 1.23\nTraceback\n"
    )
    row = job(path, {"fm30": {"sha256": "abc"}})
    assert row["episodes"] == 2
    assert row["steps_including_replay"] == 44
    assert row["saved_queries"] == 8
    assert row["wrist_matches"] == 1
    assert row["wrist_extra_renders"] == 17
    assert row["wrist_max_changed_channels"] == 2
    assert row["front_matches"] == 1
    assert row["front_extra_renders"] == 3
    assert row["front_max_changed_channels"] == 1
    assert row["wall_s"] is None
    path.write_text(path.read_text().removesuffix("Traceback\n"))
    with pytest.raises(ValueError, match="interrupted worker"):
        job(path, {"fm30": {"sha256": "abc"}})
    path.with_suffix(".exit").write_text("143\n")
    assert job(path, {"fm30": {"sha256": "abc"}}) == row
    path.with_suffix(".exit").write_text("0\n")
    with pytest.raises(ValueError, match="interrupted worker"):
        job(path, {"fm30": {"sha256": "abc"}})


def test_interleaved_worker_output_requires_distinct_complete_spans_and_exact_queries(tmp_path):
    path = tmp_path / "example.log"
    text = (
        "planned Namespace(model='fm30', views=['p', 'c'], phase='e1', split='reserve', seed=3, "
        "gpu=1, workers=8) total 2 missing 2\nloading fm30 abc\norder and padding checks 123\n"
        "ready fm30 40.0 s\nepisode 7 fm30 p libero_goal-1653 None 231episode  648.59\n"
        " fm30 c libero_spatial-1668 None 220 50.107\nserved 91 queries\ncomplete 2 wall_seconds 101.5\n"
    )
    pins = {"fm30": {"sha256": "abc"}}
    path.write_text(text)
    result = job(path, pins)
    assert result["steps_including_replay"] == 451
    assert result["queries"] == result["saved_queries"] == 91
    for change in [
        text.replace("91 queries", "92 queries"),
        text.replace("c libero_spatial-1668", "p libero_goal-1653"),
        text.replace("None 220", "None missing"),
    ]:
        path.write_text(change)
        with pytest.raises(ValueError, match="episode accounting"):
            job(path, pins)


def test_probe_accounting_splits_cumulative_time_and_counts_only_measured_states(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (tmp_path / "branches.csv").write_text("uid\na\nb\n")
    for name in ("fm30", "sd30", "released", "fm20", "sd20"):
        n = 1 if name == "fm30" else 2
        text = f"device 0 {name} 32\nready {name} 2.0 s\n{n} branches 4.0 s\n"
        (logs / f"field_{name}.log").write_text(text)
        if name == "fm30":
            (logs / "fields_sample.log").write_text(text)
    (logs / "progression.log").write_text("landmarks 3 5.0\ndone fm30 8.2\ndone sd30 10.7\n")
    (logs / "descriptors.log").write_text("fm20 2 matched 3.1 s\nfm30 2 matched 4.0 s\n")
    for model in ("fm30", "sd30"):
        (logs / f"coupling_{model}.log").write_text(f"{model} 2 verified 3.1 s\n")
    for split in ("primary", "reserve"):
        (logs / f"touch_{split}.log").write_text("complete 3 3.0 s\n")
        (tmp_path / f"touch_{split}.csv").write_text("uid,step\na,\nb,0\nc,10\n")
    records = list(probe_cost(tmp_path, tmp_path))
    assert sum(r["sampled_chunks"] for r in records[:6]) == 2 * 5 * 2 * 33
    assert sum(r["measured_s"] for r in records[6:9]) == pytest.approx(10.7)
    assert records[9]["sampled_chunks"] == 96
    assert records[11]["sampled_chunks"] == 144
    assert records[-1]["sampled_chunks"] == 54
    (tmp_path / "branches.csv").write_text("uid\na\nb\nc\n")
    with pytest.raises(ValueError, match="Incomplete field count"):
        list(probe_cost(tmp_path, tmp_path))


def test_observe_osc_reads_the_actual_step_once_and_restores_controller_on_error():
    class Controller:
        use_delta = True
        use_ori = True
        impedance_mode = "fixed"

        def scale_action(self, delta):
            return 0.5 * np.clip(delta, -1, 1)

    controller = Controller()
    env = SimpleNamespace(robots=[SimpleNamespace(controller=controller)])
    command = [-2, -1, 0, 0.1, 1, 1.5, -1]
    result = object()

    def step(given):
        assert given is command
        np.testing.assert_array_equal(controller.scale_action(given[:6]), [-0.5, -0.5, 0, 0.05, 0.5, 0.5])
        return result

    env.step = step
    records = []
    assert observed_step(env, command, records) is result
    assert "scale_action" not in vars(controller)
    assert len(records) == 1
    np.testing.assert_array_equal(records[0][0], command[:6])
    np.testing.assert_array_equal(records[0][1], controller.scale_action(command[:6]))
    env.step = lambda _: 1 / 0
    with pytest.raises(ZeroDivisionError):
        observed_step(env, command, records)
    assert "scale_action" not in vars(controller)
    env.step = lambda _: None
    with pytest.raises(ValueError, match="exactly one"):
        observed_step(env, command, records)


def test_velocity_pair_checks_both_controls_and_all_replan_masks(monkeypatch):
    from aefd.eval import cluster

    calls = []
    data = np.repeat(np.arange(3), 2)[:, None, None] * np.ones((6, 10, 14))
    monkeypatch.setattr(cluster, "send", lambda _, batch: calls.extend(batch))
    monkeypatch.setattr(cluster, "receive", lambda _: data)
    args = (None, "P", "C", "state", "command", 42, 2)
    mixed = paired_query(*args, initial=True)
    assert [(q[0], q[4]) for q in calls] == [(v, i) for i in (2, 0, 7) for v in ("P", "C")]
    assert np.array_equal(mixed, data[::2])
    base = {k: np.array([1]) for k in PREFIX}
    sources = [dict(base, normalized=np.full((1, 10, 7), i), actions=np.full((1, 10, 7), i)) for i in (1, 2)]
    z = dict(base, flow_mask=np.array([2, 2]), flow_controls=mixed[1:], actions=np.zeros((2, 10, 7)))
    verify_coupled("redraw_flow_back", z, sources)
    with pytest.raises(ValueError, match="mask"):
        verify_coupled("redraw_flow_front", z, sources)
    with pytest.raises(ValueError, match="prediction"):
        verify_coupled("redraw_flow_back", z, sources[::-1])
    data[1, 0, 0] = -1
    with pytest.raises(ValueError, match="final state"):
        paired_query(*args, initial=True)


def test_velocity_pair_accounting_includes_both_field_calls_and_initial_controls(tmp_path):
    path = tmp_path / "velocity.log"
    path.write_text(
        "planned Namespace(model='fm30', views=['redraw_flow_front'], phase='e2', split='primary', seed=3, "
        "gpu=1, workers=4) total 1 missing 1\nloading fm30 abc\norder and padding checks 123\n"
        "ready fm30 40.0 s\npaired velocity masks verified 8\n"
        "episode 0 fm30 redraw_flow_front s-2 1 15 3.0\nserved 8 queries\ncomplete 1 wall_seconds 51.0\n"
    )
    assert job(path, {"fm30": {"sha256": "abc"}})["saved_queries"] == 8
    path.write_text(path.read_text().replace("masks verified 8", "masks verified 7"))
    with pytest.raises(ValueError, match="sampler"):
        job(path, {"fm30": {"sha256": "abc"}})


def test_euler_switch_follows_the_hybrid_trajectory_including_nonexecuted_actions():
    torch = pytest.importorskip("torch")
    assert np.bincount(output_groups().ravel()).tolist() == [0, 35, 35, 0, 250]
    calls = []

    def p(x, t):
        calls.append(t.item())
        v = torch.zeros_like(x)
        v[:, 0, 0] = x[:, -1, 0]
        return v

    def c(x, t):
        v = p(x, t)
        v[:, -1, 0] = 1.0
        v[:, :, 7:] = 2.0
        return v

    z = integrate(p, c, torch.zeros(1, 10, 32), torch.arange(10))
    assert len(calls) == (2 + 6 * 2) * 10
    assert z[0, 1, 0, 0].item() == 0
    assert z[0, 2, 0, 0].item() == pytest.approx(0.45)
    assert z[0, 2, 0, 0] == z[0, 7, 0, 0]
    assert z[0, 4, 0, 0].item() == 0
    assert z[0, 4, 0, 7].item() == pytest.approx(-2)


def test_coupling_tables_separate_noise_and_signs_from_continuous_movements():
    x = np.zeros((9, 8, 10, 32))
    x[:, 7, :5, :6] = 2
    x[:, 1, :5, :6] = 1
    x[1:, 7, 0, 6] = 1
    rows = list(observations(x, x[..., :7]))
    branches = [{"uid": k, "branch": 3, "suite": "a", "task": k, "track": k} for k in ("camera", "sensor")]
    data = [{**r, **m, "model": model} for m in branches for model in ("fm30", "sd30") for r in rows]
    scores = {
        (r["draw"], r["part"]): r
        for r in coupling_summary(branches, data)
        if r["mask"] == "front" and r["track"] == "combined" and r["model"] == "fm30"
    }
    assert scores["fresh", "command"]["from_c_pct"] == 25
    assert scores["original", "sign"]["from_c_pct"] is None
    assert scores["fresh", "sign"]["from_c_pct"] == 100
    assert float(scores["fresh", "sign"]["full"]) == 16
    with pytest.raises(ValueError, match="Incomplete coupling"):
        list(coupling_summary(branches, data[1:]))


def test_contact_ratio_has_a_matching_denominator_and_requires_a_switch():
    record = {"p": "0", "late": "1", "step": "0", "paired_mse": "2", "redraw_mse": "1", "ratio": "2"}
    assert probe_values(record)["ratio"] == 2
    for changed in ({"redraw_mse": "0"}, {"ratio": "1"}, {"ratio": "nan"}, {"paired_mse": "-2", "ratio": "-2"}):
        with pytest.raises(ValueError, match="ratio"):
            probe_values({**record, **changed})
    with pytest.raises(ValueError, match="without a switch"):
        probe_values(dict(record, step=""))
    missing = dict(record, step="", paired_mse="", redraw_mse="", ratio="")
    with pytest.raises(ValueError, match="without a switch"):
        probe_values(missing)
    assert probe_values(dict(missing, late="0"))["ratio"] is None


def test_contact_rule_uses_fixed_ratio_and_keeps_missing_queries_in_the_denominator():
    rows = [
        {
            "p": p,
            "late": late,
            "ratio": ratio,
            "paired_mse": ratio,
            "track": "camera",
            "suite": "s",
            "task": "a",
            "population": 4,
        }
        for p, late, ratio in ((0, 1, 2.0), (1, 0, 1.0), (0, 1, 0.5), (1, 1, None))
    ]
    pairs, ranks = report(rows)
    assert ranks[1]["pp"] == 50
    assert ranks[1]["eligible_failures"] == 2
    assert pairs[1]["n"] == 4
    assert pairs[1]["available"] == 3
    assert pairs[1]["selected"] == 1
    assert pairs[1]["win"] == 1
    assert pairs[1]["loss"] == 0
    assert pairs[2]["win"] == pairs[2]["loss"] == 1


def test_matched_history_sensitivity_keeps_unmatched_failures_out_of_both_means():
    rows = [
        {
            "uid": uid,
            "match_to": parent,
            "original_success": str(int(uid != parent)),
            "split": "reserve",
            "seed": "1",
            "track": "camera",
            "suite": "s",
            "task": "t",
            "fm30_redraw": str(p),
            "fm30_redraw_c": str(c),
            "fm30_redraw_c_steps": "90",
        }
        for uid, parent, p, c in [("a", "a", 0, 1), ("a", "a", 1, 1), ("b", "a", 1, 0), ("c", "c", 0, 1)]
    ]
    x, y = matched_histories(rows)
    assert (x["track"], y["track"]) == ("camera", "combined")
    assert x["pairs"] == 1
    assert x["failure_pp"] == 50
    assert x["control_pp"] == -100
    assert x["difference_pp"] == 150
    assert x["control_loss"] == 1
    assert x["failure_win"] == 1
    with pytest.raises(ValueError, match="control assignment"):
        list(matched_histories([*rows, dict(rows[2], match_to="c")]))
    with pytest.raises(ValueError, match="same task"):
        list(matched_histories([*rows, dict(rows[2], task="u")]))


def test_geometry_ranks_keep_identical_pairs_and_separate_command_from_reference_state():
    base = {"track": "camera", "suite": "suite", "task": "t", "uid": "u", "original_success": "0"}
    points = [
        dict(base, success=y, touch_hand=h, touch20_hand=h, touch_absolute=a, touch20_absolute=b)
        for y, h, a, b in [("0", 1, 1, 95), ("1", 0, 1, 10), ("1", 5, 2, "")]
    ]
    ranks = {r["measure"]: r["pp"] for r in paired_ranks(points)}
    assert ranks["touch_hand"] == 100
    assert ranks["absolute_change"] == ranks["change_difference"] == 50
    cases = [dict(base, branch=j, fm30_redraw="0", fm30_redraw_c="1", fm30_redraw_c_steps="200") for j in ("12", "6")]
    state = [
        {"uid": "u", "branch": j, "absolute_percentile": p, "arm": "fm30_p", "success": "0"}
        for j, p in (("12", "96"), ("6", "95"))
    ]
    joined = list(join_support(cases, state))
    assert [(r["when"], r["band"]) for r in joined] == [("earlier", "within"), ("later", "above")]
    assert all(row["win"] == 1 and row["lo"] is None for row in recovery(joined))
    with pytest.raises(ValueError, match="Unmatched"):
        list(join_support(cases, state[::-1]))


def test_failure_band_comparison_uses_shared_tasks_tracks_and_remaining_time():
    def row(task, band, outcome, j=10, track="camera", steps=200):
        return {
            "suite": "s", "task": task, "branch": j, "track": track, "fm30_p_steps": steps,
            "original_success": "0", "band": band, "fm30_redraw": "0", "fm30_redraw_c": outcome,
            "fm30_redraw_motion": outcome, "fm30_redraw_delta": outcome, "fm30_redraw_absolute": outcome,
        }

    # In A the first clock has two within-band wins and no above-band win.
    # At the other clock there is no effect. Task B has no effect at either distance.
    rows = [row("a", "within", 1), row("a", "within", 1), row("a", "above", 0),
            row("a", "within", 0, 20), row("a", "above", 0, 20),
            row("b", "within", 0), row("b", "above", 0)]
    rows += [row("c", "within", 1), row("c", "above", 0, track="sensor"),
             row("d", "within", 1), row("d", "above", 0, steps=300),
             row("e", "within", 1), dict(row("e", "above", 0), original_success="1"),
             row("a", "unmeasured", 1)]
    out = {r["match"]: r for r in failure_bands(rows) if r["intervention"] == "fm30_redraw_motion"}
    assert out["all"]["tasks"] == 5
    assert out["task"]["tasks"] == 4
    m = out["task_track_time"]
    assert (m["tasks"], m["cells"], m["within_n"], m["above_n"]) == (2, 3, 4, 3)
    assert m["within_minus_above_pp"] == 25
    assert (m["lo"], m["hi"], m["valid_draws"]) == (0, 50, 20000)
    one = list(failure_bands(rows[:3]))
    assert all(r["lo"] is None and r["hi"] is None for r in one)
    assert not list(failure_bands(rows[:2]))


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


def test_controlled_fields_are_evaluated_at_the_perturbed_coordinates():
    # A clean field with varying state response can go in the opposite direction off the reference path.
    p = np.zeros((10, 10, 32))
    c = np.zeros_like(p)
    c[:, :5, :6] = 2
    on_p = c.copy()
    on_p[:, :5, :6] = -1
    samples = np.zeros((3, 10, 7))
    data = {
        "vp": p,
        "vc": c,
        "vc_on_p": on_p,
        "xp": p[0],
        "xc": -c[0],
        "draw_p": samples,
        "draw_c": samples,
        "cmd_p": samples,
        "cmd_c": samples,
        "times": np.arange(10, 0, -1) / 10,
    }
    curve, summary = metrics(data)
    assert len(curve) == 10
    assert curve[0]["front_motion"] == 1
    assert curve[-1]["back_motion"] == 0
    assert summary[0]["direct_dot_endpoint"] == -2
    assert summary[0]["path_response_mse"] == 9
    data["xc"] = c[0]
    with pytest.raises(ValueError, match="Euler"):
        metrics(data)


def test_noise_coupling_can_change_every_sign_without_changing_the_marginal():
    x = np.array([[1.0, -1.0], [-1.0, 1.0]])
    result = sign_gap(x, -x)
    assert result["flip"] == 1
    assert result["close_gap"] == 0
    constant = distribution(x, x + 2.0)
    assert constant["mean_shift_sq"] == 4.0
    assert constant["paired_var"] == 0.0
    assert constant["redraw_mse"] == 4.0
    draw = distribution(x, -x)
    assert draw["mean_shift_sq"] + draw["paired_var"] == draw["paired_mse"]
    # A finite-sample unbiased estimate can be negative. Clipping it would introduce bias.
    assert draw["mean_shift_sq"] < 0


def test_field_identity_and_view_components_only_use_fm_coordinates():
    base = np.zeros((10, 10, 7))
    common = {"path_p": base, "times": np.arange(10)}
    fm = {**common, "vp": base, "vc_on_p": base + 1}
    other = {**common, "vp_on_fm": base + 3, "vc_on_fm": base + 2, "vp": base + 1000}
    first = compare_on_fm_path(fm, other)[0]
    assert first["total_mse"] == 4
    assert first["candidate_view_dot_total"] == -2
    assert first["fm_view_dot_same_view"] == 3
    assert first["fm_view_dot_candidate_view"] == -1
    with pytest.raises(ValueError, match="Mismatched sampler"):
        compare_on_fm_path(fm, dict(other, path_p=base + 1))


def test_repeated_branches_do_not_inflate_task_or_episode_count(tmp_path):
    path = tmp_path / "e2.csv"
    rows = [
        {
            "suite": "s",
            "task": "a",
            "uid": "1",
            "seed": 2,
            "branch": j,
            "track": "camera",
            "original_success": 0,
            "fm30_p": 0,
            "fm30_c": int(j == 2),
            "fm30_p_steps": 220,
            "fm30_c_steps": 220,
        }
        for j in (1, 2)
    ]
    write_csv(path, rows)
    rates, pairs = e2([path])
    assert rates[0]["episodes"] == pairs[0]["tasks"] == 1
    assert pairs[0]["n"] == 2
    assert pairs[0]["rescue_pct"] == 50
    assert pairs[0]["episodes_won"] == 1
    assert pairs[0]["delete_one_task_min_pp"] is None
    for i, row in enumerate(rows):
        for arm, result in (("grip", 0), ("motion", i), ("one", 1 - i), ("delayed", i)):
            row[f"fm30_redraw_{arm}"] = result
            row[f"fm30_redraw_{arm}_steps"] = 220
    write_csv(path, rows)
    _, contrasts = e2([path])
    pooled = {(r["baseline"], r["intervention"]): r for r in contrasts if r["track"] == "combined"}
    motion = pooled["fm30_redraw_grip", "fm30_redraw_motion"]
    timing = pooled["fm30_redraw_one", "fm30_redraw_delayed"]
    assert (motion["win"], motion["loss"], motion["pp"]) == (1, 0, 50)
    assert (timing["win"], timing["loss"], timing["pp"]) == (1, 1, 0)
    assert timing["episodes_both_directions"] == timing["episodes"] == timing["tasks"] == 1
    rows[1]["fm30_p"] = 1
    write_csv(path, rows)
    with pytest.raises(ValueError, match="Control"):
        e2([path])


def test_one_history_can_have_opposing_flips_and_two_wins():
    rows = [{"seed": 9, "uid": u, "suite": "s", "task": u} for u in "aabb"]
    v = branch_sensitivity(rows, [0, 0, 1, 0], [1, 1, 0, 1])
    assert v["episodes_won"] == 2
    assert v["episodes_lost"] == v["episodes_both_directions"] == 1
    assert v["delete_one_task_min_pp"] == 0
    assert v["delete_one_task_max_pp"] == 100


def test_goals_are_balanced_over_the_same_physical_scene():
    rows = rows_for(DOCS)
    assert len(rows) == 60
    assert len({r["uid"] for r in rows}) == len({r["task_id"] for r in rows}) == 60
    assert len({frozenset(r["items"].split("|")) for r in rows}) == 10
    assert sum(r["requested"] == r["default"] for r in rows) == 10
    assert set(Counter(r["requested"] for r in rows).values()) == {6}
    for scene in {r["scene"] for r in rows}:
        group = [r for r in rows if r["scene"] == scene]
        assert len({r["source"] for r in group}) == 1
        assert {r["requested"] for r in group} == set(group[0]["items"].split("|"))


def test_fresh_action_continuations_stay_matched_after_an_identical_prefix():
    for j in (12, 13):
        key = seed_for(SEED, "a", "action", j)
        fresh = seed_for(SEED + 1, "a", "action", j)
        assert key != fresh
        assert intervention("p", j, 12, SEED, "a") == (False, key)
        assert intervention("c", j, 12, SEED, "a") == (True, key)
        assert intervention("one", j, 12, SEED, "a") == (j == 12, key)
        assert intervention("delayed", j, 12, SEED, "a") == (j > 12, key)
        assert intervention("redraw", j, 12, SEED, "a") == (False, fresh)
        assert intervention("redraw_c", j, 12, SEED, "a") == (True, fresh)
        assert intervention("redraw_text", j, 12, SEED, "a") == (False, fresh)
        assert intervention("redraw_both", j, 12, SEED, "a") == (True, fresh)
        assert intervention("redraw_one", j, 12, SEED, "a") == (j == 12, fresh)
        assert intervention("redraw_delayed", j, 12, SEED, "a") == (j > 12, fresh)
    with pytest.raises(ValueError, match="continuation"):
        intervention("one", 12, None, SEED, "a")


def test_only_the_second_action_may_differ_after_a_matched_chunk():
    reference = {k: np.arange(3) for k in ("normalized", "actions", *PREFIX)}
    reference.update(measured=np.arange(26), contacts=np.arange(26))
    trace = dict(reference, actions=np.array([0, 8, 9]), physics=np.array([0, 1, 99]))
    verify_first_chunk(trace, reference, 2)
    with pytest.raises(ValueError, match="post-chunk wrist"):
        verify_first_chunk(dict(trace, wrist=np.array([0, 2, 2])), reference, 2)
    trace["physics"][1] = 42
    with pytest.raises(ValueError, match="post-chunk physics"):
        verify_first_chunk(trace, reference, 2)
    last = {k: v[:1] for k, v in reference.items()}
    last.update(terminal="ok", end_state=7, success=False)
    with pytest.raises(ValueError, match="terminal success"):
        verify_first_chunk(last, dict(last, success=True), 2)


@pytest.mark.parametrize("view", ["motion", "grip", "redraw_motion", "redraw_grip"])
def test_crossing_current_commands_cannot_diverge_before_a_changed_gripper_sign(view):
    data = np.ones((2, 2, 10, 14))
    data[:, 1] *= 2
    # An opposite sign in the unexecuted tail must not trigger a switch.
    data[:, 1, 7, -1] = -1
    idx = int(view.endswith("motion"))
    n, c = compose(view, data)
    for group in (n, c):
        assert np.all(group[:, :5, 6] == 2 - idx)
        assert np.all(group[:, :, :6] == idx + 1)
    base = {k: np.arange(2) for k in PREFIX}
    base.update(measured=np.arange(16), contacts=np.arange(16), terminal=1, end_state=0, success=True)
    sources = [dict(base, normalized=data[:, i, :, :7], actions=data[:, i, :, 7:]) for i in range(2)]
    trace = dict(base, candidates=data, normalized=n, actions=c)
    assert verify_channels(view, trace, sources, 1) == (None, 0)
    trace["success"] = False
    with pytest.raises(ValueError, match="Changed terminal"):
        verify_channels(view, trace, sources, 1)
    data[1, 0, 2, -1] = -1
    trace["normalized"], trace["actions"] = compose(view, data)
    assert verify_channels(view, trace, sources, 1) == (7, 1)
    trace["wrist"] = np.array([0, 5])
    with pytest.raises(ValueError, match="Changed state"):
        verify_channels(view, trace, sources, 1)


def test_first_and_later_success_interaction_uses_whole_paired_outcomes():
    y = np.array([[0, 0, 0, 1], [0, 0, 1, 1], [0, 1, 1, 0]], dtype=np.uint8)
    results = contrasts(y)
    np.testing.assert_array_equal(results["interaction"], [1, 0, -2])
    np.testing.assert_array_equal(results["a_at_1"], [1, 0, -1])
    np.testing.assert_array_equal(results["b_at_0"], [0, 1, 1])
    keys = ["fm30_redraw", "fm30_redraw_one", "fm30_redraw_delayed", "fm30_redraw_c"]
    rows = [
        dict(suite="s", track="sensor", task="foo", original_success="0", **dict(zip(keys, values, strict=True)))
        for values in y
    ]
    effects, counts = summarize(rows, keys, branches=True)
    assert len(effects) == 5
    assert effects[-1]["pp"] == pytest.approx(-100 / 3)
    assert {x["outcomes_00_10_01_11"] for x in counts} == {"0001", "0011", "0110"}
    assert all(x["tasks"] == 1 for x in counts)


def test_suffix_change_preserves_eight_way_pairing():
    arms = [m + "_" + k for m in ("fm20", "fm30") for k in ("p", "text", "c", "both")]
    rows = [
        dict(suite="s", task="foo", track="camera", population=10, **dict(zip(arms, outcomes, strict=True)))
        for outcomes in ("00010011", "01100001")
    ]
    # Differences are -1 and +3, both in the same task.
    assert suffix_change(rows, arms) == [
        {"track": "camera", "units": 2, "tasks": 1, "pp": 100.0, "lo": 100.0, "hi": 100.0}
    ]
    assert not suffix_change(rows, arms[:-1])


def test_view_gap_change_compares_sd_minus_fm_at_both_checkpoints_on_the_same_ids():
    row = {"suite": "s", "task": "a", "track": "camera", "population": 10}
    outcomes = {
        "fm20_p": 0, "fm20_c": 1, "sd20_p": 1, "sd20_c": 1,
        "fm30_p": 0, "fm30_c": 0, "sd30_p": 0, "sd30_c": 1,
    }
    # SD minus FM in clean gain goes from -1 to +1. A second ID has no change.
    rows = [{**row, **outcomes}, {**row, **dict.fromkeys(outcomes, 1)}]
    assert view_gap_change(rows, outcomes) == [
        {"track": "camera", "units": 2, "tasks": 1, "pp": 100.0, "lo": 100.0, "hi": 100.0}
    ]
    assert not view_gap_change(rows, set(outcomes) - {"sd20_c"})


def test_descriptor_matches_token_count_and_keeps_the_requested_task():
    def tokenize(text):
        return np.zeros(16), np.arange(16) < len(text.split())

    bare = "pick up"
    args = ("t", bare + " view 1 2", bare, [" view 1 2", " view 3", " view 4 5"])
    replacement, info = choose(*args, tokenize)
    assert replacement == bare + " view 4 5"
    assert info == {"uid": "t", "replacement": "view 4 5", "tokens": 5, "bare_tokens": 2, "choices": 1}
    with pytest.raises(ValueError, match="token-matched"):
        choose(*args[:3], args[3][:2], tokenize)
    with pytest.raises(ValueError, match="Truncated"):
        choose(*args, lambda s: (np.zeros(2), np.ones(2)))


def test_descriptor_action_differences_hold_the_other_factor_constant():
    values = np.array([[0, 1], [3, 7], [5, 9]], float)
    assert {k: (x, y) for k, x, y in descriptor_changes(values)} == {
        "numbers_p": (3, 5),
        "numbers_c": (6, 8),
        "image_only": (7, 1),
        "text_only": (7, 3),
        "image_bare": (1, 4),
        "image_other": (1, 4),
    }
    sensitivity = descriptor_sensitivity(np.array([4, 1, 0]), np.array([2, 1, 1]), np.array([0, 1, 1]))
    assert sensitivity == {
        "y_smaller": 1,
        "defined": 2,
        "median_ratio": 0.75,
        "delete_task_min": 0.5,
        "delete_task_max": 2,
    }


def test_first_decision_matches_fields_and_does_not_confuse_step_zero_with_no_flip():
    key = {"uid": "x", "branch": "2", "original_success": "0"}
    outcome = dict(**key, fm30_p="0", fm30_c="1", suite="A", task="B")
    clean = dict(**key, arm="fm30_c", success="1", first_motion_rms="0.4")
    clean.update(first_motion_divergence="", first_grip_divergence="0")
    fm = dict(**key, model="fm30", fm30_clean="1")
    parts = ["front_motion", "back_motion", "front_grip", "back_grip"]
    fields = [dict(**fm, k=str(i), **dict.fromkeys(parts, str(i))) for i in range(10)]
    summary = [dict(**fm, part=p, field_mse="4.5") for p in parts]
    (row,) = first_chunk([outcome], [clean], fields, summary)
    assert row["branches_with_grip_flip"] == 1
    assert row["motion_changed_at_step0"] == 0
    assert row["back_motion"] == 4.5
    with pytest.raises(ValueError, match="Duplicated"):
        list(first_chunk([outcome], [clean], fields + fields, summary))
    fields[0]["front_motion"] = "0.01"
    with pytest.raises(ValueError, match="time average"):
        list(first_chunk([outcome], [clean], fields, summary))


def test_concentration_deletes_whole_tasks_and_leaves_empty_weights_undefined():
    result = concentration([1, 5, 4], [1, 0, -1], ["a", "a", "b"])
    assert result["win_share"] == pytest.approx(0.1)
    assert result["loss_share"] == pytest.approx(0.4)
    assert result["signed"] == pytest.approx(-0.3)
    assert result["max_task"] == pytest.approx(0.6)
    assert result["delete_min"] == pytest.approx(-1)
    assert result["delete_max"] == pytest.approx(1 / 6)
    assert concentration([0], [1], ["a"])["signed"] is None
    assert concentration([1], [1], ["a"])["delete_min"] is None
    with pytest.raises(ValueError, match="weights"):
        concentration([-1], [1], ["a"])


def test_matching_must_use_all_positions_at_one_time_and_skip_the_held_out_demo():
    ref = np.array([[0, 0, 0, 0, 1, 0, 0], [2, 0, 0, 0, 0, 0, 0]], dtype=float)
    query = np.zeros((1, 7))
    np.testing.assert_allclose(nearest(query, ref), [[0, 1, 1]])
    np.testing.assert_allclose(nearest(query, ref, (np.array([1]), np.array([1, 2]))), [[2, 2, 2]])
    shifted = ref.copy()
    shifted[:, (0, 4)] += 7
    assert nearest(shifted, ref)[0, 2] == 0
    with pytest.raises(ValueError, match="No eligible"):
        nearest(query, ref, (np.array([1]), np.array([1, 1])))


def test_clock_offset_sign_and_no_temporal_wrap():
    frames = np.arange(11).reshape(-1, 1)
    assert clock_scores(frames, frames + 1, range(2, 9))["min_offset"] == 1
    assert clock_scores(frames, frames, range(2, 9))["min_offset"] == 0
    with pytest.raises(ValueError, match="window"):
        clock_scores(frames, frames, [0, 3])
    actions = np.zeros((9, 7))
    actions[2, 0], actions[6, 0] = 0.5, 1.0
    actions[6:, 6] = 1
    assert informative(actions) == (2, 0.5)
    commands = np.repeat([-1.0, 1.0], 6)
    width = np.full(len(commands), 0.040)
    width[7:] = 0.039
    (close,) = reversals(commands, width)
    assert close[0] == "close"
    np.testing.assert_allclose(close[1], [0, 0, 0, 0, 1, 0, 0, 0, 0])
    commands[7] = -1
    assert not list(reversals(commands, width))


def test_two_view_shift_accounts_for_which_end_moved_and_the_change_in_perturbed_risk():
    rng = np.random.default_rng(SEED)
    p, c, q, d, y = rng.normal(size=(5, 2, 4, 6))
    move = shifts(p, c, q, d, y)
    np.testing.assert_allclose(2 * (move["common"] + move["differential"]), move["p_movement"] + move["c_movement"])
    np.testing.assert_allclose(move["gap_base"] - move["gap_next"], move["from_p"] + move["from_c"])
    np.testing.assert_allclose(move["delta_risk"], move["common_risk"] + move["differential_risk"])
    np.testing.assert_allclose(move["delta_risk"], ((q - y) ** 2 - (p - y) ** 2).mean(axis=(1, 2)))
    copied = shifts(p, c, c, c)
    np.testing.assert_allclose(copied["from_p"], copied["gap_base"])
    np.testing.assert_allclose(copied["from_c"], 0)
    translated = shifts(p, c, p + 1, c + 1)
    np.testing.assert_allclose(translated["differential"], 0, atol=1e-12)


def test_landmarks_stop_at_the_final_query_and_compare_within_task_and_track():
    profile = [{"contact": int(i >= 6)} for i in range(10)]
    assert landmarks(profile) == {"s0": 0, "s20": 4, "s40": 8, "s60": None, "touch": 6, "touch20": None}
    assert landmarks(profile[:5])["touch"] is None

    def point(value, task="same", track="camera"):
        return {"suite": "s", "task": task, "track": track, "touch_hand": value}

    matched = metric(
        [point(97), point(90), point(98, task="other")],
        [point(97), point(92), point(None), point(0, track="sensor")],
        "touch",
        "hand",
    )
    assert matched["active_failures"] == 3
    assert matched["eligible_failures"] == 2
    assert matched["active_successes"] == 3
    assert matched["pairs"] == 4
    assert matched["concordance_pct"] == 37.5


def test_only_a_non_target_distractor_changes_its_xy():
    state = np.zeros(110)
    for slot, lo in [(0, 10), (1, 24)]:
        placed = relocate_item(state, slot)
        np.testing.assert_array_equal(np.flatnonzero(placed != state), [lo, lo + 1])
        np.testing.assert_array_equal(placed[lo : lo + 2], PARK)
        with pytest.raises(ValueError, match="clearance"):
            relocate_item(placed, 1 - slot)
        rows = rows_for(DOCS, relocate=slot)
        assert len(rows) == 40
        assert {r["relocate"] for r in rows} == {slot}
        assert all(r["requested"] not in r["items"].split("|")[:2] for r in rows)
    with pytest.raises(ValueError, match="Only relocate"):
        rows_for(DOCS, relocate=0, swapped=True)


def test_moving_the_competitor_changes_the_interpretation_of_its_identity():
    base = {"phase": "objects", "default": "a", "requested": "b"}
    assert condition({**base, "usual_occupant": "b"}) == "other_usual"
    assert condition({**base, "usual_occupant": "a"}) == "elsewhere"
    row = {"seed": "7", "scene": "s", "model": "m", "occupant": "a", "requested": "b"}
    for label in ("original", "other", "clear"):
        row.update({f"{label}_{event}": "a" for event in ("contact", "lift", "deposit")})
    row["clear_deposit"] = "b"
    counts, comparisons = vacancy_table([row])
    clear = next(r for r in counts if r["case"] == "clear" and r["event"] == "contact")
    assert clear["old_location"] is None
    assert clear["relocated_usual_occupant"] == 1
    assert next(r for r in comparisons if r["event"] == "deposit")["win"] == 1


def test_contact_and_lift_do_not_credit_a_deposit():
    flags = np.array([[0, 0], [1, 0], [0, 3], [0, 3]])
    xyz = np.zeros((4, 2, 3))
    xyz[2, 1, 2] = 0.04
    inside = np.zeros_like(flags, dtype=bool)
    events = classify(["a", "b"], flags, xyz, inside)
    assert events["contact"] == "a"
    assert events["bilateral"] == events["lift"] == "b"
    assert events["lift_step"] == 2
    assert events["deposit"] == "none"
    inside[3] = True
    assert classify(["a", "b"], flags, xyz, inside)["deposit"] == "tie"


def test_swapping_positions_is_an_involution_and_does_not_change_other_state():
    state = np.zeros(110)
    state[10:59] = np.arange(49)
    state[10:59].reshape(7, 7)[:, 3:] = [1, 0, 0, 0]
    first = exchange(state)
    np.testing.assert_array_equal(np.flatnonzero(first != state), [10, 11, 24, 25])
    np.testing.assert_array_equal(exchange(first), state)
    xy = all_positions(state)
    moved = all_positions(first)
    axis = xy[0] - xy[2]
    assert project(xy[0], xy[2], axis) == 1
    assert project(moved[0], moved[2], axis) == -1
    state[60] = 0.04
    with pytest.raises(ValueError, match="stationary"):
        exchange(state)


def test_language_and_layout_manifests_are_separate_from_the_primary_draw():
    sets = [read(DOCS / name) for name in ("manifest.csv", "language.csv", "layout.csv")]
    assert len({r["uid"] for rows in sets for r in rows}) == sum(map(len, sets))
    language = [r for r in sets[1] if r["split"] == "primary"]
    assert len(language) == 320
    assert Counter(r["split"] for r in sets[1]) == {"primary": 320, "reserve": 631, "rest": 586}
    assert [r["order"] for r in sets[1]] == list(range(1537))
    membership = Counter((r["suite"], r["task"]) for r in sets[1])
    assert all(r["population"] == membership[r["suite"], r["task"]] for r in sets[1])
    assert {r["bank_match"] for r in language} == {"0"}
    assert sum(r["population"] / r["sample"] for r in language) == 1537
    assert Counter(r["subtype"] for r in sets[2]) == {"layout_add": 208, "layout_level": 195}
    assert all(prompt_for("different", r, "c") == r["canonical"] for r in language)


def test_closed_vocabulary_retrieval_uses_the_prompt_without_the_answer(tmp_path):
    bank = {"open": ["pull", "unlatch"], "close": ["push"]}
    guesses = rank(["push", "push", "unlatch", "unknown"], bank, jaccard)
    assert len(guesses) == 3
    predictions = {r["query_sha256"]: r for r in guesses}
    assert predictions[digest("push")]["prediction"] == "close"
    assert predictions[digest("unlatch")]["prediction"] == "open"
    assert predictions[digest("unknown")]["margin"] == 0
    assert rank(["unlatch", "unknown", "push"], bank, jaccard) == guesses
    write_csv(tmp_path / "gte_text.csv", guesses)
    rows = [{"uid": "1", "canonical": "open"}, {"uid": "2", "canonical": "close"}]
    shared = {"prompt": "push"}
    x, y = routed(tmp_path, rows, {"1": shared, "2": shared})
    assert effective(x, "retrieved") == "retrieved"
    assert effective(y, "retrieved") == "c"
    assert prompt_for("push", x, "retrieved") == prompt_for("push", y, "retrieved") == "close"
    assert effective(dict(y, choice="close"), "choice") == "c"
    assert effective(dict(x, choice="close"), "choice") == "retrieved"
    assert effective(dict(y, choice="open"), "choice") == "choice"
    write_csv(tmp_path / "choice_text.csv", [{"query_sha256": digest("push"), "prediction": "open"}])
    x, y = routed(tmp_path, rows, {"1": shared, "2": shared}, choice=True)
    assert x["other"] == y["other"] == "close"
    assert effective(y, "other") == "c"
    assert effective(x, "other") == "retrieved"
    assert prompt_for("push", x, "other") == "close"
    write_csv(tmp_path / "choice_text.csv", [{"query_sha256": digest("push"), "prediction": "third"}])
    with pytest.raises(ValueError, match="Invalid two-way"):
        routed(tmp_path, rows, {"1": shared, "2": shared}, choice=True)


def test_text_choice_cancels_a_preference_for_the_first_label():
    assert decide("x", "y", 10, 8)["prediction"] == decide("y", "x", 8, 10)["prediction"] == "x"
    assert decide("x", "y", 30, 28)["margin"] == 1
    assert decide("x", "y", 1, 1)["prediction"] == "x"
    with pytest.raises(ValueError, match="Invalid"):
        decide("x", "y", np.nan, 0)


def test_optical_swing_and_twist_preserve_axis_and_recompose():
    x, t = np.deg2rad([31.0, -42.0])
    s = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    z = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    rotation = s @ z
    a, b, angle, swing = split_rotation(rotation)
    np.testing.assert_allclose([angle, swing], [-42, 31])
    np.testing.assert_allclose(a, s, atol=1e-14)
    np.testing.assert_allclose(b, z, atol=1e-14)
    ref = {"xpos": [0, 0, 0], "xmat": s.ravel().tolist()}
    current = {"xpos": [1, 2, 3], "xmat": (s @ rotation).ravel().tolist()}
    for view, expected, position in (("swing", s @ s, current["xpos"]), ("twist", s @ z, ref["xpos"])):
        pose = camera_pose(current, ref, view)
        assert pose["xpos"] == position
        np.testing.assert_allclose(pose["xmat"], expected.ravel(), atol=1e-14)
    translated = dict(ref, xpos=current["xpos"])
    assert camera_pose(translated, ref, "swing") == translated
    assert camera_pose(translated, ref, "twist") == ref
    with pytest.raises(ValueError, match="antipodal"):
        split_rotation(np.diag([1, -1, -1]))


def test_native_progress_at_a_branch_cannot_see_later_contact_or_lift():
    data = {
        "items": np.array(["goal", "other"]),
        "target_count": 1,
        "finger_item": np.array([[0, 0], [0, 1], [3, 0], [1, 0]]),
        "height": np.array([[0, 0], [0, 0.04], [0.01, 0.04], [0.05, 0.04]]),
        "atoms": np.array([[0], [0], [0], [1]], dtype=bool),
        "alternatives": np.array([[0], [0], [1], [1]], dtype=bool),
    }
    early = markers(data, 1)
    assert early["first_contact"] == early["first_rise"] == "other"
    assert early["contact_step"] is early["rise_step"] is None
    assert early["alternative_placed"] == "none"
    end = markers(data, 3)
    assert end["contact_step"] == end["bilateral_step"] == 2
    assert end["rise_step"] == 3
    assert end["goal_met"] == end["targets_raised"] == 1
    assert end["alternative_placed"] == "other"
    with pytest.raises(ValueError, match="Incomplete"):
        markers(data, 4)


def test_repeat_products_separate_same_direction_from_reversed_switches():
    rows = []
    for seed, changes in enumerate(((1, -1, 1, 0), (1, -1, -1, -1))):
        for j, d in enumerate(changes):
            rows.append(
                {
                    "seed": seed,
                    "split": "primary",
                    "uid": j,
                    "suite": "s",
                    "task": "x",
                    "track": "camera",
                    "population": 4,
                    "fm30_p": int(d < 0),
                    "fm30_c": int(d > 0),
                }
            )
    result = reproducibility(rows, ["fm30_p", "fm30_c"])[0]
    assert result["both_win"] == result["both_loss"] == result["opposite"] == 1
    assert result["discordance"] == 0.875
    assert result["second_moment"] == 0.25
    assert result["conditional_variance"] == 0.625
    assert result["win_on_other_seed"] == 0.125
    for row in rows:
        row["sd30_p"] = row["fm30_c"]
    shared = transfer_between_seeds(rows, ["fm30_p", "fm30_c", "sd30_p"])
    scores = {r["measure"]: r["mean"] for r in shared if r["alternative"] == "sd30_p"}
    assert scores["same_draw"] == result["discordance"]
    assert scores["cross_draw"] == result["second_moment"]
    assert scores["on_clean_wins"] == result["win_on_other_seed"]
    assert scores["on_clean_wins"] - scores["on_clean_losses"] == scores["cross_draw"]
    with pytest.raises(ValueError, match="Different"):
        reproducibility(rows[:-1], ["fm30_p", "fm30_c"])


def test_time_probe_uses_the_measured_hand_clock_and_ignores_unexecuted_predictions():
    contacts = np.zeros(46)
    contacts[11] = 2
    data = {"contacts": contacts, "step": np.arange(0, 45, 5)}
    times = points(data, (3, 6), (1, 4))
    assert times["own1"] == times["touch"] == 3
    assert times["touch20"] == 7
    assert times["matched2"] == times["s20"] == 4
    assert "s60" not in times
    a = np.zeros((1, 8, 2, 10, 14))
    a[:, :, 1, 5:] = 100
    a[:, :, 1, :5, :6] = 2
    a[:, :, 1, :5, -1] = 1
    result = next(scores([{}], "fm30", a))
    assert result["paired_mse"] == 4
    assert result["command_mse"] == 0
    assert result["flip"] == 1


def test_time_probe_preserves_pixel_values_and_reproduces_socket_strides():
    import pickle

    p = np.arange(2 * 5 * 5 * 3, dtype=np.uint8).reshape(2, 5, 5, 3).transpose(0, 3, 1, 2)
    c = p[..., ::-1]
    for raw, copied in zip((p, c), wire_images(p, c), strict=True):
        received = pickle.loads(pickle.dumps(raw, protocol=pickle.HIGHEST_PROTOCOL))
        assert copied.strides == received.strides
        assert copied.flags.c_contiguous
        np.testing.assert_array_equal(raw, copied)


def test_holding_unqueried_rgb_keeps_sensor_metadata_and_restores_the_callbacks():
    def render(cache):
        return -1

    render.__modality__ = "image"
    sensors = {
        k: SimpleNamespace(_sensor=render, _current_observed_value=i)
        for i, k in enumerate(("agentview_image", "robot0_eye_in_hand_image"))
    }
    env = SimpleNamespace(env=SimpleNamespace(_observables=sensors))
    with hold_rgb(env):
        for i, s in enumerate(sensors.values()):
            assert s._sensor({}) == i
            assert s._sensor.__modality__ == "image"
    assert all(s._sensor is render for s in sensors.values())


def test_switch_uses_the_first_contact_even_if_already_released_at_replan():
    trace = {k: np.arange(3) for k in (*PREFIX, "actions", "normalized")}
    trace.update(step=np.array([0, 5, 10]), contacts=np.zeros(16), measured=np.arange(16))
    trace["contacts"][3] = 1
    base = {k: v.copy() for k, v in trace.items()}
    trace["actions"][1:] = -1
    trace["state"][2] = 17
    for view in ["early", "late"]:
        trace["chose_clean"] = np.array(
            [intervention(view, j, None, 1, "u", touched=any(trace["contacts"][: j * 5 + 1]))[0] for j in range(3)]
        )
        assert verify_switch(view, trace, base) == 5
    trace["state"][1] = 300
    with pytest.raises(ValueError, match="switching state"):
        verify_switch("late", trace, base)


def test_late_replay_uses_the_first_exact_switch_and_rejects_a_different_history():
    p = {k: np.arange(3) for k in (*PREFIX, "actions", "normalized")}
    p.update(step=np.array([0, 5, 10]), contacts=np.zeros(16), measured=np.arange(16))
    p["contacts"][3] = 1
    # Actions may differ starting at the switch. Inputs may only differ after it.
    exact = dict(p, chose_clean=np.array([False, True, True]), actions=[0, 7, 8], wrist=[0, 1, 3], success=0)
    initial = dict(exact, wrist=[0, 9, 4], success=1)
    assert first_matching_late(p, [initial, exact, dict(exact, success=1)]) == 1
    with pytest.raises(ValueError, match="Missing exact"):
        first_matching_late(p, [initial])
    with pytest.raises(ValueError, match="contact schedule"):
        first_matching_late(p, [dict(initial, chose_clean=[True] * 3), exact])
    with pytest.raises(ValueError, match="physics"):
        first_matching_late(p, [dict(initial, physics=[0, 0, 2]), exact])
    with pytest.raises(ValueError, match="normalized"):
        first_matching_late(p, [dict(initial, normalized=[5, 1, 2]), exact])


def test_matched_timing_control_prioritizes_prefix_agreement_independent_of_outcome():
    def version(wrist, success=False):
        z = {k: np.arange(2) for k in (*PREFIX, "actions", "normalized")}
        z["wrist"][1] = wrist
        z.update(
            step=np.array([0, 5]),
            contacts=np.arange(6),
            measured=np.arange(6),
            chose_clean=np.array([True, False]),
            success=success,
        )
        return z

    clean = [version(1), version(2, True)]
    assert timing_pair(clean, [version(2, True), version(1)]) == (0, 1)
    assert timing_pair(clean, [version(2, True), version(2)]) == (1, 1)
    assert timing_pair(clean, [version(2), version(3)]) == (1, 0)
    assert timing_pair([*clean, version(5)], [version(3), version(4), version(5)]) == (2, 2)
    with pytest.raises(ValueError, match="Repeat both"):
        timing_pair(clean, [version(1)])
    with pytest.raises(ValueError, match="No matched early pair"):
        timing_pair(clean, [version(3), version(4)])


def test_first_different_wrist_must_precede_any_motion_or_camera_difference():
    base = {k: np.arange(4) for k in (*PREFIX, "step", "actions")}
    trace = {k: v.copy() for k, v in base.items()}
    with pytest.raises(ValueError, match="No wrist difference"):
        wrist_difference(base, trace)
    trace["wrist"][2] += 1
    trace["actions"][2] += 1
    trace["physics"][3] += 1
    assert wrist_difference(base, trace) == 2
    for field, k in [("actions", 1), ("physics", 2), ("raw_clean", 2)]:
        x = trace[field].copy()
        x[k] = -1
        with pytest.raises(ValueError, match=field):
            wrist_difference(base, {**trace, field: x})


def test_prefix_gate_only_observes_whole_command_words():
    commands = {"pick up the cup"}
    assert not activate("Pick up the CUP, carefully", commands)
    assert not activate("pick up the cup", commands)
    assert activate("pick up the cupcake", commands)
    assert activate("now pick up the cup", commands)
    cases = [("a", "pick up the cup", "Language Instructions"), ("b", "same words", "camera")]
    key = hashlib.sha256(b"pick up the cup").hexdigest()
    coverage = audit_prefix(cases, commands, {"a": key})
    assert coverage["active_outside_language"] == ["b"]
    assert coverage["keep_language"] == ["a"]
    with pytest.raises(ValueError, match="mismatch"):
        audit_prefix(cases, commands, {"b": key})


def test_normalizer_preserves_order_skips_known_commands_and_has_no_metadata_input():
    bank = {"open": ["pull"], "close": ["push"]}

    def judge(texts, ranking):
        assert texts == ["pull"]
        assert ranking[0]["prediction"] == "open"
        return [{"query_sha256": digest("pull"), **decide("open", "close", 1.0, 2.0)}]

    texts = ["pull", "close now", "pull"]
    outputs = normalize_prompts(texts, bank, jaccard, judge)
    assert [r["prefix_gte"] for r in outputs] == ["open", "close now", "open"]
    assert [r["prefix"] for r in outputs] == ["close", "close now", "close"]
    assert [r["prefix_guarded"] for r in outputs] == texts
    assert normalize_prompts(["close now"], bank, None) == [
        {"query_sha256": digest("close now"), "prefix_gte": "close now"}
    ]
    with pytest.raises(ValueError, match="nonempty"):
        normalize_prompts([{"task": "t"}], bank, None)
    inputs = [(str(i), s, "irrelevant") for i, s in enumerate(texts)]
    decisions = [
        {"uid": i, "query_sha256": digest("pull"), "gte": "open", "choice": "close", "ab": 1, "ba": 2}
        for i in ("0", "2")
    ]
    report = replay_text(inputs, decisions, outputs, set())
    assert not any(report["changed"].values())
    outputs[0]["prefix"] = "open"
    changed = replay_text(inputs, decisions, outputs, set())
    assert changed["changed"]["prefix"] == ["0"]
    changed["cases"] = 10030
    assert dict(replay_sources(changed, decisions)) == {("prefix", "0"): "retrieved"}
    changed["changed_output_sha256"]["prefix"]["0"] = digest("unseen")
    with pytest.raises(ValueError, match="Unmeasured replay"):
        list(replay_sources(changed, decisions))
    with pytest.raises(ValueError, match="order"):
        replay_text(inputs, decisions, [outputs[1]], set())


def test_language_fallback_does_not_consult_the_reference_or_success():
    assert consensus(2, -1)
    assert consensus(-1, 2)
    assert not consensus(2, 1)
    assert not consensus(0, -1)
    meta = {"uid": "x", "split": "primary", "canonical": "a"}
    guesses = [dict(meta, gte="a", second="b", choice="a", ab=3.0, ba=1.0)]
    row = dict(
        meta,
        fm30_choice_source="c",
        sd30_choice_source="c",
        fm30_choice=1,
        fm30_c=1,
        fm30_p=0,
        sd30_choice=0,
        sd30_c=0,
        sd30_p=1,
    )
    assert [x["guarded"] for x in decisions([row], guesses)] == [0, 1]
    guesses[0].update(ba=-1.0)
    assert [x["guarded"] for x in decisions([row], guesses)] == [1, 0]
    assert [x["prefix"] for x in decisions([row], guesses, {"x"})] == [0, 1]
    assert [x["prefix_guarded"] for x in decisions([row], guesses, {"x"})] == [0, 1]
    assert [x["prefix_guarded"] for x in decisions([row], guesses)] == [1, 0]
    with pytest.raises(ValueError, match="reuse"):
        list(decisions([dict(row, sd30_c=1)], guesses))
    row.update(fm30_choice_source="choice", sd30_choice_source="choice")
    guesses[0].update(choice="b", ab=-1.0, ba=3.0)
    assert [x["guarded"] for x in decisions([row], guesses)] == [1, 0]


def test_correcting_a_command_name_need_not_rescue_the_episode():
    guesses = [{"uid": "u", "gte": "wrong", "second": "right", "choice": "right", "canonical": "right"}]
    rows = [
        {
            "uid": "u",
            "canonical": "right",
            "population": 1,
            "track": "language",
            "split": "primary",
            "suite": "s",
            "task": "t",
            "fm30_choice_source": "c",
            "fm30_c": "1",
            "fm30_choice": "1",
            "fm30_other": "1",
            "fm30_other_source": "retrieved",
        }
    ]
    result = list(candidates(rows, guesses))
    assert len(result) == 2
    assert all(r["name_fixed"] == r["success_wrong_a"] == 1 and r["fixed_win"] == 0 for r in result)
    rows[0]["fm30_other_source"] = "c"
    with pytest.raises(ValueError, match="mismatch"):
        list(candidates(rows, guesses))


def test_item_failures_partition_actual_outcomes_without_conditioning_on_reaching():
    row = {
        "goal_met": "0",
        "target": "bowl",
        "first_contact": "tie",
        "first_rise": "none",
        "initial_alternatives": "0",
        "rise_step": "",
        "contact_step": "",
        "new_alternative": "0",
    }
    assert item_outcome(row) == "untouched"
    row["contact_step"] = "0"
    assert item_outcome(row) == "touched"
    assert item_events(row)["ever_touch_target"]
    assert not item_events(row)["first_touch_target"]
    assert item_events(row)["first_touch_tie"]
    row.update(rise_step="32", first_rise="bowl")
    assert item_events(row)["first_rise_target"]
    assert item_outcome(row) == "raised"
    row["new_alternative"] = "1"
    assert item_outcome(row) == "alternative_placed"
    row["goal_met"] = "1"
    assert item_outcome(row) == "success"
    with pytest.raises(ValueError, match="single placement"):
        item_events(dict(row, target="bowl|other"))


def test_overlap_distinguishes_one_history_from_two_branch_wins():
    cell = {
        "fm30_redraw": "0",
        "fm30_redraw_c": "1",
        "fm30_redraw_motion": "1",
        "uid": "one",
        "seed": "2",
        "task": "x",
        "suite": "s",
        "original_success": "0",
    }
    rows = [cell, dict(cell, fm30_redraw_motion="0"), dict(cell, fm30_redraw="1")]
    (item,) = overlap(rows, set(cell))
    assert item["cell"] == "clean_only"
    assert item["draw"] == "fresh"
    assert item["branches"] == 2
    assert item["episodes"] == item["successes"] == item["episodes_succeeded"] == 1


def test_shift_moments_exclude_shared_draw_noise_and_do_not_clip_negative_estimates():
    x = np.array([2, -1, 0, 1], dtype=float)[:, None, None]
    y = x + 2
    values = moments(x, y)
    manual = np.mean([x[i] * y[j] for i in range(4) for j in range(4) if i != j])
    assert values["xy"] == pytest.approx(manual)
    assert values["xx"] < 0
    assert values["xx"] + values["yy"] - 2 * values["xy"] == pytest.approx(4)
    with pytest.raises(ValueError, match="even number"):
        moments(x[:3], y[:3])


def test_only_independent_draws_go_into_the_forecast_projection():
    assert HALVES.shape == (70, 4)
    assert all(sorted([*h, *c]) == list(range(8)) for h, c in zip(HALVES, COMPLEMENTS, strict=True))
    x = np.ones((8, 5, 6))
    y = x.copy()
    y[:, 0] = -4
    assert projected_energy(x, y) == pytest.approx({"state": 0, "step": 1})
    assert projected_energy(x, y * 0) == {"state": 0, "step": 0}
    x *= np.arange(8)[:, None, None]
    off_diagonal = np.mean([i * j for i in range(8) for j in range(8) if i != j])
    assert projected_energy(x, x) == pytest.approx({"state": off_diagonal, "step": off_diagonal})
    with pytest.raises(ValueError, match="eight"):
        projected_energy(x[:4], y[:4])


def test_forecast_error_separates_direction_from_a_single_amplitude_change():
    xx = np.array([5.0, 4, 4, 0])
    yy = np.array([4.0, 4, 1, 1])
    xy = np.array([2.0, 0, -2, 0])
    scores = forecast_error(xx, yy, xy)
    assert scores["orthogonal_pct"] == pytest.approx(80)
    assert scores["parallel_pct"] == pytest.approx(20)
    assert scores["orthogonal_lo"] == pytest.approx(2.5)
    assert scores["orthogonal_hi"] == pytest.approx(97.5)
    assert all(v is None for v in forecast_error(xx[-1:], yy[-1:], xy[-1:]).values())


def test_previous_unused_tail_and_executed_front_are_different_controls():
    x = np.zeros((8, 2, 10, 6))
    x[:, 1, :5] = 1
    y = x.copy()
    y[:, 1, 5:] = -2
    meta = {"track": "camera", "suite": "g", "task": "t"}
    results = {
        (r["probe"], r["track"]): r
        for r in direction_table(((meta, "normalized", key, a, b) for key, a, b in at_switch(x, y)), population=False)
    }
    assert results["previous_front", "camera"]["reduction_pct"] == 100
    assert results["previous_tail", "camera"]["median_split_cos"] == pytest.approx(-1)
    assert results["previous_tail", "camera"]["reduction_pct"] == pytest.approx(-800)
    assert results["perturbed_forecast", "camera"]["reduction_pct"] is None
    y[:, 0, 5:] = 3
    x[:, 0, :5] = 1
    probes = {key: b for key, _, b in at_switch(x, y)}
    np.testing.assert_array_equal(probes["previous_clean"], -3)
    np.testing.assert_array_equal(probes["previous_perturbed"], 2)
    np.testing.assert_array_equal(probes["previous_clean"] - probes["previous_perturbed"], probes["previous_tail"])


def test_probe_checks_both_sides_of_current_decision_and_previous_executed_action():
    def predict(requests):
        assert len(requests) == 36
        data = np.array([pixels.item() + int(s % 17) for pixels, _, _, s in requests])
        return np.broadcast_to(data[:, None, None], (36, 10, 14))

    images = np.arange(4, dtype=np.uint8).reshape(4, 1)
    base = {k: np.arange(2) for k in PREFIX}
    base.update(
        step=np.array([0, 5]),
        action_seed=np.array([0, 0]),
        contacts=np.arange(10) > 2,
        measured=np.arange(10),
        success=False,
        perturbed=np.array([image_hash(images[i]) for i in (0, 2)]),
        clean=np.array([image_hash(images[i]) for i in (1, 3)]),
    )
    actions = np.broadcast_to(np.array([0, 2])[:, None, None], (2, 10, 7)).copy()
    base.update(actions=actions, normalized=actions)
    changed = actions.copy()
    changed[1] += 1
    late = dict(
        base,
        actions=changed,
        normalized=changed,
        previous_p=images[0],
        previous_c=images[1],
        switch_p=images[2],
        switch_c=images[3],
        chose_clean=np.array([False, True]),
    )
    row = {"uid": "probe"}
    result, pairs = at_contact(predict, row, "text", base, late)
    assert result["step"] == 5
    assert result["paired_mse"] == 1
    assert pairs.shape == (2, 8, 2, 10, 14)
    with pytest.raises(ValueError, match="image"):
        at_contact(predict, row, "text", base, dict(late, previous_p=images[3]))
    actions[0] += 1
    changed[0] += 1
    with pytest.raises(ValueError, match="contact action"):
        at_contact(predict, row, "text", base, late)


def test_policy_triples_keep_batches_and_random_keys_paired():
    def synthetic(offset):
        def policy(queries):
            return np.stack([np.full((10, 14), offset + r[0]) for r in queries])

        return policy

    requests = [(p, 0, "example", s) for s in range(5) for p in (s, s, s + 1)]
    result = predict_triples(synthetic(100), synthetic(10), requests)
    assert result.shape == (15, 10, 14)
    np.testing.assert_array_equal(result[:, 0, 0], [n for s in range(5) for n in (100 + s, 10 + s, 11 + s)])
    requests[-1] = (5, 0, "example", 12345)
    with pytest.raises(ValueError, match="Unpaired"):
        predict_triples(synthetic(100), synthetic(10), requests)


@pytest.mark.parametrize("view", ["redraw_delta", "redraw_absolute"])
def test_transfer_isolates_only_the_requested_movement_at_each_replan(view):
    candidates = np.zeros((2, 3, 10, 14), dtype=np.float32)
    candidates[:, 0] = 0.5
    candidates[:, 1] = -0.25
    candidates[:, 2] = 0.75
    base = {k: np.arange(2) for k in PREFIX}
    base.update(measured=np.arange(16), contacts=np.arange(16), terminal=1, end_state=0, success=True)
    controls = [dict(base, normalized=candidates[:, i, :, :7], actions=candidates[:, i, :, 7:]) for i in range(3)]
    norm, cmd = transfer(view, candidates)
    for x in norm, cmd:
        assert np.all(x[:, :, 6] == 0.5)
        assert np.all(x[:, :, :6] == (1.5 if view == "redraw_delta" else 0.75))
    trace = dict(base, candidates=candidates, normalized=norm, actions=cmd)
    count = verify_transfer(view, trace, controls, 1)
    assert count["steps"] == 10
    assert count["outside"] == (10 if view == "redraw_delta" else 0)
    assert count["outside_original"] == 0
    controls[1] = dict(controls[1], normalized=controls[1]["normalized"] + 1)
    with pytest.raises(ValueError, match="source 1"):
        verify_transfer(view, trace, controls, 1)
    trace["actions"][1, 2, 6] = -1
    with pytest.raises(ValueError, match="movement"):
        verify_transfer(view, trace, controls, 1)


def test_cost_counts_both_models_and_three_queries_per_transfer(tmp_path):
    path = tmp_path / "transfer.log"
    path.write_text(
        "planned Namespace(model='fm30', views=['redraw_delta'], phase='e2', split='primary', seed=3, "
        "gpu=0, workers=8) total 1 missing 1\nloading fm30 abc\norder and padding checks 123\nready fm30 40.0 s\n"
        "loading fm20 def\norder and padding checks 456\nready fm20 33.0 s\n"
        "episode 2 fm30 redraw_delta s-1 1 14 5.67\nserved 6 queries\ncomplete 1 wall_seconds 88.4\n"
    )
    row = job(path, {"fm30": {"sha256": "abc"}, "fm20": {"sha256": "def"}})
    assert row["queries"] == row["saved_queries"] == 6
    assert row["second_sampler_check"] == "456"
    assert row["load_check_s"] == 73
    with pytest.raises(ValueError, match="Wrong weights"):
        job(path, {"fm30": {"sha256": "abc"}, "fm20": {"sha256": "abc"}})


def test_osc_clipping_counts_only_sent_commands_and_truncated_last_decision():
    chunks = np.full((2, 10, 7), 9.0)
    chunks[0, :5] = 0
    chunks[0, :2, 3] = -2
    chunks[1, 0] = [1.5, 1.25, 1, 0, 0, 0, 4]
    x = e3.executed(chunks, 6)
    with pytest.raises(ValueError, match="number"):
        e3.executed(chunks, 5)
    seen = np.stack([x[:, :6], e3.osc(x[:, :6])], axis=1)
    stats = e3.clipping(x, seen)
    assert stats["steps"] == 6
    assert stats["decisions"] == 2
    assert stats["osc_recorded"] == 1
    assert stats["outside_steps"] == 3
    assert stats["outside_decisions"] == 2
    assert stats["outside_coordinates"] == 4
    assert stats["outside_sum"] == 2.75
    assert stats["max_abs"] == 2
    delta = e3.distance(x, np.zeros_like(x))
    assert delta["mm_ss"] == 3 * 50**2
    assert delta["mrad_ss"] == 2 * 500**2
    assert delta["raw_ss"] > delta["clipped_ss"] == 5
    seen[2, 1, 0] += 1e-8
    with pytest.raises(ValueError, match="OSC output"):
        e3.clipping(x, seen)
    seen[0, 0, 3] = -1
    with pytest.raises(ValueError, match="OSC input"):
        e3.clipping(x, seen)


def test_e3_does_not_drop_unmatched_or_count_a_second_branch_as_a_history():
    branches = []
    commands = []
    for uid, control, match in (("a", "0", "a"), ("b", "0", "b"), ("c", "1", "a")):
        for j in ("1", "2"):
            key = {"uid": uid, "branch": j, "original_success": control}
            branches.append(dict(**key, track="camera", suite="s", task=match, match_to=match))
            for arm in e3.ARMS:
                success = str(int(uid == "c" or (uid == "a" and arm == "Delta")))
                commands.append(dict(**key, arm=arm, steps="6", decisions="2", success=success))
    with pytest.raises(ValueError, match="Missing"):
        e3.outcome_rows(branches, commands[:-1], "reserve")
    with pytest.raises(ValueError, match="Inconsistent"):
        e3.outcome_rows(branches, [*commands, commands[0]], "reserve")
    rows = e3.outcome_rows(branches, commands, "reserve")
    tasks = list(e3.task_counts(rows))
    assert len(tasks) == 3
    assert sum(t["fm30_redraw_delta"] for t in tasks) == 4
    full, positive, matched = [
        r for r in e3.contrasts(rows, None) if r["baseline"] == "Absolute" and r["intervention"] == "Delta"
    ]
    assert full["n"] == 4
    assert full["histories"] == 2
    assert full["pp"] == 50
    assert full["episodes_won"] == 1
    assert full["positive_tasks"] == 1
    assert full["delete_one_task_min_pp"] == 0
    assert full["delete_one_task_max_pp"] == 100
    assert positive["pp"] == 0
    assert positive["both"] == 2
    assert matched["n"] == 2
    assert matched["histories"] == 1
    assert matched["pp"] == 100


def test_paired_distance_uses_identical_grip_and_the_observed_replan_state():
    candidates = np.zeros((2, 3, 10, 14))
    candidates[:, 0, :, -1] = -1
    candidates[:, 1:, :, -1] = 1
    candidates[:, 1, :, 7] = 0.75
    candidates[:, 2, :, 7] = 0.5
    z = {"actions": transfer("redraw_delta", candidates)[1], "candidates": candidates, "measured": np.zeros(12)}
    x, counts, pairs = e3.measurements("Delta", z, 1)
    assert x.shape == (6, 7)
    assert counts["steps"] == 6
    assert np.all(x[:, 6] == -1)
    assert [r["n"] for r in pairs] == [6, 1, 6, 1]
    assert pairs[1]["mm_ss"] == pytest.approx(12.5**2)
    assert pairs[3]["mm_ss"] == pytest.approx(37.5**2)
    z["actions"][1, 0, 6] = 1
    with pytest.raises(ValueError, match="Gripper"):
        e3.measurements("Delta", z, 1)
