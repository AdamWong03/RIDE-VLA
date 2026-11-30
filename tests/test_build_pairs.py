"""CPU tests for the cluster pair-cache driver: task assignment, seeds and the report merge.

Nothing here touches MuJoCo: the assignment is arithmetic over recorded frame counts, and the merge
only reads the per-rank manifests and the episodes they claim to have written.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.build_pairs import (
    SUFFIX,
    frames_by_task,
    parse_args,
    plan,
    suite_name,
    task_seed,
)


def test_suite_names_round_trip():
    assert suite_name("libero_goal") == f"libero_goal{SUFFIX}"
    assert suite_name(suite_name("libero_goal")) == suite_name("libero_goal")


def test_plan_never_stacks_short_tasks_on_the_rank_that_owns_a_long_one():
    # One task is longer than all of the others together. It cannot be split, so the only thing a
    # balanced assignment can promise is that its rank carries nothing else: a round robin over
    # the task names would hand it a neighbour and double its wall clock.
    weights = {
        "libero_10": {"long": 10_000},
        "libero_goal": {"a": 1_000, "b": 1_000, "c": 1_000, "d": 1_000},
    }
    assigned = plan(["libero_10", "libero_goal"], weights, world=4)
    heavy = [[job.task for job in jobs] for jobs in assigned if any(j.task == "long" for j in jobs)]
    assert heavy == [["long"]]
    loads = sorted(sum(job.frames for job in jobs) for jobs in assigned)
    # four short tasks over the three remaining ranks: one rank runs two of them, never three
    assert loads == [1_000, 1_000, 2_000, 10_000]


def test_plan_splits_a_uniform_corpus_evenly():
    weights = {suite: {f"task{index}": 2_500 for index in range(4)}
               for suite in ("libero_10", "libero_object")}
    loads = [sum(job.frames for job in jobs) for jobs in plan(list(weights), weights, world=4)]
    assert loads == [5_000] * 4


def test_plan_is_deterministic_and_handles_more_ranks_than_tasks():
    weights = {"libero_goal": {"a": 5, "b": 5}}
    first = plan(["libero_goal"], weights, world=4)
    assert first == plan(["libero_goal"], weights, world=4)
    assert sum(1 for jobs in first if jobs) == 2
    assert [job.task for jobs in first for job in jobs] == ["a", "b"]


def test_plan_rejects_a_zero_world():
    with pytest.raises(ValueError, match="world must be >= 1"):
        plan(["libero_goal"], {"libero_goal": {"a": 1}}, world=0)


def test_task_seed_is_stable_and_task_specific():
    assert task_seed(0, "libero_goal", "open the drawer") == task_seed(0, "libero_goal", "open the drawer")
    assert task_seed(0, "libero_goal", "open the drawer") != task_seed(0, "libero_object", "open the drawer")
    assert task_seed(0, "libero_goal", "open the drawer") != task_seed(0, "libero_goal", "close the drawer")
    assert 0 <= task_seed(7, "libero_10", "put the bowl in the basket") < 2**31


def test_frames_by_task_counts_every_episode_that_carries_the_task():
    episodes = [
        _episode(0, 10, ("a",)),
        _episode(1, 20, ("a", "b")),  # an episode may label more than one task
        _episode(2, 30, ("b",)),
    ]
    assert frames_by_task(episodes) == {"a": 30, "b": 50}


# ------------------------------------------------------------------------ the merge
def _episode(index: int, length: int, tasks: tuple[str, ...]):
    from ecsd.data.index import LeRobotEpisode

    return LeRobotEpisode(episode_index=index, length=length, tasks=tasks)


def _data_root(tmp_path: Path, suite: str, tasks: dict[str, int], length: int = 10) -> Path:
    """A LeRobot-shaped data root: only ``meta/episodes.jsonl`` is read by the merge."""
    directory = tmp_path / "data" / suite
    (directory / "meta").mkdir(parents=True)
    lines, index = [], 0
    for task, episodes in tasks.items():
        for _ in range(episodes):
            lines.append(json.dumps({"episode_index": index, "length": length, "tasks": [task]}))
            index += 1
    (directory / "meta" / "episodes.jsonl").write_text("\n".join(lines) + "\n")
    return tmp_path / "data"


def _write_part(
    out: Path, suite: str, rank: int, world: int, tasks: dict[str, tuple[int, int]],
    *, variants: int = 4, seed: int = 0, extra_files: tuple[str, ...] = (),
) -> Path:
    """A part directory shaped like the one ``build_rank`` leaves behind."""
    short = suite_name(suite) if suite.count("_") > 1 else suite
    directory = out / f"{short}_pairs_v1" / f"part{rank}of{world}"
    directory.mkdir(parents=True, exist_ok=True)
    recorded: dict[str, dict] = {}
    for task, (episodes, frames) in tasks.items():
        files = []
        for index in range(episodes):
            name = f"{suite_name(short)}__{task.replace(' ', '_')}__same_state_render__{index:05d}.npz"
            np.savez(directory / name,
                     proprio=np.zeros((frames, 8), dtype=np.float32),
                     actions=np.zeros((frames, 7), dtype=np.float32))
            files.append(name)
        recorded[task] = {"task": task, "episodes_kept": episodes, "frames": frames,
                          "files": files, "by_category": {"camera": episodes}, "seconds": 1.0}
    for name in extra_files:
        (directory / name).write_bytes(b"not an npz")
    manifest = {"suite": suite_name(short), "category_shares": {"camera": 1.0}, "variants": variants,
                "seed": seed, "resolution": 224, "tasks": recorded}
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


def _merge_args(data_root: Path, out: Path, suites: str = "libero_goal"):
    return parse_args(["--data-root", str(data_root), "--out", str(out), "--merge",
                       "--suites", suites, "--commit", "deadbeef"])


def test_merge_folds_parts_into_one_manifest_and_build_json(tmp_path):
    from scripts.build_pairs import merge

    data_root = _data_root(tmp_path, suite_name("libero_goal"), {"open the drawer": 2, "close it": 1})
    out = tmp_path / "pairs"
    _write_part(out, "libero_goal", 0, 2, {"open the drawer": (2, 10)})
    _write_part(out, "libero_goal", 1, 2, {"close it": (1, 12)})

    assert merge(_merge_args(data_root, out)) == 0

    suite_dir = out / "libero_goal_pairs_v1"
    merged = json.loads((suite_dir / "manifest.json").read_text())
    assert sorted(merged["tasks"]) == ["close it", "open the drawer"]
    assert merged["totals"] == {"episodes_kept": 3, "frames": 22, "by_category": {"camera": 3}}
    assert merged["parts"] == ["part0of2", "part1of2"]
    assert merged["commit"] == "deadbeef"
    assert merged["expected_frames"] == 30

    build = json.loads((out / "build.json").read_text())
    assert build["suites"]["libero_goal"]["tasks"] == 2
    assert build["totals"] == {"episodes": 3, "frames": 22, "by_category": {"camera": 3},
                               "task_seconds": 2.0}


def test_merge_refuses_a_task_no_part_built(tmp_path):
    from scripts.build_pairs import merge

    data_root = _data_root(tmp_path, suite_name("libero_goal"), {"open the drawer": 1, "close it": 1})
    out = tmp_path / "pairs"
    _write_part(out, "libero_goal", 0, 1, {"open the drawer": (1, 10)})

    assert merge(_merge_args(data_root, out)) == 1
    assert not (out / "libero_goal_pairs_v1" / "manifest.json").exists(), "an incomplete suite is not advertised"


def test_merge_prunes_episodes_that_no_report_claims(tmp_path):
    from scripts.build_pairs import merge

    data_root = _data_root(tmp_path, suite_name("libero_goal"), {"open the drawer": 1})
    out = tmp_path / "pairs"
    directory = _write_part(out, "libero_goal", 0, 1, {"open the drawer": (1, 10)})
    orphan = directory / f"{suite_name('libero_goal')}__open_the_drawer__same_state_render__00009.npz"
    np.savez(orphan, proprio=np.zeros((4, 8)), actions=np.zeros((4, 7)))

    assert merge(_merge_args(data_root, out)) == 0
    merged = json.loads((out / "libero_goal_pairs_v1" / "manifest.json").read_text())
    assert merged["pruned_orphans"] == 1
    assert not orphan.exists()


def test_merge_reports_a_truncated_episode(tmp_path):
    from scripts.build_pairs import merge

    data_root = _data_root(tmp_path, suite_name("libero_goal"), {"open the drawer": 1})
    out = tmp_path / "pairs"
    directory = _write_part(out, "libero_goal", 0, 1, {"open the drawer": (1, 10)})
    broken = next(directory.glob("*.npz"))
    broken.write_bytes(b"PK\x03\x04truncated")

    assert merge(_merge_args(data_root, out)) == 1
    assert not (out / "libero_goal_pairs_v1" / "manifest.json").exists()


def test_merge_rejects_parts_that_disagree_on_variants(tmp_path):
    from scripts.build_pairs import merge

    data_root = _data_root(tmp_path, suite_name("libero_goal"), {"open the drawer": 1, "close it": 1})
    out = tmp_path / "pairs"
    _write_part(out, "libero_goal", 0, 2, {"open the drawer": (1, 10)}, variants=4)
    _write_part(out, "libero_goal", 1, 2, {"close it": (1, 10)}, variants=6)

    assert merge(_merge_args(data_root, out)) == 1


def test_merge_still_writes_complete_suites_when_another_suite_fails(tmp_path):
    from scripts.build_pairs import merge

    data_root = _data_root(tmp_path, suite_name("libero_10"), {"long task": 1})
    # Add second complete suite under the same data_root
    goal_meta = data_root / suite_name("libero_goal") / "meta"
    goal_meta.mkdir(parents=True)
    (goal_meta / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": 10, "tasks": ["open the drawer"]}) + "\n"
    )
    out = tmp_path / "pairs"
    _write_part(out, "libero_goal", 0, 1, {"open the drawer": (1, 10)})

    # libero_10 is missing parts, libero_goal is complete
    assert merge(_merge_args(data_root, out, suites="libero_10,libero_goal")) == 1
    assert not (out / "libero_10_pairs_v1" / "manifest.json").exists()
    assert (out / "libero_goal_pairs_v1" / "manifest.json").is_file()
