"""Reject mixed checkpoints and mixed benchmark settings at resume time."""

import json

import pytest

from aefd.eval import cluster
from aefd.eval.libero_plus import parse_args, record_protocol, resolve_input_contract
from aefd.recipe import INPUT_CONTRACT, STATS


def arguments(tmp_path):
    ckpt = tmp_path / "ckpt"
    (ckpt / STATS).parent.mkdir(parents=True)
    (ckpt / STATS).write_text('{"norm_stats": {}}')
    (ckpt / "model.safetensors").write_bytes(b"test weights")
    (ckpt / "aefd.json").write_text(json.dumps({"input_contract": INPUT_CONTRACT}))
    return parse_args(
        [
            "--ckpt",
            str(ckpt),
            "--out",
            str(tmp_path / "eval"),
            "--libero-plus",
            str(tmp_path / "libero_plus"),
            "--libero-home",
            str(tmp_path / "libero"),
        ]
    )


def test_dual_view_input_contract_is_mandatory(tmp_path):
    args = arguments(tmp_path)
    assert resolve_input_contract(args)["input_contract"] == INPUT_CONTRACT
    meta = tmp_path / "ckpt/aefd.json"
    for change in ({"wrist_mask": True}, {"discrete_state": True}, {"action_horizon": 50}):
        meta.write_text(json.dumps({"input_contract": {**INPUT_CONTRACT, **change}}))
        with pytest.raises(ValueError, match="contract"):
            resolve_input_contract(args)
    meta.unlink()
    with pytest.raises(FileNotFoundError):
        resolve_input_contract(args)


@pytest.mark.parametrize("field", ["stats", "weights", "fast_sim", "max_steps", "graph_batches", "replan_steps"])
def test_queue_identity_cannot_change(tmp_path, field):
    args = arguments(tmp_path)
    args.bench = "libero"
    meta = resolve_input_contract(args)
    record_protocol(args, meta)
    record_protocol(args, meta)
    if field == "stats":
        (tmp_path / "ckpt" / STATS).write_text("changed")
    elif field == "weights":
        (tmp_path / "ckpt/model.safetensors").write_bytes(b"test changed")
    else:
        setattr(args, field, {"fast_sim": False, "max_steps": 3, "graph_batches": [], "replan_steps": 9}[field])
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args, meta)


def test_explicit_controls_survive_phase_and_leaf_parsing(tmp_path):
    args = arguments(tmp_path)
    args.fast_sim = False
    args.graph_batches = []
    args.max_steps = 9
    phase = parse_args(cluster.passthrough(args, gpus=2, shards=3))
    leaf = parse_args(cluster.passthrough(phase))
    assert (phase.gpus, phase.shards) == (2, 3)
    assert leaf.max_steps == 9
    assert leaf.graph_batches == []
    assert not leaf.fast_sim
    for bench in ("libero", "libero_plus"):
        env = cluster.phase_env(args, bench)
        assert env["PYTHONPATH"].split(":")[0] == str(tmp_path / bench)


def test_dry_run_plans_the_whole_benchmark(tmp_path, capsys):
    args = arguments(tmp_path)
    for bench, count in (("libero", "2000 instances"), ("libero_plus", "10030 instances")):
        args.bench = bench
        assert cluster.main([*cluster.passthrough(args), "--dry-run"]) == 0
        assert count in capsys.readouterr().out


@pytest.mark.parametrize(
    "option",
    [
        ["--suites", "libero_goal", "libero_goal"],
        ["--max-tasks", "-1"],
        ["--per-track", "0"],
        ["--per-track", "1", "--max-tasks", "1"],
    ],
)
def test_inconsistent_diagnostic_limits_are_rejected(option):
    with pytest.raises(SystemExit):
        parse_args(["--ckpt", "model", "--out", "eval", *option])


def test_incomplete_standard_registry_never_shortens_the_denominator(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from aefd.eval import libero_plus

    task = SimpleNamespace(problem_folder="libero_goal", bddl_file="open.bddl", language="open", name="open")
    bench = SimpleNamespace(
        get_num_tasks=lambda: 10, get_task=lambda i: task, get_task_init_states=lambda i: np.zeros((49, 5))
    )
    monkeypatch.setattr(libero_plus, "suite_object", lambda _suite: bench)
    with pytest.raises(ValueError, match="50 initial states"):
        libero_plus.standard_tasks(tmp_path, "libero_goal")
    bench.get_task_init_states = lambda i: np.zeros((50, 5))
    tasks = libero_plus.standard_tasks(tmp_path, "libero_goal")
    assert [x.task_id for x in tasks] == list(range(1, 501))
