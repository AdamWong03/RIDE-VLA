"""Prevent a resumed evaluation from silently mixing checkpoints or input contracts."""
import json

import pytest

from ecsd.eval.libero_plus import parse_args, record_protocol, resolve_input_contract


def arguments(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "model.safetensors").write_bytes(b"test weights")
    assets = ckpt / "assets"
    assets.mkdir()
    (assets / "norm_stats.json").write_text('{"norm_stats": {}}')
    (ckpt / "aefd.json").write_text(json.dumps({"input_contract": {
        "action_horizon": 10, "discrete_state": False, "max_token_len": 48}}))
    return parse_args(["--ckpt", str(ckpt), "--libero-plus", str(tmp_path / "libero"),
                       "--out", str(tmp_path / "eval")])


def test_eval_takes_its_input_contract_from_the_checkpoint(tmp_path):
    """There is no override: the weights are only meaningful under the interface they were trained on."""
    args = arguments(tmp_path)
    assert not hasattr(args, "discrete_state")
    resolve_input_contract(args)
    assert (args.action_horizon, args.discrete_state, args.max_token_len) == (10, False, 48)


def test_a_checkpoint_without_a_recorded_contract_is_refused(tmp_path):
    args = arguments(tmp_path)
    (tmp_path / "ckpt/aefd.json").unlink()
    with pytest.raises(FileNotFoundError, match="refusing to guess"):
        resolve_input_contract(args)


def test_a_partial_contract_is_refused(tmp_path):
    args = arguments(tmp_path)
    (tmp_path / "ckpt/aefd.json").write_text(json.dumps({"input_contract": {"action_horizon": 10}}))
    with pytest.raises(ValueError, match="has no discrete_state"):
        resolve_input_contract(args)


def test_resume_requires_the_same_statistics_and_execution_settings(tmp_path):
    args = arguments(tmp_path)
    resolve_input_contract(args)
    record_protocol(args)
    record_protocol(args)
    args.replan_steps = 3  # the default is 5, so this is a real change
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args)
    args.replan_steps = 5
    (tmp_path / "ckpt/assets/norm_stats.json").write_text('{"norm_stats": {"changed": true}}')
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args)


def test_a_queue_written_under_one_mount_resumes_under_the_other(monkeypatch, tmp_path):
    """The same tree is `/nfs/ofs-llm-ssd` here and `/nfs/dataset-ofs-llm-ssd` in a task container.

    `resolve()` therefore returns a different absolute string on each side, and a guard that stores
    it rejects a queue it wrote itself. `ECSD_PATH_ROOT` makes what is recorded the part that
    identifies the experiment.
    """
    from ecsd.eval.libero_plus import recorded_path

    project, container = tmp_path / "ofs-llm-ssd", tmp_path / "dataset-ofs-llm-ssd"
    for root in (project, container):
        (root / "user" / "someone" / "research" / "LIBERO-plus").mkdir(parents=True)

    monkeypatch.setenv("ECSD_PATH_ROOT", str(project))
    here = recorded_path(project / "user/someone/research/LIBERO-plus")
    monkeypatch.setenv("ECSD_PATH_ROOT", str(container))
    there = recorded_path(container / "user/someone/research/LIBERO-plus")

    assert here == there == "user/someone/research/LIBERO-plus"


def test_without_a_path_root_the_absolute_path_is_recorded(monkeypatch, tmp_path):
    """A checkout that names no root keeps the old behaviour rather than inventing one."""
    from ecsd.eval.libero_plus import recorded_path

    monkeypatch.delenv("ECSD_PATH_ROOT", raising=False)
    target = tmp_path / "somewhere"
    target.mkdir()
    assert recorded_path(target) == str(target.resolve())
