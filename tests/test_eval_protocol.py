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


def test_eval_uses_saved_input_contract_and_refuses_conflicting_override(tmp_path):
    args = arguments(tmp_path)
    resolve_input_contract(args)
    assert (args.action_horizon, args.discrete_state, args.max_token_len) == (10, False, 48)
    args.discrete_state = True
    with pytest.raises(ValueError, match="checkpoint input contract"):
        resolve_input_contract(args)


def test_resume_requires_the_same_statistics_and_execution_settings(tmp_path):
    args = arguments(tmp_path)
    resolve_input_contract(args)
    record_protocol(args)
    record_protocol(args)
    args.replan_steps = 5
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args)
    args.replan_steps = 0
    (tmp_path / "ckpt/assets/norm_stats.json").write_text('{"norm_stats": {"changed": true}}')
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args)
