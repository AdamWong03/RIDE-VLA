"""Prevent a resumed evaluation from silently mixing checkpoints or input contracts."""
import json

import pytest

from aefd.eval.libero_plus import parse_args, record_protocol, resolve_input_contract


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
    it rejects a queue it wrote itself. `AEFD_PATH_ROOT` makes what is recorded the part that
    identifies the experiment.
    """
    from aefd.eval.libero_plus import recorded_path

    project, container = tmp_path / "ofs-llm-ssd", tmp_path / "dataset-ofs-llm-ssd"
    for root in (project, container):
        (root / "user" / "someone" / "research" / "LIBERO-plus").mkdir(parents=True)

    monkeypatch.setenv("AEFD_PATH_ROOT", str(project))
    here = recorded_path(project / "user/someone/research/LIBERO-plus")
    monkeypatch.setenv("AEFD_PATH_ROOT", str(container))
    there = recorded_path(container / "user/someone/research/LIBERO-plus")

    assert here == there == "user/someone/research/LIBERO-plus"


def test_old_queue_path_root_is_supported_until_aefd_overrides_it(monkeypatch, tmp_path):
    from aefd.eval.libero_plus import recorded_path

    target = tmp_path / "runs" / "checkpoint"
    monkeypatch.delenv("AEFD_PATH_ROOT", raising=False)
    monkeypatch.setenv("ECSD_PATH_ROOT", str(tmp_path))
    assert recorded_path(target) == "runs/checkpoint"
    monkeypatch.setenv("AEFD_PATH_ROOT", str(tmp_path / "runs"))
    assert recorded_path(target) == "checkpoint"


def test_without_a_path_root_the_absolute_path_is_recorded(monkeypatch, tmp_path):
    """A checkout that names no root keeps the old behaviour rather than inventing one."""
    from aefd.eval.libero_plus import recorded_path

    monkeypatch.delenv("AEFD_PATH_ROOT", raising=False)
    monkeypatch.delenv("ECSD_PATH_ROOT", raising=False)
    target = tmp_path / "somewhere"
    target.mkdir()
    assert recorded_path(target) == str(target.resolve())


def test_record_protocol_preserves_custom_max_steps_and_rejects_legacy_unpatched_dir(tmp_path):
    from aefd.eval import libero_env

    args = arguments(tmp_path)
    resolve_input_contract(args)
    record_protocol(args)
    saved = json.loads((tmp_path / "eval" / "protocol.json").read_text())
    assert saved["max_steps"] == libero_env.STEP_BUDGET
    assert saved["egl_context_guard"] is True

    # Changing --max-steps must be caught as a protocol change, not silently overwritten.
    args.max_steps = 800
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args)

    # Fresh dir with custom --max-steps records the override verbatim.
    args.out = str(tmp_path / "eval_800")
    record_protocol(args)
    saved_800 = json.loads((tmp_path / "eval_800" / "protocol.json").read_text())
    assert saved_800["max_steps"] == 800

    # A pre-fix directory lacking egl_context_guard must not be silently resumed/mixed.
    legacy = json.loads((tmp_path / "eval" / "protocol.json").read_text())
    legacy.pop("egl_context_guard")
    (tmp_path / "eval" / "protocol.json").write_text(json.dumps(legacy))
    args.out = str(tmp_path / "eval")
    args.max_steps = 0
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args)


def test_cluster_passthrough_phase_env_and_dry_run(tmp_path):
    from aefd.eval import cluster

    args = arguments(tmp_path)
    args.norm_stats = str(tmp_path / "ckpt/assets/norm_stats.json")
    args.max_steps = 600
    args.only_tracks = ["Objects Layout", "Camera Viewpoints"]
    args.dry_run = True

    forwarded = cluster.passthrough(args, gpus=2, shards=4)
    reparsed = parse_args(forwarded)
    assert reparsed.norm_stats == args.norm_stats
    assert reparsed.max_steps == 600
    assert reparsed.only_tracks == ["Objects Layout", "Camera Viewpoints"]
    assert reparsed.dry_run is True

    libero_dir = tmp_path / "libero_plus"
    (libero_dir / "libero" / "libero" / "assets").mkdir(parents=True)
    args.libero_plus = str(libero_dir)
    env_vars = cluster.phase_env(args, "libero_plus")
    cfg = (tmp_path / "eval" / "config" / "libero_plus" / "config.yaml").read_text()
    assert f"assets: {libero_dir.resolve() / 'libero' / 'libero' / 'assets'}" in cfg
    assert env_vars["LIBERO_CONFIG_PATH"].endswith("config/libero_plus")

    # --dry-run on cluster.main must print plan and exit 0 without writing protocol.json
    dry_out = tmp_path / "dry_cluster"
    rc = cluster.main(["--ckpt", str(tmp_path / "ckpt"), "--bench", "libero",
                       "--suites", "libero_goal", "--trials", "2", "--unit", "5",
                       "--out", str(dry_out), "--dry-run"])
    assert rc == 0
    assert not (dry_out / "protocol.json").exists()
    assert not (dry_out / "config").exists()
    assert cluster.main(["--ckpt", str(tmp_path / "ckpt"), "--bench", "libero_plus",
                         "--suites", "libero_goal", "--out", str(dry_out), "--dry-run"]) == 0
    assert not (dry_out / "config").exists()


def test_wrist_mask_is_read_from_the_checkpoint_contract(tmp_path):
    args = arguments(tmp_path)
    args.wrist_mask = None
    resolve_input_contract(args)
    assert args.wrist_mask is False  # checkpoints before the paired protocol keep both cameras
    meta = json.loads((tmp_path / "ckpt/aefd.json").read_text())
    meta["input_contract"]["wrist_mask"] = True
    (tmp_path / "ckpt/aefd.json").write_text(json.dumps(meta))
    args.wrist_mask = None
    resolve_input_contract(args)
    assert args.wrist_mask is True


def test_protocol_records_the_wrist_mask_flag(tmp_path):
    args = arguments(tmp_path)
    resolve_input_contract(args)
    args.wrist_mask = True
    record_protocol(args)
    protocol = json.loads((tmp_path / "eval/protocol.json").read_text())
    assert protocol["wrist_mask"] is True
    args.wrist_mask = False
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args)
