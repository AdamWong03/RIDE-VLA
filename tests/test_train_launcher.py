"""The modern launcher: config files, no shell environment prefixes, contract defaults."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from aefd import launch
from aefd.arms import arm_spec
from aefd.train import parse_args


def machine_file(tmp_path: Path, **overrides):
    base = tmp_path / "pi05_base_jax2pt"
    pairs = tmp_path / "pairs_v2"
    v3 = tmp_path / "pairs_camera_v3" / "train"
    tokenizer = tmp_path / "openpi" / "big_vision" / "paligemma_tokenizer.model"
    for path in (base, pairs, v3, tokenizer.parent):
        path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "pairs_camera_v3" / "train.json").write_text(
        json.dumps({"protocol": "paired_camera_v3", "split": "train", "wrist_mask": True,
                    "perturbation": "camera", "records": [
                        {"suite": "libero_goal", "task": "open drawer", "frames": 11},
                        {"suite": "libero_goal", "task": "open drawer", "frames": 15}]}))
    (base / "model.safetensors").touch()
    tokenizer.touch()
    stats = tmp_path / "stats.json"
    stats.touch()
    bank = tmp_path / "bank.json"
    bank.touch()
    recorder = tmp_path / "record argv"
    capture = tmp_path / "argv"
    recorder.write_text(
        "#!/usr/bin/env bash\n"
        f"printf '%s\\0' \"$@\" > {str(capture)!r}.argv\n"
        f"printf '%s' \"$AEFD_CACHE\" > {str(capture)!r}.cache\n"
        "echo launched\n")
    recorder.chmod(0o700)
    config = {
        "init": str(base), "norm_stats": str(stats), "data": str(pairs),
        "paraphrase_file": str(bank),
        "output_root": str(tmp_path / "runs"), "cache_root": str(tmp_path / ".cache"),
        "openpi_data_home": str(tmp_path / "openpi"), "gpus": 8, "env": {},
    }
    config.update(overrides)
    path = tmp_path / "machine.yaml"
    path.write_text(yaml.safe_dump(config))
    return path, capture


def recorded_args(capture: Path) -> list[str]:
    return Path(f"{capture}.argv").read_text().split("\0")[:-1]


def use_fake_python(monkeypatch, path: Path) -> None:
    monkeypatch.setattr(launch.sys, "executable", str(path.parent / "record argv"))


def test_paired_cache_resolution_preserves_explicit_overrides_and_historical_defaults(tmp_path):
    path, _ = machine_file(tmp_path)
    for version in ("pairs_fixed_v1", "pairs_fixed_v2"):
        root = tmp_path / version
        (root / "train").mkdir(parents=True)
        (root / "dev.json").touch()
        assert launch.build_settings(path, "paired_msd", {})["data"] == root / "train"
    configured = str(tmp_path / "custom" / "train")
    path, _ = machine_file(tmp_path, paired_data=configured)
    assert launch.build_settings(path, "paired_mse", {})["data"] == configured
    explicit = str(tmp_path / "other" / "train")
    assert launch.build_settings(path, "clean_fm", {"data": explicit})["data"] == explicit
    assert launch.build_settings(path, "augfm", {})["data"] == str(tmp_path / "pairs_v2")
    assert launch.build_settings(path, "paired_msd_v3", {})["data"] == tmp_path / "pairs_camera_v3" / "train"
    assert launch.build_settings(path, "paired_fm_v3", {"data": explicit})["data"] == explicit


def test_v3_resolves_a_named_rebuild_and_a_sibling_of_v2_train(tmp_path):
    historical = tmp_path / "pairs_fixed_v2" / "train"
    historical.mkdir(parents=True)
    (historical.parent / "train.json").write_text(json.dumps({"protocol": "paired_fixed_v2"}))
    path, _ = machine_file(tmp_path, data=str(historical))
    standard = tmp_path / "pairs_camera_v3"
    assert launch.build_settings(path, "paired_fm_v3", {})["data"] == standard / "train"
    checked = tmp_path / "pairs_camera_v3_min10"
    (checked / "train").mkdir(parents=True)
    (checked / "train.json").write_bytes((standard / "train.json").read_bytes())
    assert launch.build_settings(path, "paired_fm_v3", {})["data"] == checked / "train"
    override = {"data": standard / "train"}
    assert launch.build_settings(path, "paired_fm_v3", override)["data"] == standard / "train"
    rebuilt = tmp_path / "rebuild_42"
    (rebuilt / "train").mkdir(parents=True)
    (rebuilt / "train.json").write_bytes((standard / "train.json").read_bytes())
    path, _ = machine_file(tmp_path, paired_data=str(rebuilt / "train"))
    assert launch.build_settings(path, "paired_fm_v3", {})["data"] == rebuilt / "train"


def test_benchmark_selects_distributed_path_and_disables_diagnostics_and_saves(tmp_path):
    path, _ = machine_file(tmp_path)
    for arm in ("paired_msd", "aefd"):
        result = CliRunner().invoke(launch.main, [arm, "--config", str(path), "--benchmark", "--dry-run",
                                                  "--no-compact-vocab", "--paired-sync", "reduce-scatter"])
        assert result.exit_code == 0, result.output
        cmd = json.loads(result.output)["command"]
        assert cmd[cmd.index("--log-every") + 1] == "1"
        assert cmd[cmd.index("--save-every") + 1] == "0"
        assert "--no-diagnostics" in cmd
        assert ("--packed-attention" in cmd) == (arm == "paired_msd")
        assert cmd[cmd.index("--paired-sync") + 1] == ("reduce-scatter" if arm == "paired_msd" else "ddp")
        args = parse_args(cmd[cmd.index("aefd.train") + 1:])
        assert args.benchmark
        assert args.log_every == 1
        assert not args.diagnostics
        assert args.save_every == 0
        assert not args.compact_vocab
        assert args.paired_sync == ("reduce-scatter" if arm == "paired_msd" else "ddp")


def test_launcher_passes_the_contract_defaults_for_every_arm(tmp_path, monkeypatch):
    path, capture = machine_file(tmp_path)
    use_fake_python(monkeypatch, path)
    runner = CliRunner()
    for arm in launch.ARMS:
        result = runner.invoke(launch.main, [arm, "--config", str(path)])
        assert result.exit_code == 0, result.output
        argv = recorded_args(capture)
        assert argv[:3] == ["-m", "torch.distributed.run", "--rdzv-backend"]
        train_start = argv.index("aefd.train") + 1
        args = parse_args(argv[train_start:])
        assert args.arm == arm
        assert args.compact_vocab == arm_spec(arm).fixed_pairing
        assert args.packed_attention == arm_spec(arm).fixed_pairing
        assert args.paired_sync == ("reduce-scatter" if arm_spec(arm).fixed_pairing else "ddp")
        assert not args.benchmark
        assert args.fused_ema
        spec = arm_spec(arm)
        v3 = spec.is_v3
        assert (args.steps, args.batch, args.accum) == (30_000, 64, 3 if v3 else 4)
        assert (args.lr, args.min_lr, args.warmup) == (5e-5, 5e-6 if v3 else 3e-5, 1_000)
        assert (args.sd_start, args.sd_ramp) == ((0, 500) if v3 else (2_000, 2_000))
        assert args.sd_lambda == pytest.approx(0.10 if v3 and spec.needs_sd else (0.07 if spec.needs_sd else 0.0))
        assert args.online_aug_prob == pytest.approx(0.6 if spec.online_aug else 0.0)
        expected_paraphrase = 1.0 if spec.fixed_pairing and not v3 else 0.5
        assert args.paraphrase_prob == pytest.approx(expected_paraphrase)
        assert args.sensor_aug_prob == pytest.approx(0.3 if v3 else 0.0)
        assert (args.train_max_token_len, args.action_horizon, args.clip) == (48, 10, 1.0)
        assert (args.log_every, args.save_every, args.seed, args.workers) == (20, 10_000, 42, 6)
        assert args.compile
        assert args.diagnostics
        assert not args.grad_checkpoint
        assert Path(args.out) == tmp_path / "runs" / f"direct_base_{arm}"
        assert Path(f"{capture}.cache").read_text() == str(tmp_path / ".cache" / f"direct-base-{arm}")
        assert Path(args.data) == (tmp_path / "pairs_camera_v3" / "train" if v3 else tmp_path / "pairs_v2")
        ranks = int(argv[argv.index("--nproc-per-node") + 1])
        assert (ranks, args.batch // ranks, args.batch * args.accum) == (8, 8, 192 if v3 else 256)


def test_default_launch_is_aefd_and_ablation_names_are_explicit(tmp_path):
    path, _ = machine_file(tmp_path)
    runner = CliRunner()
    option = ["--config", str(path), "--dry-run"]
    default = runner.invoke(launch.main, option)
    explicit = runner.invoke(launch.main, ["aefd", *option])
    assert default.exit_code == 0, default.output
    assert explicit.exit_code == 0, explicit.output
    assert json.loads(default.output) == json.loads(explicit.output)
    assert json.loads(default.output)["out"].endswith("/direct_base_aefd")
    assert "--fused-ema" in json.loads(default.output)["command"]
    separate = runner.invoke(launch.main, [*option, "--no-fused-ema"])
    assert separate.exit_code == 0, separate.output
    assert "--no-fused-ema" in json.loads(separate.output)["command"]
    assert launch.ARMS == ("aefd", "augfm", "same_view", "clean_fm", "pert_fm",
                           "paired_fm", "paired_mse", "paired_msd",
                           "paired_fm_v3", "paired_mse_v3", "paired_msd_v3")
    assert runner.invoke(launch.main, ["ecsd", *option]).exit_code != 0


def test_cli_overrides_need_no_environment_prefix(tmp_path, monkeypatch):
    path, capture = machine_file(tmp_path)
    use_fake_python(monkeypatch, path)
    result = CliRunner().invoke(
        launch.main, ["aefd", "--config", str(path), "--seed", "43", "--tag", "_s43",
                      "--steps", "100", "--sd-start", "10", "--batch", "8", "--accum", "1", "--gpus", "2",
                      "--grad-checkpoint", "--workers", "0"])
    assert result.exit_code == 0, result.output
    argv = recorded_args(capture)
    args = parse_args(argv[argv.index("aefd.train") + 1:])
    assert (args.seed, args.steps, args.batch, args.accum) == (43, 100, 8, 1)
    assert args.grad_checkpoint is True
    assert args.workers == 0
    assert Path(args.out).name == "direct_base_aefd_s43"
    assert argv[argv.index("--nproc-per-node") + 1] == "2"


def test_dry_run_exposes_the_exact_command_without_starting(tmp_path, monkeypatch):
    path, capture = machine_file(tmp_path)
    use_fake_python(monkeypatch, path)
    result = CliRunner().invoke(launch.main, ["same_view", "--config", str(path), "--dry-run"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    command = payload["command"]
    assert command[0] == str(tmp_path / "record argv")
    assert command[command.index("aefd.train") - 1] == "-m"
    assert "--compile" in command
    assert command[-1] == "--diagnostics"
    assert payload["env"]["AEFD_CACHE"].endswith("direct-base-same_view")
    assert not Path(f"{capture}.argv").exists()


def test_dry_run_discloses_legacy_paired_cache_fallback(tmp_path):
    config, _ = machine_file(tmp_path)
    for name in ("pairs_fixed_v1", "pairs_fixed_v2"):
        root = tmp_path / name
        (root / "train").mkdir(parents=True)
        (root / "dev.json").touch()
        if name.endswith("v2"):
            (root / "train.json").touch()
        result = CliRunner().invoke(launch.main, ["paired_msd", "--config", str(config), "--dry-run"])
        assert result.exit_code == 0, result.output
        preview = json.loads(result.output)
        assert str(root / "train") in preview["command"]
        assert ("warning" in preview) == name.endswith("v1")


def test_invalid_config_stops_before_launch(tmp_path):
    path, capture = machine_file(tmp_path)
    payload = yaml.safe_load(path.read_text())
    for bad, message in (({"data": str(tmp_path / "missing")}, "data is missing"),
                         ({"gpus": 0}, "gpus"),
                         ({"unknown_key": 1}, "unknown keys")):
        invalid = tmp_path / "invalid.yaml"
        invalid.write_text(yaml.safe_dump(payload | bad))
        result = CliRunner().invoke(launch.main, ["aefd", "--config", str(invalid)])
        assert result.exit_code != 0
        assert message in result.output
        assert not Path(f"{capture}.argv").exists()


def test_wrong_initialisation_is_refused(tmp_path):
    wrong = tmp_path / "pi05_libero_jax2pt"
    wrong.mkdir()
    (wrong / "model.safetensors").touch()
    path, capture = machine_file(tmp_path, init=str(wrong))
    result = CliRunner().invoke(launch.main, ["aefd", "--config", str(path)])
    assert result.exit_code != 0
    assert "pi05_base_jax2pt" in result.output
    assert not Path(f"{capture}.argv").exists()


def test_launcher_uses_current_python_without_resolving_it(tmp_path, monkeypatch):
    real = tmp_path / "python-real"
    real.write_text("#!/usr/bin/env bash\nexit 0\n")
    real.chmod(0o700)
    link = tmp_path / "python-venv"
    link.symlink_to(real)
    path, _ = machine_file(tmp_path)
    monkeypatch.setattr(launch.sys, "executable", str(link))
    result = CliRunner().invoke(launch.main, ["aefd", "--config", str(path), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["command"][0] == str(link)


def test_existing_run_is_preserved(tmp_path):
    path, capture = machine_file(tmp_path)
    out = tmp_path / "runs" / "direct_base_aefd"
    out.mkdir(parents=True)
    (out / "args.json").write_text("{}")
    result = CliRunner().invoke(launch.main, ["aefd", "--config", str(path)])
    assert result.exit_code != 0
    assert "existing run" in result.output
    assert not Path(f"{capture}.argv").exists()


def test_shell_wrappers_are_thin_and_do_not_require_environment_prefixes():
    repo = Path(__file__).resolve().parents[1]
    for name in ("train.sh", "cluster_train.sh"):
        text = (repo / "scripts" / name).read_text()
        assert "aefd.launch" in text
        assert "export " not in text
        assert len(text.splitlines()) <= 8
    example = yaml.safe_load((repo / "configs" / "machine.example.yaml").read_text())
    assert Path(example["init"]).name == "pi05_base_jax2pt"
    assert Path(example["data"]).name == "pairs_v2"


def test_v3_dry_run_preview_exposes_the_cross_view_defaults(tmp_path):
    path, _ = machine_file(tmp_path)
    result = CliRunner().invoke(launch.main, ["paired_msd_v3", "--config", str(path), "--dry-run"])
    assert result.exit_code == 0, result.output
    preview = json.loads(result.output)
    assert "warning" not in preview
    manifest = (tmp_path / "pairs_camera_v3" / "train.json").read_bytes()
    assert preview["train_manifest"] == {
        "sha256": hashlib.sha256(manifest).hexdigest(), "tasks": 1, "demonstrations": 2,
        "frame_pairs": 26, "wrist_mask": True, "min_target_pixels": 1,
    }
    sensor = preview["paired_v3"].pop("sensor_aug")
    assert sensor["independent_views"]
    assert sensor["probability"] == 0.3
    assert sensor["selection"] == "uniform_one"
    assert set(sensor["operators"]) == {
        "gaussian_noise", "gaussian_blur", "jpeg", "motion_blur", "zoom_blur", "fog", "glass_blur",
    }
    assert preview["paired_v3"] == {
        "pairs_per_update": 192,
        "flow_samples": 2, "time_beta": [2.0, 3.0], "color_aug": True,
        "shared_prompt": True, "consistency_shrink": 0.5, "paraphrase_prob": 0.5,
    }
    command = preview["command"]
    assert command[command.index("--accum") + 1] == "3"
    assert command[command.index("--min-lr") + 1] == "5e-06"
    assert command[command.index("--sd-start") + 1] == "0"
    assert command[command.index("--sd-ramp") + 1] == "500"
    assert command[command.index("--sd-lambda") + 1] == "0.1"
    assert command[command.index("--paraphrase-prob") + 1] == "0.5"
    assert command[command.index("--sensor-aug-prob") + 1] == "0.3"
    assert command[command.index("--online-aug-prob") + 1] == "0.0"
    assert command[command.index("--data") + 1] == str(tmp_path / "pairs_camera_v3" / "train")

    result = CliRunner().invoke(launch.main, [
        "paired_fm_v3", "--config", str(path), "--dry-run",
        "--paraphrase-prob", "0", "--sensor-aug-prob", "1",
    ])
    assert result.exit_code == 0, result.output
    config = json.loads(result.output)["paired_v3"]
    assert config["paraphrase_prob"] == 0
    assert config["sensor_aug"]["probability"] == 1


def test_v3_dry_run_preview_exposes_single_factor_axes(tmp_path):
    path, _ = machine_file(tmp_path)
    result = CliRunner().invoke(launch.main, [
        "paired_msd_v3", "--config", str(path), "--dry-run",
        "--pair-axes", "--perturbed-fm-weight", "0", "--steps", "10000",
    ])
    assert result.exit_code == 0, result.output
    preview = json.loads(result.output)
    assert preview["paired_v3"]["color_aug"] is False
    assert preview["paired_v3"]["shared_prompt"] is False
    assert preview["paired_v3"]["paraphrase_prob"] == 0.2
    assert preview["paired_v3"]["sensor_aug"]["probability"] == 0.0
    axes = preview["axes"]
    assert axes["mode"] == "single_factor_4axis"
    assert axes["single_factor_isolation"] is True
    assert axes["perturbed_fm_weight"] == 0.0
    assert axes["axis_probs"] == {
        "camera": 0.45, "sensor": 0.2, "photometric": 0.15, "language": 0.2}
    command = preview["command"]
    assert "--pair-axes" in command
    assert command[command.index("--perturbed-fm-weight") + 1] == "0.0"
    assert command[command.index("--steps") + 1] == "10000"
    assert command[command.index("--sensor-aug-prob") + 1] == "0.0"

    bad = CliRunner().invoke(launch.main, [
        "aefd", "--config", str(path), "--dry-run", "--pair-axes",
    ])
    assert bad.exit_code != 0
    assert "paired v3" in bad.output


def test_v3_launcher_refuses_v2_data_contract_before_launch(tmp_path):
    path, capture = machine_file(tmp_path)
    # Turn the v3 sibling into a v2-looking cache to check the explicit protocol error.
    (tmp_path / "pairs_camera_v3" / "train.json").write_text(
        json.dumps({"protocol": "paired_fixed_v2"}))
    result = CliRunner().invoke(launch.main, ["paired_fm_v3", "--config", str(path), "--dry-run"])
    assert result.exit_code != 0
    assert "paired_camera_v3" in result.output
    assert not Path(f"{capture}.argv").exists()


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("failure", ["build", "readback", "threshold", "empty"])
def test_v3_rejects_stale_or_invalid_manifest_before_starting_workers(tmp_path, dry_run, failure):
    config, capture = machine_file(tmp_path)
    root = tmp_path / "pairs_camera_v3"
    path = root / "train.json"
    payload = json.loads(path.read_bytes())
    if failure in ("build", "readback"):
        (root / f"{failure}.json").write_text(json.dumps({
            "protocol": payload["protocol"], "train_manifest_sha256": "stale",
        }))
        error = "digest differs"
    else:
        if failure == "threshold":
            payload["settings"] = {"min_target_pixels": 0}
            error = "min_target_pixels"
        else:
            payload["records"] = []
            error = "empty training manifest"
        path.write_text(json.dumps(payload))
    argv = ["paired_fm_v3", "--config", str(config)]
    if dry_run:
        argv.append("--dry-run")
    result = CliRunner().invoke(launch.main, argv)
    assert result.exit_code != 0
    assert error in result.output
    assert not Path(f"{capture}.argv").exists()
