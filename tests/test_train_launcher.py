"""Exercise the shell entrypoints through the trainer parser, with torchrun replaced by a recorder."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from ecsd.train import distillation_enabled, parse_args, teacher_metadata


@pytest.fixture
def launch(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("train.sh", "cluster_train.sh"):
        source = Path(__file__).resolve().parents[1] / "scripts" / name
        if name == "cluster_train.sh" and not source.exists():
            continue  # machine-local wrapper, not shipped in the repository
        shutil.copyfile(source, scripts / name)
    base = tmp_path / "pi05_base_jax2pt"
    pairs = tmp_path / "official" / "pairs_v2"
    tokenizer = tmp_path / "big_vision" / "paligemma_tokenizer.model"
    for path in (base, pairs, tokenizer.parent):
        path.mkdir(parents=True)
    for path in (base / "model.safetensors", tokenizer, tmp_path / "stats.json", tmp_path / "bank.json"):
        path.touch()
    # Record distinct argv elements, including paths with spaces, without starting any processes on GPU.
    recorder = tmp_path / "record argv"
    recorder.write_text("#!/usr/bin/env bash\nprintf '%s\\0' \"$@\" > \"$CAPTURE\"\necho launched\n")
    recorder.chmod(0o700)
    capture = tmp_path / "argv"
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "OPENPI_DATA_HOME": str(tmp_path),
        "ECSD_INIT": str(base),
        "ECSD_PAIRS": str(pairs),
        "ECSD_NORM_STATS": str(tmp_path / "stats.json"),
        "ECSD_PARAPHRASES": str(tmp_path / "bank.json"),
        "OFFICIAL_DATA": str(pairs.parent),
        "PYTHON": str(recorder),
        "CAPTURE": str(capture),
        "GPUS": "8",
        "TEACHER_EMA_DEVICE": "cuda",
        "SAVE_TRAINING_STATE": "1",
        "LOG_EVERY": "50",
    }

    def run(*options, script="train.sh", mode="continuous_ema", overrides=None, error=None):
        if not (scripts / script).exists():
            pytest.skip(f"Machine-local launcher {script} is not present")
        capture.unlink(missing_ok=True)
        result = subprocess.run(
            ["bash", str(scripts / script), mode, *options],
            env=env | (overrides or {}), cwd=tmp_path, capture_output=True, text=True, check=False, timeout=30,
        )
        if error is not None:
            assert result.returncode == 2, result
            assert error in result.stderr
            assert not capture.exists()
            return None
        assert result.returncode == 0, result.stderr
        argv = capture.read_bytes().decode().rstrip("\0").split("\0")
        assert argv[:2] == ["-m", "torch.distributed.run"]
        assert argv.count("--seed") == 1
        assert argv.count("--sd-target-share") == 1
        return parse_args(argv[argv.index("--init"):])

    return run


@pytest.mark.parametrize("seed", [42, 43, 44])
def test_cluster_forwards_the_control_flag_to_the_trainer(launch, tmp_path, seed):
    # The base wrapper consumes --tag=... and passes the other two options downstream.
    fm = launch("--sd-target-share=0", f"--seed={seed}", script="cluster_train.sh",
                overrides={"RUN_TAG": "_control"})
    sd = launch("--sd-target-share", "0.2", "--seed", str(seed), "--tag", "_main", script="cluster_train.sh")
    assert fm.seed == sd.seed == seed
    assert fm.sd_target_share == 0
    assert sd.sd_target_share == pytest.approx(0.2)
    assert fm.aefd_weight == sd.aefd_weight == 0
    assert not distillation_enabled(fm)
    assert distillation_enabled(sd)
    assert teacher_metadata(fm, distillation_enabled(fm))["teacher_mode"] == "none"
    assert teacher_metadata(sd, distillation_enabled(sd))["teacher_mode"] == "ema"
    assert {key for key in vars(fm) if getattr(fm, key) != getattr(sd, key)} == {"out", "sd_target_share"}
    assert fm.task_warmup == 10_000
    assert fm.steps == 30_000
    assert fm.batch * fm.accum == 256
    assert fm.ema == pytest.approx(0.999)
    assert fm.teacher_ema_every == 1
    assert Path(fm.out) == tmp_path / "runs" / "continuous_ema_control"
    for args in (fm, sd):
        assert (Path(args.out) / "console.log").read_text().strip() == "launched"


def test_direct_defaults_environment_and_cli_precedence(launch):
    default = launch()
    assert default.sd_stop_step == 0
    assert launch(overrides={"SD_STOP_STEP": "20000"}).sd_stop_step == 20000
    assert default.sd_target_share == pytest.approx(0.2)
    assert default.seed == 42
    env = {"SD_TARGET_SHARE": "0", "SEED": "43"}
    fm = launch(overrides=env)
    assert fm.sd_target_share == 0
    assert fm.seed == 43
    sd = launch("--sd-target-share=0.2", "--seed=44", overrides=env)
    assert sd.sd_target_share == pytest.approx(0.2)
    assert sd.seed == 44


@pytest.mark.parametrize(("options", "error"), [
    (["--sd-target-shrae=0"], "unexpected argument"),
    (["--sd-target-share="], "missing value"),
    (["--sd-target-share", "--seed=42"], "missing value"),
    (["--sd-target-share=0.5"], "SD_TARGET_SHARE"),
    (["--seed=-1"], "invalid training seed"),
    (["--seed"], "missing value"),
    (["--sd-target-share=0", "--sd-target-share=0.2"], "duplicate option"),
])
def test_mistakes_stop_before_launch(launch, options, error):
    launch(*options, error=error)


def test_previous_control_is_preserved_even_on_cluster(launch, tmp_path):
    out = tmp_path / "runs" / "continuous_ema_control"
    out.mkdir(parents=True)
    (out / "args.json").write_text('{"sd_target_share":0.2}')
    (out / "console.log").write_text("original")
    launch("--sd-target-share=0", "--tag=_control", script="cluster_train.sh", error="existing continuous run")
    assert (out / "console.log").read_text() == "original"


def test_legacy_modes_preserve_positional_calibration_arm(launch):
    calibration = launch("direct_vel", mode="calibrate")
    assert calibration.calibrate_grad_share == 50
    assert distillation_enabled(calibration)
    assert not calibration.freeze_expert
    assert Path(calibration.out).name == "calib_direct_vel"
    assert not distillation_enabled(launch(mode="full_fm"))
    launch("--sd-target-share=0", mode="full_fm", error="requires continuous_ema")
