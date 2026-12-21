"""Config-driven launcher for direct-from-Base training."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import click
import yaml

from aefd.arms import ARMS, MAIN_ARM, V3_DEFAULTS, arm_spec
from aefd.data.axes_v3 import axes_config, parse_axis_probs, parse_photometric_params
from aefd.data.paired_protocol import PROTOCOL_V3, V3_MIN_TARGET_PIXELS, camera_manifest_identity, read_manifest
from aefd.data.sensor_v3 import sensor_config

REPO = Path(__file__).resolve().parents[1]
TRAIN_CONFIG = REPO / "configs" / "train.yaml"
MACHINE_CONFIG = REPO / "configs" / "machine.local.yaml"
MACHINE_KEYS = ("init", "norm_stats", "data", "paired_data", "paraphrase_file", "output_root",
                "cache_root", "openpi_data_home", "gpus", "master_port", "env")


def _path(value, base: Path = REPO) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _load_yaml(path: Path) -> dict:
    if not path.is_file():
        raise click.ClickException(f"config file not found: {path}")
    loaded = yaml.safe_load(path.read_text()) or {}
    if not isinstance(loaded, dict):
        raise click.ClickException(f"config must be a mapping: {path}")
    return loaded


def _camera_training_path(settings: dict) -> Path:
    """Honor a rebuilt v3 cache even when it has a different directory name."""
    data = _path(settings["data"])
    candidates = [data]
    if settings.get("paired_data"):
        candidates.append(_path(settings["paired_data"]))
    for candidate in candidates:
        if candidate.name != "train":
            continue
        manifest = candidate.parent / "train.json"
        if candidate.parent.name in ("pairs_camera_v3", f"pairs_camera_v3_min{V3_MIN_TARGET_PIXELS}"):
            return candidate
        if manifest.is_file():
            try:
                if json.loads(manifest.read_bytes()).get("protocol") == PROTOCOL_V3:
                    return candidate
            except (ValueError, AttributeError) as exc:
                raise click.ClickException(f"Invalid paired manifest at {manifest}: {exc}") from exc
    root = data.parent.parent if data.name == "train" else data.parent
    for name in (f"pairs_camera_v3_min{V3_MIN_TARGET_PIXELS}", "pairs_camera_v3"):
        sibling = root / name / "train"
        if sibling.is_dir() and (sibling.parent / "train.json").is_file():
            return sibling
    return data


def _camera_manifest_summary(data: Path) -> dict:
    """Check the same bytes for dry runs and real launches, before starting torchrun."""
    path = data.parent / "train.json"
    if data.name != "train" or not path.is_file():
        raise click.ClickException(f"{PROTOCOL_V3} requires a train/ directory with train.json: {path}")
    try:
        manifest, digest = read_manifest(path, "train")
        identity = camera_manifest_identity(path.parent, manifest, digest)
        records = manifest["records"]
        if not records or any(int(row["frames"]) < 1 for row in records):
            raise ValueError("empty training manifest or demonstration")
        return {
            "sha256": digest,
            "tasks": len({(row["suite"], row["task"]) for row in records}),
            "demonstrations": len(records),
            "frame_pairs": sum(int(row["frames"]) for row in records),
            "wrist_mask": manifest["wrist_mask"],
            "min_target_pixels": identity["min_target_pixels"],
        }
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise click.ClickException(f"Invalid {PROTOCOL_V3} training data at {path}: {exc}") from exc


def build_settings(config_path: Path, arm: str, overrides: dict) -> dict:
    defaults = dict(_load_yaml(TRAIN_CONFIG).get("defaults", {}))
    spec = arm_spec(arm)
    if spec.is_v3:
        defaults.update(V3_DEFAULTS)
    machine = _load_yaml(config_path)
    unknown = set(machine) - set(MACHINE_KEYS) - set(defaults)
    if unknown:
        raise click.ClickException(f"unknown keys in {config_path}: {sorted(unknown)}")
    settings = dict(defaults)
    settings.update({key: value for key, value in machine.items() if key != "env"})
    settings["env"] = dict(machine.get("env", {}))
    settings.update({key: value for key, value in overrides.items() if value is not None})
    settings["arm"] = arm
    if settings.get("gpus") is None or int(settings["gpus"]) < 1:
        raise click.ClickException("--gpus must be a positive integer")
    if settings.get("benchmark"):
        settings.update(log_every=1, save_every=0, diagnostics=False)
    if not spec.needs_sd:
        settings["sd_lambda"] = 0.0
    if not spec.online_aug:
        settings["online_aug_prob"] = 0.0
    if not spec.is_v3 and overrides.get("sensor_aug_prob") is not None:
        raise click.ClickException("--sensor-aug-prob is only available for paired v3 arms")
    if spec.is_v3:
        for key in ("paraphrase_prob", "sensor_aug_prob"):
            if not 0 <= float(settings[key]) <= 1:
                raise click.ClickException(f"{key} must be in [0, 1]")
        try:
            weight = float(settings.get("perturbed_fm_weight", 1.0))
        except (TypeError, ValueError) as exc:
            raise click.ClickException("--perturbed-fm-weight must be a number") from exc
        axes_requested = (
            bool(settings.get("pair_axes"))
            or settings.get("axis_probs") is not None
            or settings.get("photometric_params") is not None
            or weight != 1.0
        )
        try:
            probs = parse_axis_probs(settings.get("axis_probs"))
            photo = parse_photometric_params(settings.get("photometric_params"))
            config = axes_config(probs, photo, perturbed_fm_weight=weight) if axes_requested else None
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        if axes_requested:
            settings["pair_axes"] = True
            settings["perturbed_fm_weight"] = weight
            # Single-factor isolation: the axis sampler owns all sensor/color changes.
            settings["sensor_aug_prob"] = 0.0
            settings["_axes_config"] = config
        if overrides.get("data") is None:
            settings["data"] = _camera_training_path(settings)
    elif spec.fixed_pairing:
        settings["paraphrase_prob"] = 1.0
        if overrides.get("data") is None:
            if settings.get("paired_data"):
                settings["data"] = settings["paired_data"]
            elif _path(settings["data"]).name == "pairs_v2":
                parent = _path(settings["data"]).parent
                for version in ("pairs_fixed_v2", "pairs_fixed_v1"):
                    if (parent / version / "dev.json").is_file():
                        settings["data"] = parent / version / "train"
                        break
    else:
        axes_requested = (
            bool(settings.get("pair_axes"))
            or settings.get("axis_probs") is not None
            or settings.get("photometric_params") is not None
            or float(settings.get("perturbed_fm_weight", 1.0) or 1.0) != 1.0
        )
        if axes_requested:
            raise click.ClickException("--pair-axes and axis options require a paired v3 arm")
        settings.update(compact_vocab=False, packed_attention=False, paired_sync="ddp")
    return settings


def build_command(settings: dict, *, preview: dict | None = None) -> tuple[list[str], dict[str, str], Path]:
    arm = settings["arm"]
    if arm not in ARMS:
        raise click.ClickException(f"unknown arm {arm!r}")
    init = _path(settings["init"])
    norm_stats = _path(settings["norm_stats"])
    data = _path(settings["data"])
    paraphrase_file = _path(settings["paraphrase_file"])
    output_root = _path(settings["output_root"])
    cache_root = _path(settings["cache_root"])
    tag = settings.get("tag") or ""
    if "/" in tag:
        raise click.ClickException("--tag must be a directory suffix")
    out = _path(settings["out"]) if settings.get("out") else output_root / f"direct_base_{arm}{tag}"

    for label, path, kind in (("init", init / "model.safetensors", "file"),
                              ("norm_stats", norm_stats, "file"),
                              ("data", data, "dir"),
                              ("paraphrase_file", paraphrase_file, "file")):
        if kind == "file" and not path.is_file():
            raise click.ClickException(f"{label} is missing: {path}")
        if kind == "dir" and not path.is_dir():
            raise click.ClickException(f"{label} is missing: {path}")
    if init.name != "pi05_base_jax2pt":
        raise click.ClickException(f"direct-from-Base needs pi05_base_jax2pt, got {init}")
    spec = arm_spec(arm)
    if spec.is_v3:
        manifest = _camera_manifest_summary(data)
        if preview is not None:
            preview["train_manifest"] = manifest
    if any((out / name).exists() for name in ("args.json", "metrics.jsonl", "final", "final_ema")):
        raise click.ClickException(f"existing run at {out}; choose a fresh --tag or --out")

    openpi_data_home = settings.get("openpi_data_home")
    child_env = os.environ.copy()
    for key, value in settings["env"].items():
        value = os.path.expandvars(str(value))
        if key == "LD_LIBRARY_PATH" and child_env.get(key):
            value = f"{value}:{child_env[key]}"
        child_env[str(key)] = value
    if openpi_data_home:
        openpi_data_home = _path(openpi_data_home)
        child_env["OPENPI_DATA_HOME"] = str(openpi_data_home)
        tokenizer = openpi_data_home / "big_vision" / "paligemma_tokenizer.model"
        if not tokenizer.is_file():
            raise click.ClickException(f"tokenizer is missing: {tokenizer}")
    pythonpath = [str(REPO), str(REPO / "third_party" / "openpi" / "src")]
    if child_env.get("PYTHONPATH"):
        pythonpath.append(child_env["PYTHONPATH"])
    child_env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    child_env["PYTHONUNBUFFERED"] = "1"
    cache = cache_root / f"direct-base-{arm}{tag}"
    child_env["AEFD_CACHE"] = str(cache)

    port = int(settings.get("master_port", 29531))
    gpus = int(settings["gpus"])
    train_args = [
        "--arm", arm,
        "--init", str(init),
        "--norm-stats", str(norm_stats),
        "--data", str(data),
        "--paraphrase-file", str(paraphrase_file),
        "--out", str(out),
        "--steps", str(int(settings["steps"])),
        "--batch", str(int(settings["batch"])),
        "--accum", str(int(settings["accum"])),
        "--lr", str(settings["lr"]),
        "--min-lr", str(settings["min_lr"]),
        "--warmup", str(int(settings["warmup"])),
        "--clip", str(settings["clip"]),
        "--action-horizon", str(int(settings["action_horizon"])),
        "--online-aug-prob", str(settings["online_aug_prob"]),
        "--paraphrase-prob", str(settings["paraphrase_prob"]),
        "--train-max-token-len", str(int(settings["train_max_token_len"])),
        "--sd-start", str(int(settings["sd_start"])),
        "--sd-ramp", str(int(settings["sd_ramp"])),
        "--sd-lambda", str(settings["sd_lambda"]),
        "--seed", str(int(settings["seed"])),
        "--log-every", str(int(settings["log_every"])),
        "--save-every", str(int(settings["save_every"])),
        "--workers", str(int(settings["workers"])),
    ]
    if spec.is_v3:
        train_args.extend(["--sensor-aug-prob", str(settings["sensor_aug_prob"])])
        if settings.get("pair_axes"):
            train_args.append("--pair-axes")
            if settings.get("axis_probs") is not None:
                value = settings["axis_probs"]
                train_args.extend(["--axis-probs", value if isinstance(value, str) else json.dumps(value)])
            if settings.get("photometric_params") is not None:
                value = settings["photometric_params"]
                train_args.extend(["--photometric-params",
                                   value if isinstance(value, str) else json.dumps(value)])
            train_args.extend(["--perturbed-fm-weight",
                               str(settings.get("perturbed_fm_weight", 1.0))])
    train_args.append("--grad-checkpoint" if settings["grad_checkpoint"] else "--no-grad-checkpoint")
    train_args.append("--compile" if settings["compile"] else "--no-compile")
    train_args.append("--compact-vocab" if settings["compact_vocab"] else "--no-compact-vocab")
    train_args.append("--packed-attention" if settings["packed_attention"] else "--no-packed-attention")
    train_args.extend(["--paired-sync", settings["paired_sync"]])
    if settings.get("benchmark"):
        train_args.append("--benchmark")
    train_args.append("--fused-ema" if settings["fused_ema"] else "--no-fused-ema")
    train_args.append("--diagnostics" if settings["diagnostics"] else "--no-diagnostics")
    command = [
        sys.executable, "-m", "torch.distributed.run",
        "--rdzv-backend", "c10d", "--rdzv-endpoint", f"127.0.0.1:{port}",
        "--nproc-per-node", str(gpus),
        "-m", "aefd.train", *train_args,
    ]
    return command, child_env, out


def _tee(command: list[str], env: dict[str, str], out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "console.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(command, cwd=REPO, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        return process.wait()


@click.command(context_settings={"show_default": True})
@click.argument("arm", type=click.Choice(ARMS), default=MAIN_ARM)
@click.option("--config", "config_path", type=click.Path(path_type=Path, exists=True),
              default=MACHINE_CONFIG, help="Machine profile YAML.")
@click.option("--init", type=click.Path(path_type=Path), default=None)
@click.option("--norm-stats", type=click.Path(path_type=Path), default=None)
@click.option("--data", type=click.Path(path_type=Path), default=None)
@click.option("--paraphrase-file", type=click.Path(path_type=Path), default=None)
@click.option("--out", type=click.Path(path_type=Path), default=None)
@click.option("--output-root", type=click.Path(path_type=Path), default=None)
@click.option("--gpus", type=int, default=None)
@click.option("--steps", type=int, default=None)
@click.option("--batch", type=int, default=None)
@click.option("--accum", type=int, default=None)
@click.option("--workers", type=click.IntRange(min=0), default=None, help="DataLoader processes per rank.")
@click.option("--lr", type=float, default=None)
@click.option("--min-lr", type=float, default=None)
@click.option("--warmup", type=int, default=None)
@click.option("--paraphrase-prob", type=click.FloatRange(0, 1), default=None,
              help="Verified rewrite probability per pair for v3. V2 keeps fixed rewrites.")
@click.option("--sensor-aug-prob", type=click.FloatRange(0, 1), default=None,
              help="Probability of one mild sensor operation, independently per v3 view.")
@click.option("--pair-axes/--no-pair-axes", default=None,
              help="Use the Phase 2 single-factor 4-axis pairing pool (v3 only).")
@click.option("--axis-probs", default=None,
              help="JSON mapping of single-factor axis probabilities (implies --pair-axes).")
@click.option("--photometric-params", default=None,
              help="JSON mapping of photometric (low, high) ranges (implies --pair-axes).")
@click.option("--perturbed-fm-weight", type=float, default=None,
              help="Phase 2B perturbed-branch GT FM weight in [0, 1] (default 1.0).")
@click.option("--train-max-token-len", type=int, default=None)
@click.option("--sd-start", type=int, default=None)
@click.option("--sd-ramp", type=int, default=None)
@click.option("--sd-lambda", type=float, default=None)
@click.option("--seed", type=int, default=None)
@click.option("--tag", default=None)
@click.option("--grad-checkpoint/--no-grad-checkpoint", default=None)
@click.option("--compile/--no-compile", "compile_", default=None)
@click.option("--compact-vocab/--no-compact-vocab", default=None)
@click.option("--packed-attention/--no-packed-attention", default=None)
@click.option("--paired-sync", type=click.Choice(["ddp", "all-gather", "reduce-scatter"]), default=None)
@click.option("--benchmark", is_flag=True, help="Time training without diagnostics or checkpoints.")
@click.option("--fused-ema/--no-fused-ema", default=None,
              help="Fuse FP32 EMA and BF16 teacher updates on CUDA (default on).")
@click.option("--diagnostics/--no-diagnostics", default=None)
@click.option("--dry-run", is_flag=True, help="Print the launch command and exit.")
def main(arm, config_path, init, norm_stats, data, paraphrase_file, out, output_root, gpus,
         steps, batch, accum, workers, lr, min_lr, warmup, paraphrase_prob, sensor_aug_prob,
         pair_axes, axis_probs, photometric_params, perturbed_fm_weight,
         train_max_token_len, sd_start, sd_ramp,
         sd_lambda, seed, tag, grad_checkpoint, compile_, compact_vocab, packed_attention,
         paired_sync, benchmark, fused_ema, diagnostics, dry_run):
    """Train a direct-from-Base arm. The default arm is aefd.

    Historical arms: augfm removes distillation, same_view keeps the EMA teacher and gives
    it the student's exact augmented observation. The paired-protocol arms are clean_fm,
    pert_fm, paired_fm, paired_mse and paired_msd; they use the wrists-masked fixed-pairing
    data contract of the December 18 design. The camera-only full-training arms are
    paired_fm_v3, paired_mse_v3 and paired_msd_v3 (K=2 Beta(2,3) flows, shared
    prompt draw, independent color and sensor augmentation, pairs_camera_v3_min10/train).
    """
    overrides = {
        "init": init, "norm_stats": norm_stats, "data": data,
        "paraphrase_file": paraphrase_file, "out": out, "output_root": output_root,
        "gpus": gpus, "steps": steps, "batch": batch, "accum": accum, "workers": workers,
        "lr": lr, "min_lr": min_lr,
        "paraphrase_prob": paraphrase_prob, "sensor_aug_prob": sensor_aug_prob,
        "pair_axes": pair_axes, "axis_probs": axis_probs,
        "photometric_params": photometric_params, "perturbed_fm_weight": perturbed_fm_weight,
        "warmup": warmup, "train_max_token_len": train_max_token_len,
        "sd_start": sd_start, "sd_ramp": sd_ramp, "sd_lambda": sd_lambda,
        "seed": seed, "tag": tag, "grad_checkpoint": grad_checkpoint, "compile": compile_,
        "compact_vocab": compact_vocab, "paired_sync": paired_sync, "benchmark": benchmark,
        "packed_attention": packed_attention,
        "fused_ema": fused_ema, "diagnostics": diagnostics,
    }
    settings = build_settings(config_path, arm, overrides)
    preview = {}
    command, env, out_dir = build_command(settings, preview=preview if dry_run else None)
    if dry_run:
        preview.update(command=command, cwd=str(REPO), out=str(out_dir),
                       env={key: env[key] for key in ("AEFD_CACHE", "OPENPI_DATA_HOME", "PYTHONPATH")
                            if key in env})
        spec = arm_spec(arm)
        if spec.is_v3:
            preview["paired_v3"] = {
                "pairs_per_update": int(settings["batch"]) * int(settings["accum"]),
                "flow_samples": spec.flow_samples,
                "time_beta": list(spec.time_beta or ()),
                "color_aug": bool(spec.color_aug and not settings.get("pair_axes")),
                "shared_prompt": bool(spec.shared_prompt and not settings.get("pair_axes")),
                "paraphrase_prob": (settings["_axes_config"]["axis_probs"]["language"]
                                    if settings.get("_axes_config") else settings["paraphrase_prob"]),
                "sensor_aug": sensor_config(settings["sensor_aug_prob"]),
                "consistency_shrink": spec.consistency_shrink,
            }
            if settings.get("_axes_config"):
                preview["axes"] = settings["_axes_config"]
        elif spec.fixed_pairing:
            cache = _path(settings["data"]).parent
            if (cache / "dev.json").is_file() and not (cache / "train.json").is_file():
                preview["warning"] = ("No train.json found. Legacy pairs_fixed_v1 lacks full XML replay and "
                                      "same-frame state checks. Use pairs_fixed_v2/train for new comparisons.")
        click.echo(json.dumps(preview, indent=1))
        return
    click.echo(f"arm={arm} out={out_dir} gpus={settings['gpus']}")
    code = _tee(command, env, out_dir)
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
