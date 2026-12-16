"""Real pi0.5 GPU interface verification for the real-robot AEFD three-arm training path.

This is **not** a tiny-model smoke and has no CPU/stub fallback.  It refuses to run unless:
  * a real CUDA GPU is available;
  * a released ``pi05_base_jax2pt`` checkpoint directory is supplied;
  * the OpenPI/AEFD training environment (``bash scripts/setup.sh``) is installed;
  * the dataset is an explicitly isolated ``test_only`` converter output
    (``mode='test_only'`` + ``TEST_ONLY_DO_NOT_TRAIN`` marker).

For each arm (``augfm``, ``aefd`` [NOSD], ``same_view``) it runs one real microbatch through the
same ``build_model`` / ``freeze_unused_parameters`` / ``VelocityNet`` / ``direct_step`` /
``MasterWeightAdamW`` / ``ModelEMA`` / ``save_student`` / ``save_ema`` code used by training,
checks the real-robot camera/view/normalisation invariants, verifies backward gradients and EMA
update, saves and reloads the actual base-initialised checkpoints, and runs real pi0.5 7-D action
inference from the reloaded checkpoint.  Outputs are written under a fresh directory carrying
``TEST_ONLY_DO_NOT_TRAIN`` and must never be used as formal experiment weights.
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
from pathlib import Path

from aefd.real_robot_contract import (
    ACTION_LAYOUT,
    MODEL_ACTION_DIM,
    REAL_ACTION_DIM,
    REAL_ROBOT_AUGMENT_SLOTS,
    REAL_STATE_DIM,
    STATE_LAYOUT,
    TEST_ONLY_MARKER,
    RealRobotPairedDataset,
    decode_real_robot_actions,
    load_real_robot_norm_stats,
    parse_real_robot_norm_stats,
    validate_real_robot_dataset,
)


def _all_finite(tensors) -> bool:
    import torch

    for tensor in tensors:
        if not bool(torch.isfinite(tensor).all()):
            return False
    return True


def _tensor_batch(samples) -> dict:
    import numpy as np
    import torch

    out = {}
    keys = set(samples[0])
    for key in keys:
        values = [sample[key] for sample in samples]
        if isinstance(values[0], np.ndarray):
            out[key] = torch.from_numpy(np.stack(values))
        else:
            out[key] = values
    return out


def _write_test_only_marker(out: Path) -> None:
    (out / TEST_ONLY_MARKER).write_text(
        "TEST ONLY OUTPUT - REAL pi0.5 GPU INTERFACE VERIFICATION\n"
        "DO NOT USE THESE CHECKPOINTS OR RESULTS FOR FORMAL EXPERIMENTS\n",
        encoding="utf-8",
    )


def _run_arm(args, arm: str, dataset_dir: Path, out: Path) -> dict:
    import torch
    from torch import nn

    from aefd.arms import MAIN_ARM
    from aefd.checkpoint import save_ema, save_student
    from aefd.ema import ModelEMA
    from aefd.flow import VelocityNet
    from aefd.model import ACTION_DIM_REAL, CAMERA_SLOTS, CLEAN, PERTURBED, build_model, freeze_unused_parameters, model_config, sample_actions
    from aefd.objective import direct_step
    from aefd.optim import MasterWeightAdamW, clip_grad_norm_fp32
    from aefd.real_robot_inputs import RealRobotInputs
    from aefd.train import EMA_DECAY, build_reference_model, optimizer_ema_step

    if not torch.cuda.is_available():
        raise SystemExit("real-robot GPU verification requires CUDA; refusing CPU or substitute-network fallback")
    device = torch.device(args.device if args.device.startswith("cuda") else "cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dataset = RealRobotPairedDataset(
        dataset_dir, horizon=args.action_horizon, seed=args.seed, split="train",
        include_clean=(arm == MAIN_ARM), allow_test_only=True, verify_files=True,
    )
    n = len(dataset)
    samples = [dataset[(args.sample_offset + i) % n] for i in range(args.batch)]
    batch = _tensor_batch(samples)
    norm_doc = json.loads((dataset_dir / "norm_stats.json").read_text(encoding="utf-8"))
    norm_arrays = parse_real_robot_norm_stats(norm_doc, expected_test_only=True)
    norm_stats = load_real_robot_norm_stats(dataset_dir / "norm_stats.json", expected_test_only=True)
    config = model_config(action_horizon=args.action_horizon)
    if config.discrete_state_input:
        raise SystemExit("pi05_libero/real-robot training expects discrete_state_input=False")
    if int(config.action_dim) != MODEL_ACTION_DIM:
        raise SystemExit(f"unexpected model action_dim {config.action_dim}, expected {MODEL_ACTION_DIM}")
    inputs = RealRobotInputs(
        norm_stats=norm_stats, action_dim=config.action_dim, max_token_len=args.train_max_token_len,
        discrete_state=False, reject_truncation=True,
    )
    if str(batch["prompt"][0]) != str(dataset.instruction) or list(batch["prompt"]) != list(batch["prompt_perturbed"]):
        raise AssertionError("real-robot student/teacher prompts are not the single shared instruction")

    student = build_model(config, args.init, device, attention=args.attention, precision="bf16")
    freeze_unused_parameters(student)
    reference_model = build_reference_model(student) if arm != "augfm" else None
    reference_net_core = VelocityNet(reference_model, image_keys=CAMERA_SLOTS).eval() if reference_model is not None else None
    student_net_core = VelocityNet(student, image_keys=CAMERA_SLOTS)
    ema = ModelEMA(student)
    optim = MasterWeightAdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)

    class CaptureNet(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.calls = []

        def forward(self, observation, x_t, time):
            self.calls.append((observation, x_t.detach().clone(), time.detach().clone(), torch.is_grad_enabled()))
            return self.inner(observation, x_t, time)

    student_wrap = CaptureNet(student_net_core)
    reference_wrap = CaptureNet(reference_net_core) if reference_net_core is not None else None

    # Plain (non-augmented) observations for checking the real camera slots before the step.
    plain_student = inputs.observation(batch, image_key=PERTURBED, device=device)
    plain_clean = inputs.observation(batch, image_key=CLEAN, device=device) if arm == MAIN_ARM else None
    actions32 = inputs.actions(batch, device)
    if tuple(actions32.shape[-1:]) != (MODEL_ACTION_DIM,) or tuple(actions32.shape[:2]) != (args.batch, args.action_horizon):
        raise AssertionError(f"actions padding shape mismatch: {tuple(actions32.shape)}")
    if bool(torch.count_nonzero(actions32[..., REAL_ACTION_DIM:])):
        raise AssertionError("32-channel action padding is not zero after normalisation")
    if tuple(plain_student.state.shape[-1:]) != (MODEL_ACTION_DIM,) or tuple(plain_student.state.shape[:1]) != (args.batch,):
        raise AssertionError("state padding shape mismatch")
    for slot in CAMERA_SLOTS:
        if plain_student.images[slot].shape[-2:] != (224, 224) or not bool(plain_student.image_masks[slot].all()):
            raise AssertionError(f"active camera slot {slot} malformed")
    if bool(plain_student.image_masks["right_wrist_0_rgb"].any()) or bool(torch.count_nonzero(plain_student.images["right_wrist_0_rgb"])):
        raise AssertionError("pad camera slot must be masked false and zero")
    if arm == MAIN_ARM and not torch.equal(plain_clean.images[CAMERA_SLOTS[1]], plain_student.images[CAMERA_SLOTS[1]]):
        raise AssertionError("dataset's shared wrist differs before augmentation")

    weight = 0.0 if arm == "augfm" else float(args.sd_lambda)
    reference_synced = reference_model is None
    if reference_model is not None:
        # Emulate the trainer's first-active-step teacher sync (EMA shadow initially equals Base).
        ema.copy_into(reference_model)
        reference_synced = True
    terms = direct_step(
        student_wrap, reference_wrap, student, inputs, batch, device, arm=arm, weight=weight,
        online_aug_prob=args.online_aug_prob, augment_slots=REAL_ROBOT_AUGMENT_SLOTS,
    )
    if terms.demo_row.shape != (args.batch,):
        raise AssertionError(f"FM row loss shape {tuple(terms.demo_row.shape)} != {(args.batch,)}")
    if arm == "augfm":
        if terms.reference_forward or bool(torch.count_nonzero(terms.sd_row)):
            raise AssertionError("augfm must not run a reference forward or produce SD loss")
    elif not terms.reference_forward:
        raise AssertionError(f"{arm} did not run the reference forward")

    student_call = student_wrap.calls[0]
    student_obs, student_x, student_t, _ = student_call
    checks = {
        "student_scene_changed_by_online_aug_prob": bool(
            not torch.equal(student_obs.images[CAMERA_SLOTS[0]], plain_student.images[CAMERA_SLOTS[0]])
        ),
        "student_shared_wrist_unchanged_by_augmentation": bool(
            torch.equal(student_obs.images[CAMERA_SLOTS[1]], plain_student.images[CAMERA_SLOTS[1]])
        ),
        "camera_masks_ok": True,
    }
    if reference_wrap is not None and reference_wrap.calls:
        teacher_obs, teacher_x, teacher_t, teacher_grad = reference_wrap.calls[0]
        if teacher_grad:
            raise AssertionError("teacher forward ran with grad enabled")
        if not torch.equal(teacher_x, student_x) or not torch.equal(teacher_t, student_t):
            raise AssertionError("student and teacher do not share flow coordinates x_t/time")
        if not torch.equal(teacher_obs.images[CAMERA_SLOTS[1]], student_obs.images[CAMERA_SLOTS[1]]):
            raise AssertionError("teacher/student shared wrist model inputs differ")
        if not torch.equal(teacher_obs.state, student_obs.state):
            raise AssertionError("teacher/student state model inputs differ")
        if not torch.equal(teacher_obs.tokenized_prompt, student_obs.tokenized_prompt) or not torch.equal(
            teacher_obs.tokenized_prompt_mask, student_obs.tokenized_prompt_mask
        ):
            raise AssertionError("teacher/student language tokens differ")
        if arm == "same_view":
            if teacher_obs is not student_obs:
                raise AssertionError("same_view teacher must reuse the exact student Observation object")
            checks["same_view_reuses_student_observation"] = True
        elif arm == MAIN_ARM:
            if teacher_obs is student_obs:
                raise AssertionError("aefd/nosd teacher must be a distinct observation")
            assert plain_clean is not None
            if not torch.equal(teacher_obs.images[CAMERA_SLOTS[0]], plain_clean.images[CAMERA_SLOTS[0]]):
                raise AssertionError("aefd/nosd teacher scene slot is not external_a clean image")
            if not torch.equal(teacher_obs.images[CAMERA_SLOTS[1]], plain_clean.images[CAMERA_SLOTS[1]]):
                raise AssertionError("aefd/nosd teacher wrist slot is not the clean shared wrist")
            if bool(torch.equal(teacher_obs.images[CAMERA_SLOTS[0]], plain_student.images[CAMERA_SLOTS[0]])):
                raise AssertionError("test fixture's external_a and external_b scenes are identical; cannot verify view swap")
            checks["aefd_teacher_scene_is_external_a"] = True
    elif arm == MAIN_ARM:
        raise AssertionError("aefd/nosd teacher forward missing")

    loss = terms.demo_row.mean() + weight * terms.sd_row.mean()
    if not bool(torch.isfinite(loss)):
        raise AssertionError("training loss is non-finite")
    loss.backward()
    trainable = [p for p in student.parameters() if p.requires_grad]
    missing_grads = sum(1 for p in trainable if p.grad is None)
    if missing_grads:
        raise AssertionError(f"{missing_grads} trainable parameters have no gradient")
    nonfinite_grads = sum(1 for p in trainable if not bool(torch.isfinite(p.grad).all()))
    if nonfinite_grads:
        raise AssertionError(f"{nonfinite_grads} trainable parameters have non-finite gradients")
    grad_norm = clip_grad_norm_fp32(student.parameters(), max_norm=args.clip)
    if not (isinstance(grad_norm, float) and torch.isfinite(torch.tensor(grad_norm)) and grad_norm > 0.0):
        raise AssertionError(f"non-positive or non-finite gradient norm: {grad_norm}")

    optimizer_ema_step(
        optim, ema, EMA_DECAY, reference_model, reference_synced,
        fused_ema=bool(args.fused_ema and reference_model is not None and device.type == "cuda"),
    )
    if ema.updates != 1:
        raise AssertionError(f"EMA updates={ema.updates}, expected 1")
    if not _all_finite(ema.shadow):
        raise AssertionError("EMA shadow contains non-finite values after update")
    if not _all_finite([p.detach() for p in student.parameters() if p.requires_grad]):
        raise AssertionError("student parameters are non-finite after optimizer step")
    if reference_model is not None:
        if not _all_finite([p.detach() for p in reference_model.parameters() if p.requires_grad]):
            raise AssertionError("EMA teacher contains non-finite values after update")
    if arm == "same_view":
        sd_mean = float(terms.sd_row.mean().detach())
        if not (sd_mean >= 0.0 and torch.isfinite(torch.tensor(sd_mean))):
            raise AssertionError("same_view SD loss invalid")
    else:
        sd_mean = float(terms.sd_row.mean().detach())
    fm_mean = float(terms.demo_row.mean().detach())
    total_loss = float(loss.detach())
    ema_updates = int(ema.updates)
    reference_synced_record = bool(reference_synced and reference_model is not None)
    trainable_param_count = int(sum(p.numel() for p in trainable))

    out_arm = out / arm
    out_arm.mkdir(parents=True, exist_ok=True)
    meta = {
        "objective": "fm_only" if arm == "augfm" else "sd",
        "arm": arm,
        "dataset_kind": "real_robot",
        "test_only": True,
        "formal_training_performed": False,
        "weights_for_formal_experiments": False,
        "note": "real pi0.5 Base GPU interface verification on isolated test_only data; never use for formal experiments",
        "real_robot_contract": {
            "real_state_dim": REAL_STATE_DIM,
            "real_action_dim": REAL_ACTION_DIM,
            "model_action_dim": MODEL_ACTION_DIM,
            "state_layout": list(STATE_LAYOUT),
            "action_layout": list(ACTION_LAYOUT),
            "student_cameras": ["external_b", "wrist"],
            "teacher_cameras": ["external_a", "wrist"],
            "shared_wrist_augmented": False,
            "augment_slots": list(REAL_ROBOT_AUGMENT_SLOTS),
            "same_view_teacher": "reuse_student_observation_verbatim",
            "image_rotation_deg": 0,
            "normalization": "quantile_q01_q99_no_clip",
            "padding": "zero_after_normalize_to_32",
            "fm_channels": MODEL_ACTION_DIM,
            "sd_channels": ACTION_DIM_REAL,
        },
        "init": str(Path(args.init).resolve()),
        "seed": args.seed,
        "online_aug_prob": args.online_aug_prob,
        "ema_decay": EMA_DECAY,
        "ema_updates": ema.updates,
        "checkpoint_precision": "bf16",
        "trainable_parameters": sum(p.numel() for p in trainable),
    }
    student_path = save_student(student, out_arm, "final", norm_stats, meta)
    ema_path = save_ema(ema, student, out_arm, "final_ema", norm_stats, meta)
    for ckpt in (student_path, ema_path):
        if not (ckpt / "model.safetensors").is_file() or not (ckpt / "aefd.json").is_file():
            raise AssertionError(f"checkpoint incomplete: {ckpt}")
        if not (ckpt / "assets" / "physical-intelligence" / "libero" / "norm_stats.json").is_file():
            raise AssertionError(f"checkpoint norm_stats asset missing: {ckpt}")
    if json.loads((ema_path / "aefd.json").read_text(encoding="utf-8")).get("weights") != "ema":
        raise AssertionError("EMA checkpoint aefd.json does not mark weights=ema")
    if json.loads((student_path / "aefd.json").read_text(encoding="utf-8")).get("dataset_kind") != "real_robot":
        raise AssertionError("student checkpoint aefd.json lacks real_robot metadata")

    del optim, reference_wrap, student_wrap, reference_net_core, student_net_core, ema, trainable
    del reference_model, student, loss, terms
    del plain_student, plain_clean, student_obs, student_call, batch, samples, dataset
    gc.collect()
    torch.cuda.empty_cache()

    # Reload the saved real 3.6B student checkpoint and run real 7-D action inference.
    reloaded_student = build_model(config, student_path, device, attention=args.attention, precision="bf16")
    reloaded_student.eval()
    reloaded_model_class = type(reloaded_student).__name__

    # Rebuild one real observation from the same isolated test data for inference.
    inf_dataset = RealRobotPairedDataset(
        dataset_dir, horizon=args.action_horizon, seed=args.seed, split="train",
        include_clean=(arm == MAIN_ARM), allow_test_only=True, verify_files=True,
    )
    inf_samples = [inf_dataset[(args.sample_offset + i) % len(inf_dataset)] for i in range(args.batch)]
    inf_batch = _tensor_batch(inf_samples)
    inf_inputs = RealRobotInputs(
        norm_stats=load_real_robot_norm_stats(dataset_dir / "norm_stats.json", expected_test_only=True),
        action_dim=config.action_dim, max_token_len=args.train_max_token_len, discrete_state=False, reject_truncation=True,
    )
    with torch.no_grad():
        observation = inf_inputs.observation(inf_batch, image_key=PERTURBED, device=device)
        generator = torch.Generator(device=device).manual_seed(args.seed + 12345)
        chunks = sample_actions(
            reloaded_student, observation, seeds=1, num_steps=args.inference_steps,
            generator=generator, image_keys=CAMERA_SLOTS,
        )
        if tuple(chunks.shape) != (args.batch, 1, args.action_horizon, REAL_ACTION_DIM):
            raise AssertionError(f"pi0.5 inference shape {tuple(chunks.shape)} != {(args.batch, 1, args.action_horizon, REAL_ACTION_DIM)}")
        if not bool(torch.isfinite(chunks).all()):
            raise AssertionError("pi0.5 inference output contains non-finite values")
        chunks_np = chunks[:, 0].detach().cpu().numpy()
    decoded = decode_real_robot_actions(chunks_np, norm_arrays)
    if tuple(decoded.shape) != (args.batch, args.action_horizon, REAL_ACTION_DIM) or not bool(torch.isfinite(torch.from_numpy(decoded)).all()):
        raise AssertionError("decoded real-robot 7-D inference output invalid")
    del reloaded_student, observation
    gc.collect()
    torch.cuda.empty_cache()

    # Reload the EMA checkpoint into a real model too, then release it.
    reloaded_ema = build_model(config, ema_path, device, attention=args.attention, precision="bf16")
    reloaded_ema.eval()
    reloaded_ema_ok = True
    del reloaded_ema
    gc.collect()
    torch.cuda.empty_cache()

    result = {
        "arm": arm,
        "status": "passed",
        "gpu": {"name": torch.cuda.get_device_name(device), "index": int(device.index or 0)},
        "model": {"class": reloaded_model_class, "dtype": "bfloat16", "device": str(device)},
        "batch_size": args.batch,
        "action_horizon": args.action_horizon,
        "loss": {"fm_row_mean": fm_mean, "sd_row_mean": sd_mean, "total": total_loss},
        "gradients": {"trainable_parameters": trainable_param_count, "missing_grads": missing_grads, "nonfinite_grads": nonfinite_grads, "grad_norm": float(grad_norm)},
        "ema": {"updates": ema_updates, "all_finite": True, "reference_model_synced": reference_synced_record},
        "checks": checks,
        "checkpoints": {"student": str(student_path), "ema": str(ema_path), "student_reload_ok": True, "ema_reload_ok": reloaded_ema_ok},
        "inference": {"shape": list(chunks.shape), "decoded_real_shape": list(decoded.shape), "finite": True, "num_steps": args.inference_steps, "weights": "reloaded_student"},
    }
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", required=True, type=Path, help="released pi05_base_jax2pt checkpoint directory")
    p.add_argument("--dataset", required=True, type=Path, help="explicitly isolated test_only converter output directory")
    p.add_argument("--out", required=True, type=Path, help="fresh output directory (will be marked TEST_ONLY_DO_NOT_TRAIN)")
    p.add_argument("--arms", default="augfm,aefd,same_view", help="comma-separated arms from augfm,aefd,same_view")
    p.add_argument("--action-horizon", type=int, default=10)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--train-max-token-len", type=int, default=48)
    p.add_argument("--online-aug-prob", type=float, default=1.0, help="default 1.0 so the one step exercises wrist-augmentation protection")
    p.add_argument("--sd-lambda", type=float, default=0.07)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample-offset", type=int, default=0)
    p.add_argument("--inference-steps", type=int, default=2)
    p.add_argument("--attention", choices=("sdpa", "eager"), default="sdpa")
    p.add_argument("--fused-ema", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args(argv)

    from aefd.arms import ARMS
    import torch

    if not torch.cuda.is_available():
        print(json.dumps({"status": "blocked", "reason": "CUDA GPU unavailable; real pi0.5 GPU verification requires a real GPU and pi05_base_jax2pt weights. Refusing CPU/substitute-network fallback."}, ensure_ascii=False))
        return 2
    if Path(args.init).resolve().name != "pi05_base_jax2pt" or not (Path(args.init) / "model.safetensors").is_file():
        print(json.dumps({"status": "blocked", "reason": f"--init must be a real pi05_base_jax2pt directory with model.safetensors, got {args.init}"}, ensure_ascii=False))
        return 2
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms or any(a not in ARMS for a in arms):
        print(json.dumps({"status": "blocked", "reason": f"invalid --arms {arms}; valid={list(ARMS)}"}, ensure_ascii=False))
        return 2
    if args.batch < 1 or args.action_horizon < 1:
        print(json.dumps({"status": "blocked", "reason": "--batch and --action-horizon must be positive"}, ensure_ascii=False))
        return 2
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        print(json.dumps({"status": "blocked", "reason": f"--out must be absent or empty: {out}"}, ensure_ascii=False))
        return 2
    out.mkdir(parents=True, exist_ok=True)
    _write_test_only_marker(out)
    dataset_dir = Path(args.dataset)
    try:
        contract = validate_real_robot_dataset(dataset_dir, allow_test_only=True, verify_files=False)
    except Exception as exc:
        print(json.dumps({"status": "blocked", "reason": f"dataset rejected: {type(exc).__name__}: {exc}"}, ensure_ascii=False))
        return 2
    if int(contract["action_horizon"]) != int(args.action_horizon):
        print(json.dumps({"status": "blocked", "reason": f"--action-horizon {args.action_horizon} != dataset horizon {contract['action_horizon']}"}, ensure_ascii=False))
        return 2
    results = {}
    for arm in arms:
        results[arm] = _run_arm(args, arm, dataset_dir, out)
        (out / "result.json").write_text(
            json.dumps({"status": "passed", "test_only": True, "formal_training_performed": False, "arms": results}, indent=2),
            encoding="utf-8",
        )
    summary = {
        "status": "passed",
        "test_only": True,
        "formal_training_performed": False,
        "weights_for_formal_experiments": False,
        "arms": {arm: {"loss": r["loss"], "ema": r["ema"], "inference": r["inference"]} for arm, r in results.items()},
        "out": str(out),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
