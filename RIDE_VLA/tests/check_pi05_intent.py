"""Smoke check for the pi0.5 instantiation of the RIDE-VLA recipe.

Mirrors ``check_ecsd_trainer.py``: it verifies the wiring that a 20-step training
run would otherwise only reveal after data loading + DeepSpeed startup, for every
``train_variant``:

    * per-variant forward returns a differentiable total in ``loss``
    * the teacher stays frozen/eval, and its weights actually move under ``update_ema``
    * perturbations never touch action labels
    * the evidence locus records the configured number of layers
    * evidence distillation is non-zero on a genuinely perturbed pair
    * ``predict_action`` returns an action chunk of the right shape

Each variant runs in its own scope and the GPU allocator is drained in between, so
the check fits on a single 48 GB card even though it builds several 3.3B models.

Usage:
    LD_LIBRARY_PATH=$LIBC_ENV/lib python RIDE_VLA/tests/check_pi05_intent.py
    python RIDE_VLA/tests/check_pi05_intent.py --variants base ecsd --batch 1
    python RIDE_VLA/tests/check_pi05_intent.py --tokenizer "$PI05_TOKENIZER"
    python RIDE_VLA/tests/check_pi05_intent.py --cpu      # wiring only, very slow
"""

from __future__ import annotations

import argparse
import gc

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image


def make_examples(batch_size: int, horizon: int, action_dim: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    examples = []
    for i in range(batch_size):
        images = [
            Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)),
            Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)),
        ]
        examples.append(
            {
                "image": images,
                "lang": f"pick up the black bowl and put it on the plate {i}",
                "action": rng.uniform(-1, 1, size=(horizon, action_dim)).astype(np.float32),
                "state": rng.uniform(-1, 1, size=(1, 8)).astype(np.float32),
            }
        )
    return examples


def check_variant(base_cfg, variant: str, device: torch.device, batch: int) -> list[str]:
    from ride_vla.frameworks import PI05Intent  # noqa: F401  (registers PI05Intent)

    failures: list[str] = []
    cfg = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=True))
    cfg.framework.precision = "float32" if device.type == "cpu" else "bfloat16"
    cfg.framework.train_variant = variant
    # Force a visual-only perturbation so the paired view is deterministic and the
    # distillation signal is actually exercised (no paraphrase bank in this check).
    cfg.framework.perturbation = {
        "seed": 0,
        "category_probs": {"clean": 0.0, "appearance": 1.0, "sensor": 0.0, "language": 0.0, "combined": 0.0},
        "severity_probs": {"mild": 1.0, "moderate": 0.0},
    }
    cfg.framework.paraphrase_bank = None

    model = PI05Intent(cfg).to(device).train()
    horizon = int(cfg.framework.action_horizon)
    # The head is 32-wide (pi0.5 pads LIBERO's 7 actions), but the dataset -- and
    # therefore the ground-truth chunks and the un-normalizer -- speaks the
    # unpadded width. Build examples at the unpadded width so the check also
    # exercises ``_pad_array_2d`` on the way in.
    action_dim = model.output_action_dim() or int(cfg.framework.action_dim)
    examples = make_examples(batch, horizon, action_dim)

    # Flushed progress line: on CPU the build + forward above is 5+ minutes of silence,
    # which a job watchdog reads as a stalled run.
    print(f"[{variant:20s}] forward ...", flush=True)
    out = model(examples)
    loss = out["loss"]
    loss.backward()
    print(
        f"[{variant:20s}] loss={loss.item():.4f} action={float(out['action_loss']):.4f} "
        f"teacher={float(out['action_loss_teacher']):.4f} "
        f"distill={float(out['distill_loss']):.4f} "
        f"ramp={float(out.get('distill_ramp', torch.zeros(()))):.3f}"
        + (
            f" mass_s/t={float(out['visual_mass_student']):.4f}/{float(out['visual_mass_teacher']):.4f}"
            if "visual_mass_student" in out else ""
        )
    )

    if not torch.isfinite(loss):
        failures.append(f"{variant}: non-finite loss")
    if not any(p.grad is not None for p in model.parameters()):
        failures.append(f"{variant}: backward produced no gradients")
    if variant == "ecsd" and float(out["distill_loss"]) <= 0.0:
        failures.append(f"{variant}: evidence distillation is identically zero on a perturbed pair")

    # Perturbation must never move action labels.
    for original, pert in zip(examples, model._perturb_examples(examples)):
        if not np.array_equal(original["action"], pert["action"]):
            failures.append(f"{variant}: perturbation changed action labels")
            break

    # Evidence locus must actually record the configured depth.
    observation, actions = model._prepare_batch(examples)
    _, _, evidence = model._policy_forward(
        model.vlm, model.action_head, observation, actions, None, None, model._record_layers
    )
    if len(evidence) != len(model._record_layers):
        failures.append(f"{variant}: recorded {len(evidence)} evidence layers, expected {len(model._record_layers)}")

    if model.ecsd_teacher is not None:
        teacher = model.ecsd_teacher
        if any(p.requires_grad for p in teacher.parameters()):
            failures.append(f"{variant}: teacher has trainable parameters")
        if teacher.training:
            failures.append(f"{variant}: teacher is not in eval mode")
        # Nudge the student: EMA of identical weights is a fixed point, so an
        # untouched teacher must not be mistaken for a broken update.
        with torch.no_grad():
            model.action_head.action_in_proj.weight.add_(0.5)
        before = teacher["action_head"].action_in_proj.weight.detach().clone()
        model.zero_grad(set_to_none=True)
        model.update_ema()
        after = teacher["action_head"].action_in_proj.weight.detach()
        if torch.equal(before, after):
            failures.append(f"{variant}: update_ema did not move the teacher")
        if int(model.ecsd_ema_step.item()) != 1:
            failures.append(f"{variant}: ema step buffer not incremented")
        if teacher.training:
            failures.append(f"{variant}: update_ema left the teacher in train mode")
    elif variant == "ecsd":
        failures.append(f"{variant}: no teacher was created")

    predicted = model.predict_action(examples)
    actions_out = np.asarray(predicted["normalized_actions"])
    expected = (len(examples), horizon, action_dim)
    if actions_out.shape != expected:
        failures.append(f"{variant}: predict_action shape {actions_out.shape} != {expected}")
    print(f"[{variant:20s}] predict_action -> {actions_out.shape}")
    del model, out, loss, evidence, observation, actions
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/libero_pi05_ecsd.yaml")
    parser.add_argument("--variants", nargs="+", default=["base", "aug_only", "output_consistency", "ecsd"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu", action="store_const", dest="device", const="cpu")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Paligemma sentencepiece model; overrides framework.tokenizer.model_path "
        "(the yaml path is relative to the repo, the trainer passes $PI05_TOKENIZER).",
    )
    args = parser.parse_args()

    base_cfg = OmegaConf.load(args.config)
    if args.tokenizer:
        base_cfg.framework.tokenizer.model_path = args.tokenizer
    device = torch.device(args.device)

    failures: list[str] = []
    for variant in args.variants:
        failures += check_variant(base_cfg, variant, device, args.batch)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    if failures:
        print("\nFAILURES:")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("\nall PI05Intent smoke checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
