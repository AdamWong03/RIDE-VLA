"""Capture check + ``distill_weight`` calibration for ``ecsd.evidence_source: visual_attention``.

Answers, before any training run, the four questions that decide whether the new
evidence target can work at all:

1. **transparency** – replaying the 18-layer stack with recording on must reproduce
   ``PI0.forward_with_action_expert`` exactly; recording must not perturb ``v_t``.
2. **alignment** – per recorded layer, ``sum(parts) == full`` over the token groups
   ``(visual | prompt | action suffix)``, where ``full`` is an independent reduction
   over *all* columns of the same joint softmax.
3. **signal** – per-layer ``1-cos``, ``|E|`` and visual attention ``mass`` for the
   clean vs perturbed branch, next to the hidden-state locus on the same batch. If the
   new target has no more dynamic range than the old one, the change is moot.
4. **scale** – ``|g(L_VE)| / |g(L_FM)|`` on three parameter sets and the resulting
   ``distill_weight = 0.1 * G_FM / G_VE``. Guessing this weight is the single easiest
   way to make the method look like it does nothing.

``--single-model`` builds only the student (``train_variant=base``, ~7 GB bf16) and runs
both branches with the same weights, which is exactly the step-0 ECSD configuration
(``_sync_teacher_from_student`` makes the teacher a copy of the loaded student). Use it
when a second 3.3B model does not fit; it changes nothing about the numbers that matter.

Usage:
    # full, on one GPU, with the real init and real data (what to run on the cluster)
    python RIDE_VLA/tests/check_pi05_visual_evidence.py \
        --single-model --pretrained "$PI05_CKPT" --real-data 4 --batch 4

    # no checkpoint / no dataset: plumbing only
    python RIDE_VLA/tests/check_pi05_visual_evidence.py --single-model --batch 1

    # no free GPU
    python RIDE_VLA/tests/check_pi05_visual_evidence.py --cpu --precision float32 \
        --single-model --tokenizer "$PI05_TOKENIZER"

The last line of the log is one line of JSON after ``PROBE_SUMMARY ``; it holds every
number quoted above, so the shell wrapper can grep it instead of a human re-reading.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

#: Which parameters ``distill_weight`` is calibrated on. ``evidence_o_proj`` is where the
#: distilled tensor is *defined*, ``last2_attention`` is where vision is actually read, and
#: the flow projections are where the action loss lands. They give very different ratios,
#: which is why all three are reported instead of a single number. Resolved through the
#: module tree (not by string name): the action expert's parameters are named
#: ``action_head.gemma_expert.model...``, so name matching silently drops them.
def theta_star_groups(model) -> dict[str, list[tuple[str, torch.Tensor]]]:
    layers = model.action_head.model.layers
    last = sorted(model._record_layers)
    attention = [layers[i].self_attn for i in last]

    def named(module, tag):
        return [(tag, p) for p in module.parameters()]

    groups: dict[str, list[tuple[str, torch.Tensor]]] = {}
    groups["evidence_o_proj"] = [
        (f"layers.{i}.self_attn.o_proj.{n}", p)
        for i, attn in zip(last, attention)
        for n, p in attn.o_proj.named_parameters()
    ]
    groups["last2_attention"] = [
        (f"layers.{i}.self_attn.{tag}", p)
        for i, attn in zip(last, attention)
        for tag, module in (("q_proj", attn.q_proj), ("k_proj", attn.k_proj), ("v_proj", attn.v_proj), ("o_proj", attn.o_proj))
        for p in module.parameters()
    ]
    groups["flow_proj"] = named(model.action_head.action_in_proj, "action_in_proj") + named(
        model.action_head.action_out_proj, "action_out_proj"
    )
    return groups


def make_synthetic_examples(batch_size: int, horizon: int, action_dim: int, seed: int = 0):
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


def make_real_examples(cfg, batch_size: int) -> list[dict]:
    """First ``batch_size`` samples of the training mixture, exactly as the trainer reads them."""
    from starVLA.dataloader.lerobot_datasets import collate_fn, get_vla_dataset  # noqa: F401

    dataset = get_vla_dataset(data_cfg=cfg.datasets.vla_data, mode="val")
    examples = [dataset[i] for i in range(batch_size)]
    print(f"real data: {len(examples)} samples, {len(dataset)} steps in the mixture, "
          f"images={[len(ex['image']) for ex in examples]}")
    return examples


def build_joint_inputs(model, examples):
    """Everything the joint stack needs, built with the model's own helpers."""
    from starVLA.model.framework.VLM4A.PI0 import PI0

    observation, actions = model._prepare_batch(examples)
    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation)
    prefix_embs, prefix_pad_masks, prefix_att_masks = PI0.embed_prefix(
        model, images, img_masks, lang_tokens, lang_masks
    )
    return {
        "observation": observation,
        "actions": actions,
        "lang_tokens": lang_tokens,
        "prefix_embs": prefix_embs,
        "prefix_pad_masks": prefix_pad_masks,
        "prefix_att_masks": prefix_att_masks,
        "state": state,
    }


def suffix_inputs(model, inputs, noise, time):
    from starVLA.model.framework.VLM4A.PI0 import make_joint_mask

    action_head = model.action_head
    x_t, u_t, _noise, _time = action_head.prepare_flow_targets(inputs["actions"], noise=noise, time=time)
    suffix_embs, suffix_pad_masks, suffix_att_masks, cond = action_head.embed_action_suffix(
        inputs["state"].squeeze(1), x_t, _time
    )
    cond = model._align_adarms_cond(action_head, cond)
    prefix_embs = inputs["prefix_embs"]
    if model.vlm.language_model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
        prefix_embs = prefix_embs.to(torch.bfloat16)
        suffix_embs = suffix_embs.to(torch.bfloat16)
    pad_masks = torch.cat([inputs["prefix_pad_masks"], suffix_pad_masks], dim=1)
    att_masks = torch.cat([inputs["prefix_att_masks"], suffix_att_masks], dim=1)
    return {
        "prefix_embs": prefix_embs,
        "suffix_embs": suffix_embs,
        "attention_mask": make_joint_mask(pad_masks, att_masks),
        "position_ids": torch.cumsum(pad_masks, dim=1) - 1,
        "cond": cond,
        "x_t": x_t,
        "u_t": u_t,
        # layout, derived from the tensors (never hard-coded)
        "num_visual": int(prefix_embs.shape[1] - inputs["lang_tokens"].shape[1]),
        "num_lang": int(inputs["lang_tokens"].shape[1]),
        "num_suffix": int(suffix_embs.shape[1]),
        "horizon": min(model.action_horizon, int(suffix_embs.shape[1])),
        "seq_len": int(prefix_embs.shape[1] + suffix_embs.shape[1]),
    }


def replay_joint_stack(model, joint, record_layers=None, record_visual=False, group_bounds=True):
    """Replay the shared layer stack, optionally recording the visual contribution.

    Deliberately an explicit Python loop calling the model's own per-layer function:
    that is what makes the comparison against ``forward_with_action_expert`` an
    independent check of the recording path rather than a self-comparison.
    """
    from starVLA.model.framework.VLM4A.PI0 import PI0, _norm, joint_rope

    models = [model.vlm.language_model, model.action_head.model]
    streams = [joint["prefix_embs"], joint["suffix_embs"]]
    conds = [None, joint["cond"]]
    rope = joint_rope(model.vlm.language_model.rotary_emb, joint["prefix_embs"], joint["position_ids"])
    record_layers = set(record_layers or [])
    visual_cols = joint["num_visual"]
    horizon = joint["horizon"]
    bounds = None
    if group_bounds:
        ends = [
            visual_cols,
            visual_cols + joint["num_lang"],
            visual_cols + joint["num_lang"] + (joint["num_suffix"] - horizon),
            joint["seq_len"],
        ]
        bounds = tuple(b for i, b in enumerate(ends) if b > (ends[i - 1] if i else 0))
    bundles = {}
    for layer_idx in range(int(model.vlm.config.text_config.num_hidden_layers)):
        rec = record_visual and layer_idx in record_layers
        streams, bundle = PI0.forward_shared_gemma_layer(
            model,
            layer_idx,
            models,
            streams,
            conds,
            joint["attention_mask"],
            joint["position_ids"],
            rope=rope,
            visual_rows=horizon if rec else 0,
            visual_tokens=visual_cols,
            group_bounds=bounds if rec else None,
        )
        if rec:
            bundles[layer_idx] = bundle
        elif layer_idx in record_layers:
            bundles[layer_idx] = streams[1]  # hidden-state locus, for comparison
    suffix_out, _ = _norm(models[1].norm, streams[1], conds[1])
    return suffix_out, bundles


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


def group_norm(named_grads: dict[int, torch.Tensor | None], params) -> float:
    total = 0.0
    for param in params:
        grad = named_grads.get(id(param))
        if grad is not None:
            total += float(grad.float().square().sum())
    return math.sqrt(total)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/libero_pi05_ecsd.yaml")
    parser.add_argument("--tokenizer", default=None, help="Paligemma sentencepiece model")
    parser.add_argument("--pretrained", default=None,
                        help="StarVLA-keyed pi0.5 safetensors; default: config trainer.pretrained_checkpoint")
    parser.add_argument("--no-pretrained", action="store_const", dest="pretrained", const="")
    parser.add_argument("--real-data", type=int, default=0,
                        help="take N samples from the training mixture instead of synthetic images")
    parser.add_argument("--data-root", default=None, help="override datasets.vla_data.data_root_dir")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu", action="store_const", dest="device", const="cpu")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--precision", default=None, choices=["bfloat16", "float32"])
    parser.add_argument("--single-model", action="store_true",
                        help="no EMA teacher: run both branches with the student (step-0 equivalent)")
    parser.add_argument("--perturb", default="appearance",
                        choices=["appearance", "sensor", "combined", "mixed"],
                        help="which perturbation family the paired view uses (mixed = the shipped "
                             "training mix; the rest pin one family so the numbers are attributable)")
    parser.add_argument("--severity", default="mild", choices=["mild", "moderate"])
    parser.add_argument("--tolerance", type=float, default=None,
                        help="identity rel-err limit (default: dtype based)")
    parser.add_argument("--skip-hidden-reference", action="store_true",
                        help="skip the hidden-state 1-cos reference (2 extra full forwards)")
    args = parser.parse_args()

    from ride_vla.frameworks import PI05Intent  # noqa: F401  (registers PI05Intent)
    from ride_vla.frameworks.ecsd_core import evidence_distillation_loss
    from starVLA.model.framework.VLM4A.PI0 import PI0  # noqa: F401

    cfg = OmegaConf.load(args.config)
    if args.data_root:
        cfg.datasets.vla_data.data_root_dir = args.data_root
    # Tokenizer first, and before the 3.3B build: the yaml path is repo-relative and only
    # exists on a workstation, so a pod that forgets `--tokenizer` used to die minutes
    # later inside the first `tokenize()` call with a FileNotFoundError.
    tokenizer = args.tokenizer or os.environ.get("PI05_TOKENIZER") or ""
    if tokenizer:
        if not Path(tokenizer).is_file():
            print(f"ERROR: --tokenizer {tokenizer} is not a file", flush=True)
            return 2
        cfg.framework.tokenizer.model_path = tokenizer
    else:
        resolved = Path(str(cfg.framework.tokenizer.model_path))
        if not resolved.is_file():
            print(
                "ERROR: no Paligemma tokenizer: pass --tokenizer /path/tokenizer.model, set "
                f"$PI05_TOKENIZER, or fix framework.tokenizer.model_path (currently {resolved}, "
                "a repo-relative default that only exists on a workstation)",
                flush=True,
            )
            return 2
    print(f"tokenizer: {cfg.framework.tokenizer.model_path}", flush=True)
    precision = args.precision or ("float32" if args.device == "cpu" else "bfloat16")
    cfg.framework.precision = precision
    cfg.framework.train_variant = "base" if args.single_model else "ecsd"
    cfg.framework.ecsd.evidence_source = "visual_attention"
    cfg.framework.paraphrase_bank = None
    if args.perturb == "mixed":
        perturbation = {
            "seed": 0,
            "category_probs": {"clean": 0.15, "appearance": 0.25, "sensor": 0.15, "language": 0.0, "combined": 0.45},
            "severity_probs": {"mild": 0.70, "moderate": 0.30},
        }
    else:
        perturbation = {
            "seed": 0,
            "category_probs": {"clean": 0.0, args.perturb: 1.0,
                               **{k: 0.0 for k in ("appearance", "sensor", "combined") if k != args.perturb}},
            "severity_probs": {"mild": 1.0, "moderate": 0.0} if args.severity == "mild"
            else {"mild": 0.0, "moderate": 1.0},
        }
    cfg.framework.perturbation = perturbation
    tolerance = args.tolerance if args.tolerance is not None else (5e-2 if precision == "bfloat16" else 1e-4)
    device = torch.device(args.device)

    # Progress lines exist for the log, not for the user: a CPU run is silent for minutes
    # between model construction and the first result, which reads as a stalled job.
    print(f"[{args.device}] building PI05Intent ({precision}, single_model={args.single_model}) ...", flush=True)
    model = PI05Intent(cfg).to(device).train()
    pretrained = args.pretrained
    if pretrained is None:
        pretrained = str(cfg.trainer.get("pretrained_checkpoint", "") or "")
    loaded = False
    if pretrained and Path(pretrained).is_file():
        model.load_pretrained_checkpoint(pretrained)
        loaded = True
        print(f"pretrained: {pretrained}")
    else:
        print(f"pretrained: NOT loaded ({pretrained or 'unset'}) -- numbers are plumbing only")

    horizon = int(cfg.framework.action_horizon)
    action_dim = model.output_action_dim() or int(cfg.framework.action_dim)
    if args.real_data:
        try:
            examples = make_real_examples(cfg, args.real_data)
        except Exception as exc:  # pragma: no cover - environment dependent
            print(f"real data unavailable ({type(exc).__name__}: {exc}); falling back to synthetic")
            examples = make_synthetic_examples(args.batch, horizon, action_dim)
    else:
        examples = make_synthetic_examples(args.batch, horizon, action_dim)

    failures: list[str] = []
    summary: dict = {
        "device": str(device),
        "precision": precision,
        "pretrained": loaded,
        "single_model": bool(args.single_model),
        "batch": len(examples),
        "real_data": bool(args.real_data),
    }

    # ---------------------------------------------------------------- layout
    clean = build_joint_inputs(model, examples)
    perturbed_examples = model._perturb_examples(examples)
    for original, pert in zip(examples, perturbed_examples):
        if not np.array_equal(np.asarray(original["action"]), np.asarray(pert["action"])):
            failures.append("perturbation changed action labels")
    pert = build_joint_inputs(model, perturbed_examples)
    noise = model.action_head.sample_action_noise(clean["actions"].shape, clean["actions"].device)
    time = model.action_head.sample_flow_time(clean["actions"].shape[0], clean["actions"].device)
    noise, time = noise.to(torch.float32), time.to(torch.float32)

    joint_clean = suffix_inputs(model, clean, noise, time)
    joint_pert = suffix_inputs(model, pert, noise, time)
    layout = {
        "seq_len": joint_clean["seq_len"],
        "visual": joint_clean["num_visual"],
        "prompt": joint_clean["num_lang"],
        "suffix": joint_clean["num_suffix"],
        "action_rows": joint_clean["horizon"],
        "record_layers": sorted(model._record_layers),
    }
    summary["layout"] = layout
    print(
        f"joint layout: S={layout['seq_len']} visual={layout['visual']} prompt={layout['prompt']} "
        f"suffix={layout['suffix']} action_rows={layout['action_rows']} "
        f"layers={layout['record_layers']}"
    )

    # -------------------------------------------- 1. recording is transparent
    print("[1/5] replaying the stack (transparency + capture) ...", flush=True)
    with torch.no_grad():
        reference = model.forward_with_action_expert(
            prefix_embs=joint_pert["prefix_embs"],
            suffix_embs=joint_pert["suffix_embs"],
            attention_mask=joint_pert["attention_mask"],
            position_ids=joint_pert["position_ids"],
            adarms_cond=joint_pert["cond"],
        )
        plain, _ = replay_joint_stack(model, joint_pert)
        # Teacher branch: detached by construction, so it never needs a graph.
        teacher_out, teacher_bundles = replay_joint_stack(
            model, joint_clean, record_layers=model._record_layers, record_visual=True
        )
        teacher_v = model.action_head.decode_action_velocity(teacher_out).float()
    # Student branch: grad-enabled, reused for the loss/gradient section below.
    recorded, bundles = replay_joint_stack(
        model, joint_pert, record_layers=model._record_layers, record_visual=True
    )
    student_v = model.action_head.decode_action_velocity(recorded).float()
    transparency = {"replayed": rel_err(plain, reference), "recording": rel_err(recorded, reference)}
    summary["transparency_rel_err"] = transparency
    for name, value in transparency.items():
        print(f"[transparency] {name} vs forward_with_action_expert: rel_err={value:.3e}")
        if value > tolerance:
            failures.append(f"{name} differs from forward_with_action_expert (rel_err={value:.3e})")

    # ------------------------------------------------- 2. the slice is aligned
    print("\n[identity] sum(parts) vs full, per recorded layer")
    identity = {}
    for layer_idx, bundle in sorted(bundles.items()):
        err = rel_err(sum(bundle["parts"]), bundle["full"])
        identity[layer_idx] = err
        print(
            f"  layer {layer_idx:2d}: groups={len(bundle['parts'])} identity_rel_err={err:.3e} "
            f"visual_mass={bundle['mass'].mean().item():.4f} shape={tuple(bundle['visual'].shape)}"
        )
        if err > tolerance:
            failures.append(f"layer {layer_idx}: sum(parts) != full (rel_err={err:.3e})")
    summary["identity_rel_err"] = {str(k): v for k, v in identity.items()}

    # --------------------------------------- 3. signal: clean vs perturbed gap
    print("[3/5] clean vs perturbed visual contribution ...", flush=True)
    print("\n[signal] clean (teacher view) vs perturbed (student view) visual contribution")
    print(f"  {'layer':>5} {'1-cos':>10} {'|E| clean':>10} {'|E| pert':>9} {'mass T':>7} {'mass S':>7} {'T/S':>6}")
    cos_terms, cos_per_layer, mass_ratio = [], {}, {}
    for layer_idx in sorted(bundles):
        t = teacher_bundles[layer_idx]["visual"].detach().float()
        s = bundles[layer_idx]["visual"].float()
        cos = 1 - torch.nn.functional.cosine_similarity(s, t, dim=-1)
        cos_terms.append(cos.mean())
        cos_per_layer[layer_idx] = float(cos.mean())
        mass_t = teacher_bundles[layer_idx]["mass"].mean().item()
        mass_s = bundles[layer_idx]["mass"].mean().item()
        mass_ratio[layer_idx] = mass_s / max(mass_t, 1e-9)
        print(
            f"  {layer_idx:5d} {cos.mean().item():10.3e} {t.norm(dim=-1).mean().item():10.3f} "
            f"{s.norm(dim=-1).mean().item():9.3f} {mass_t:7.4f} {mass_s:7.4f} "
            f"{mass_ratio[layer_idx]:6.3f}"
        )
    summary["visual_evidence_1mcos"] = {str(k): v for k, v in cos_per_layer.items()}
    summary["visual_mass_ratio_student_over_teacher"] = {str(k): v for k, v in mass_ratio.items()}
    if min(cos_per_layer.values()) < 1e-9:
        failures.append("visual evidence 1-cos is numerically dead, nothing to distil")

    if not args.skip_hidden_reference:
        print("[3/5] hidden-state locus on the same batch (2 extra forwards) ...", flush=True)
        with torch.no_grad():
            _, hidden_clean = replay_joint_stack(model, joint_clean, record_layers=model._record_layers)
            _, hidden_pert = replay_joint_stack(model, joint_pert, record_layers=model._record_layers)
        hidden_cos = [
            1 - torch.nn.functional.cosine_similarity(hidden_pert[i].float(), hidden_clean[i].float(), dim=-1)
            for i in sorted(hidden_clean)
        ]
        summary["hidden_state_1mcos"] = {str(i): float(c.mean()) for i, c in zip(sorted(hidden_clean), hidden_cos)}
        print("  reference: hidden-state 1-cos on the same batch = "
              + " ".join(f"{float(c.mean()):.2e}" for c in hidden_cos))

    # ----------------------------------------- 4. loss scale and gradient ratio
    print("[4/5] loss magnitudes + gradient norms ...", flush=True)
    loss_fm = torch.nn.functional.mse_loss(joint_pert["u_t"], student_v, reduction="none").mean()
    loss_ve = evidence_distillation_loss(
        tuple(bundles[i]["visual"] for i in sorted(bundles)),
        tuple(teacher_bundles[i]["visual"] for i in sorted(bundles)),
    )
    summary["loss"] = {"fm": float(loss_fm), "ve": float(loss_ve),
                       "ve_over_fm": float(loss_ve) / max(float(loss_fm), 1e-12)}
    print(f"\n[scale] L_FM={float(loss_fm):.6f}  L_VE(1-cos)={float(loss_ve):.3e}  "
          f"ratio={summary['loss']['ve_over_fm']:.3e}")

    stars = theta_star_groups(model)
    union: list[torch.Tensor] = []
    seen: set[int] = set()
    for entries in stars.values():
        for _label, param in entries:
            if id(param) not in seen:
                seen.add(id(param))
                union.append(param)
    if not union:
        failures.append("could not resolve any calibration parameters")
        grads_fm, grads_ve = {}, {}
    else:
        grads_fm = {
            id(p): g
            for p, g in zip(union, torch.autograd.grad(loss_fm, union, retain_graph=True, allow_unused=True))
        }
        grads_ve = {
            id(p): g
            for p, g in zip(union, torch.autograd.grad(loss_ve, union, allow_unused=True))
        }

    calibration = {}
    print(f"  {'theta*':22s} {'#params':>8} {'|g_FM|':>10} {'|g_VE|':>10} {'g_VE/g_FM':>10} {'lambda@10%':>11}")
    for tag, entries in stars.items():
        params_only = [p for _label, p in entries]
        g_fm = group_norm(grads_fm, params_only)
        g_ve = group_norm(grads_ve, params_only)
        lam = 0.1 * g_fm / g_ve if g_ve > 0 else float("nan")
        calibration[tag] = {
            "param_tensors": len(params_only),
            "param_count": int(sum(p.numel() for p in params_only)),
            "grad_fm": g_fm,
            "grad_ve": g_ve,
            "grad_ratio_ve_over_fm": (g_ve / g_fm) if g_fm > 0 else float("nan"),
            "lambda_10pct": lam,
        }
        print(
            f"  {tag:22s} {calibration[tag]['param_count']:8d} {g_fm:10.3e} {g_ve:10.3e} "
            f"{calibration[tag]['grad_ratio_ve_over_fm']:10.3e} {lam:11.4g}"
        )
    summary["calibration"] = calibration
    finite = [v["lambda_10pct"] for v in calibration.values() if np.isfinite(v["lambda_10pct"]) and v["lambda_10pct"] > 0]
    if finite:
        # Conservative: never let the distillation term exceed 10% of the action term on
        # any of the three parameter sets, then report the spread so the choice is visible.
        summary["distill_weight_recommended"] = {"conservative": min(finite),
                                                 "median": float(np.median(finite)),
                                                 "aggressive": max(finite)}
        print(f"\n[lambda] distill_weight @10% gradient ratio: conservative={min(finite):.4g} "
              f"median={float(np.median(finite)):.4g} aggressive={max(finite):.4g}")
    else:
        failures.append("visual evidence loss produced no gradient on any probed tensor")

    # -------------------------------------------------- 5. training path works
    print("[5/5] training forward/backward ...", flush=True)
    out = model(examples)
    print(
        f"\n[training path] variant={model.train_variant} loss={float(out['loss']):.6f} "
        f"action={float(out['action_loss']):.6f} teacher={float(out['action_loss_teacher']):.6f} "
        f"evidence={float(out['distill_loss']):.3e}"
    )
    summary["training_path"] = {"loss": float(out["loss"]), "action_loss": float(out["action_loss"]),
                                "evidence_loss": float(out["distill_loss"])}
    if not torch.isfinite(out["loss"]):
        failures.append("training forward produced a non-finite loss")
    if model.train_variant == "ecsd" and float(out["distill_loss"]) <= 0.0:
        failures.append("training forward produced zero visual evidence loss on a perturbed pair")
    out["loss"].backward()
    if not any(p.grad is not None for p in model.parameters()):
        failures.append("training backward produced no gradients")

    del model, clean, pert, joint_clean, joint_pert, bundles, teacher_bundles
    gc.collect()
    if device.type == "cuda":
        print(f"[memory] cuda peak = {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        summary["cuda_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        torch.cuda.empty_cache()

    summary["failures"] = failures
    print("\nPROBE_SUMMARY " + json.dumps(summary, sort_keys=True))
    if failures:
        print("\nFAILURES:")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("\nvisual-evidence capture check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
