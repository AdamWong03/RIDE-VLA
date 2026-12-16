# AEFD Final: Reusing Manipulation Knowledge

**Status:** finalized implementation & experiment specification, validated by a 150-step held-out 2×4 dynamics probe on 8×A100; full 10k-step training and closed-loop LIBERO / LIBERO-Plus evaluation pending.

**Proposed paper title:** Reusing Manipulation Knowledge: Action-Expert Functional Distillation for Robust Vision-Language-Action Models

## 1. Research motivation

For a mature VLA, observation shifts do not necessarily change the physical manipulation problem. Robust perception should enable the reuse of existing manipulation capabilities under observation shifts, rather than require the policy to relearn manipulation.

Four measurements on completed 8×A100 runs fix the design:

- Paired FM raises LIBERO-Plus from 84.1% (released pi0.5 LIBERO) to 87.9%; the two-expert AEFD arm reaches 87.3% (−0.61 pp [−1.31, +0.09] against FM).
- The two-expert arm reduces 10-step sampled-action invariance MSE by approximately 21x, and still does not improve closed-loop success over FM.
- In that arm, discrepancy on identical clean inputs is 10.4x the pure observation-perturbation discrepancy and accounts for 96.4% of the AEFD loss at step 30k: the term was measuring the evaluator's own drift, not the shift the policy must absorb.
- Decoding through a separately trained expert is 34.5% further from the frozen expert's decode than FM's decoding is.

Invariance supervision is not what fails; what the evaluator is, and whether it is the expert that will be deployed, decides what the term measures. The final method fixes one converged expert as both functional evaluator and action generator, and distils the observation encoder into it. These measurements motivate the design but do not establish the cause of all performance regressions.

## 2. Final method

Initialize from the released, LIBERO-finetuned pi0.5 checkpoint. Write the mature policy as

$$\pi_0 = D_0 \circ E_0.$$

Freeze the mature action expert $D_0$ and the reference observation encoder $E_0$. Train the student encoder $E_\theta$:

$$\pi_\theta = D_0 \circ E_\theta.$$

The shared expert is both the functional evaluator during training and the action generator at deployment. It includes the action expert transformer (`gemma_expert`), action input/output projections (`action_in_proj`, `action_out_proj`), and time-conditioning modules (`time_mlp_in`, `time_mlp_out`, plus `state_proj` if present). The student VLM (`vision_tower`, `multi_modal_projector`, and `language_model`, including native prefix K/V projections across all 18 layers) remains trainable.

### 2.1 Action-equivalent observation pairing

For a recorded physical state, pair its clean observation and canonical instruction $(o_c, l_c)$ with a perturbed observation and semantically equivalent instruction $(o_p, l_p)$. Both have the same physical state and expert action chunk $A$.

Use the existing six-category offline cache (`camera`, `lighting`, `background`, `sensor`, `appearance`, `combined`), supplemented with GPU online photometric/sensor augmentation and verified semantic paraphrases. Preserve task-relevant information (including color-grounding protection). No new physical-state trajectories.

### 2.2 Shared action-expert functional distillation

Both decodes are one joint pass: the frozen expert reads a VLM prefix and returns the velocity at one flow state. The two prefixes are

$$C_T = E_0(o_c, l_c),\qquad C_S = E_\theta(o_p, l_p).$$

For expert action chunk $A$ and a shared draw of noise $\epsilon$ and flow time $t$,

$$x_t = (1-t)A + t\epsilon,\qquad u_t = \epsilon - A.$$

The same frozen action-generation mechanism decodes both conditions:

$$v_T = D_0(C_T, x_t, t),\qquad v_S = D_0(C_S, x_t, t).$$

The functional distillation objective (seven real robot control channels, full horizon $H$) is

$$\mathcal L_{\mathrm{AEFD}} = \mathbb E_{\mathrm{pert}}\left[\frac{1}{7H}\|P_7(v_S) - \operatorname{sg}(P_7(v_T))\|_F^2\right].$$

Both velocities come out of `flow_pass`, openpi's joint forward pass: the student's native K/V projections at every layer are what the expert attends to, nothing is reprojected, and the term compares only the two decoded velocities. No hidden-state or K/V matching loss, and no second decode path.

### 2.3 Joint correctness and functional supervision

Keep native 32-channel flow matching on every student sample, including clean and perturbed observations:

$$\mathcal L_{\mathrm{FM}} = \mathbb E\left[\frac{1}{32H}\|v_S - u_t\|_F^2\right].$$

The final objective has exactly two terms:

$$\boxed{\mathcal L = \mathcal L_{\mathrm{FM}} + \lambda \mathcal L_{\mathrm{AEFD}}.}$$

FM preserves action correctness; functional distillation teaches the student to use the mature action generator under altered observation conditions. Both losses optimize the same deployed student VLM through the same action-generation path. The expert is frozen, but gradients pass through it to all 18 layers of the student VLM and its vision encoder.

This is inspired by PhysWord's joint supervision of shared attributes and concrete physical behavior, not its word tokens or architecture.

### 2.4 Inference

Deploy the student VLM and the same frozen expert. Standard pi0.5 architecture, no additional parameters, sensors, or inference steps. The reference VLM runs in training only. Evaluation scores the evaluation-EMA checkpoint (`final_ema`) under the `ecsd/eval/` protocol and the `aefd.json` `input_contract`.

## 3. Design summary

| Property | Final design |
|---|---|
| Goal | Reuse manipulation knowledge under observation shifts |
| Initialization | Released `pi05_libero_jax2pt` |
| Reference | The checkpoint itself, frozen (`requires_grad_(False)`, `eval()`), built only when the AEFD weight is positive |
| Student interface | The student VLM prefix through the joint pass, its own K/V at all 18 language layers |
| Projection | Student-native; nothing is reprojected through the reference's |
| Evaluator | The shared expert (`gemma_expert`, `action_in_proj`, `action_out_proj`, `time_mlp_in`, `time_mlp_out`, `state_proj`) in its frozen state |
| Deployment | The same shared expert, at the same weights it is evaluated at |
| Student expert | Frozen: the deployed expert is the evaluator, not a separately trained copy |
| FM and distillation paths | One `flow_pass` per decode from one `(x_t, t)`: FM on 32 channels, AEFD on 7 |
| Inference overhead | None: no extra parameters, sensors, or sampling steps |

## 4. Fixed training recipe

| Setting | Value |
|---|---|
| Initialization | Released `pi05_libero_jax2pt` |
| Reference VLM & Expert | Fully frozen (`requires_grad=False`, `eval()`, `torch.inference_mode()`) |
| Student VLM | Full training (`vision_tower`, `multi_modal_projector`, `language_model` + native K/V) |
| Student Action Expert | Fully frozen (`gemma_expert`, `action_in_proj`, `action_out_proj`, `time_mlp_in`, `time_mlp_out`, `state_proj` if present) |
| Training steps | 10,000 |
| Global batch | 64 (8 rows/rank on 8×A100, `--accum 1`) |
| Peak LR | 1e-5 |
| Minimum LR | 1e-6 |
| Warmup | 500 steps |
| Schedule | Cosine decay (`1e-5 → 1e-6`) |
| Optimizer | FP32 master AdamW (ZeRO-1 sharded across ranks, trainable params only), β(0.9, 0.95), wd 1e-10, clip 1.0 |
| Clean samples | 30% (stratified per microbatch: clean images + canonical prompt; no online aug, no paraphrase) |
| Perturbed samples | 70% (offline perturbed images + GPU online aug + optional verified paraphrase) |
| FM | All samples, 32 channels |
| AEFD | Perturbed samples only, 7 physical channels, unbiased scaling `keep / (1.0 - clean_fm_prob)` |
| Initial AEFD gradient share | **50%** of the summed VLM gradient norm (`λ ≈ 0.35`, §4.1 and §6.1) |
| Lambda | Calibrate once on trainable VLM parameters over global batch (`λ = 1 / r`), then fix; `--aefd-warmup 0` (LR already warms up over 500 steps and step-0 `cos(g_FM, g_AEFD) = +0.53`) |
| Evaluation EMA | 0.999 over the trainable tensors (`final_ema`); never the distillation reference |
| Action horizon | 10 |
| Flow steps | 10 |
| Replan interval | 5 |
| State prompt | Off (`discrete_state=False`, consistent with `pi05_libero`) |

### 4.1 Calibration rule

Let $r = \|\nabla_{\theta_{\mathrm{VLM}}} \mathcal L_{\mathrm{AEFD}}\| / \|\nabla_{\theta_{\mathrm{VLM}}} \mathcal L_{\mathrm{FM}}\|$ measured over global-batch averaged gradients on trainable VLM parameters at the run's initial weights (`--calibrate-grad-share 50 --calibrate-target 0.50`). For target share $s = 0.50$:

$$\lambda = \frac{s}{r(1-s)} = \frac{1}{r}.$$

The share is defined relative to the sum of gradient norms, not the norm of their vector sum. On the 64-sample probe of §6.1 at `clean_fm_prob=0.30`, $r_0 = 2.874$, giving $\lambda_{50\%} \approx 0.35$. No dynamic gradient balancing, timestep weights, channel weights, or extra auxiliary losses.

### 4.2 Data, online augmentation, and language paraphrases

- **Offline cache**: `pairs_v1`, all six categories: `camera`, `lighting`, `background`, `sensor`, `appearance`, `combined`.
- **GPU online photometric & sensor augmentation (`--online-aug-prob 0.6`)**:
  - Applied **on GPU** as fixed-shape, branchless vectorized PyTorch ops on normalized `[-1, 1]` tensors **strictly to perturbed rows** (never to `images_clean` or the 30% clean-FM anchor rows), avoiding any `torch.compile` graph breaks or `.item()` syncs (`< 0.3 ms/step` vs. `~1.15 s/step` = `< 0.03%` overhead).
  - Transforms per augmented perturbed row (matching OpenPI's photometric ranges while respecting color grounding):
    - Brightness multiplier $\sim U[0.7, 1.3]$ (both cameras)
    - Contrast multiplier $\sim U[0.6, 1.4]$ (both cameras)
    - Gamma exponent $\sim U[0.8, 1.25]$ (both cameras)
    - Saturation multiplier $\sim U[0.5, 1.5]$ (both cameras, **masked off** per row when the canonical prompt contains any color keyword in `ecsd.data.pairs.COLOR_TERMS`)
    - Mild additive Gaussian noise $\sigma \sim U[0.0, 0.02]$ on `agentview` (`base_0_rgb`) only, applied with probability `0.3` within augmented rows
    - Clamp back to `[-1, 1]`.
  - `train=False` in OpenPI's `preprocess_observation_pytorch`: its random crop/rotation branch uses a Python `if torch.abs(angle) > 0.1:` and would put a third difference inside the pair if applied inconsistently.
- **Verified instruction paraphrases (`--paraphrase-prob 0.5`, optional bank)**:
  - Applied **only on perturbed rows** (`prompt_perturbed`); the frozen reference and the 30% clean-FM anchor rows always use the canonical task instruction (`prompt`).
  - Paraphrases must preserve objects, colors, spatial relations, direction, and action order, and must be **strictly disjoint from LIBERO-Plus test instructions and instances**.
- **Scope note**: `Robot Initial States` and `Objects Layout` remain in the full evaluation but are not claimed to be explicitly solved by this same-state method.

## 5. Implementation specification

This section is the contract the code implements: `aefd.json` carries the run's `input_contract`, which `ecsd/eval/` reads back unchanged, beside the objective metadata that says how the checkpoint was trained.

### 5.1 File-by-file contract

1. **`ecsd/train.py`**
   - `is_expert_param(name: str) -> bool` matches `gemma_expert`, `action_in_proj`, `action_out_proj`, `time_mlp_in`, `time_mlp_out`, `state_proj`.
   - With `--freeze-expert` (default on) every expert parameter gets `requires_grad_(False)` after the student is built, before the DDP wrapper and before `MasterWeightAdamW`, so neither the reducer nor the optimizer ever sees it.
   - `EmaTeacher(model, only=...)` is the evaluation EMA (`--ema 0.999`), updated once per optimizer step from the student. With the expert frozen, `only` selects every non-expert parameter, so the average covers the trainable VLM tensors; a frozen expert is bit-identical in the student and in the copy.
   - The frozen reference is a separate `VelocityNet` built from `--init`, `requires_grad_(False)`, `eval()`, and exists only when the AEFD weight is positive: an FM-only arm never builds it. Its forward runs under `torch.inference_mode()`, so the target carries no graph.
   - `step_terms(net, reference_net, model, inputs, batch, device, *, compute_aefd, clean_fm_prob, online_aug_prob)`: one `(epsilon, t)` draw per row, one flow state `x_t` and target `u_t`, the student decode, and — when `compute_aefd` — the reference decode of the clean view at the same `x_t, t`.
   - `student_view(batch, clean)` substitutes `images_clean` and the canonical `prompt` on clean rows, `images_perturbed` plus `prompt_perturbed` on the rest, so the clean-FM anchor carries neither an online augmentation nor a paraphrase the reference does not see.
   - The AEFD row term is multiplied by `keep / (1 - clean_fm_prob)` with `keep = ~clean`, so the batch mean stays the perturbed-row mean and the term stays additive across ranks.
   - Row losses: `demo_row_loss` over the model's 32 channels on every row, `aefd_row_loss` over the first 7 channels against a detached reference.
   - `calibrate(..., parameters=..., steps, target, clean_fm_prob, online_aug_prob)` measures `‖∇L_FM‖` and `‖∇L_AEFD‖` in two backwards out of one graph, over the trainable VLM parameters only and all-reduced across ranks, and writes `demo_grad_norm_mean`, `aefd_grad_norm_mean`, `aefd_per_demo`, `target_share`, `weight`, `weighted_grad_share`, `gradient_scope: "vlm_trainable_parameters_global_batch"`, `clean_fm_prob`, `aefd_channels: 7`, `loss: "fm_plus_weight_aefd"`. The saved `grad_share.json` adds `init`, `norm_stats`, `teacher_mode: "frozen"`, `distill_mode: "shared_output"` and `freeze_expert`.
   - `calibrated_weight` refuses a report whose `aefd_channels`, `loss`, `freeze_expert` or `clean_fm_prob` disagree with the run, and one whose `weight` disagrees with its own ratio and target.
   - `aefd.json` records `teacher_mode: "frozen"`, `distill_mode: "shared_output"`, `freeze_expert`, `online_aug_prob`, `paraphrase_prob`, `clean_fm_prob` next to the unchanged `input_contract` (`discrete_state`, `state`, `state_normalization`, `action_horizon`, `action_dim`, `max_token_len`).
   - CLI (exact): `--aefd-weight` XOR `--aefd-calibration` (one is required for a training run; a `--calibrate-grad-share` run states neither), `--aefd-warmup` (default 0), `--clean-fm-prob` 0.3, `--freeze-expert/--no-freeze-expert` (default on), `--online-aug-prob` 0.6, `--paraphrase-file`, `--paraphrase-prob` (0.0 without a bank, 0.5 with one), `--ema` 0.999, `--steps` 10000, `--batch` 64, `--accum` 1, `--lr` 1e-5, `--min-lr` 1e-6, `--warmup` 500, `--clip` 1.0, `--action-horizon` 10, `--calibrate-grad-share` 0, `--calibrate-target` 0.5. The reference mode and the decode mode are not switches: `teacher_mode: "frozen"` and `distill_mode: "shared_output"` are recorded constants.

2. **`ecsd/flow.py`**
   - `flow_pass(model, observation, x_t, time) -> (B, H, A)` float32 is openpi's `PI0Pytorch.forward` with the loss removed: same embeddings, same 4D attention masks, same position ids, same checkpointed joint pass, same head.
   - `VelocityNet` wraps it and is the class of both the student and the frozen reference: both velocities are one call to the same function, so the two decodes cannot drift apart numerically.
   - `denoise_step` and `sample_with_path` are the sampling path — openpi's Euler integration, 10 steps, also returning the visited flow states. Nothing on the training path samples actions.

3. **`ecsd/model.py`**
   - `augment_perturbed_images(pixels, *, apply_mask, color_protected, generator=None)` on `(B, 2, 3, H, W)` float32 in `[-1, 1]`. Vectorized `torch.where` throughout, no `.item()`, no branch on a tensor value, and `apply_mask=False` rows are returned bit-for-bit.
   - `Augmentation(rows, color_protected)` is one batch's draw; `online_augmentation(clean, prompts, prob, device)` builds it with `rows = ~clean & (rand < prob)`, or returns `None` when `prob <= 0`.
   - `color_protected(prompts, device)` is True for rows whose canonical prompt contains a term in `ecsd.data.pairs.COLOR_TERMS`.
   - `Inputs.observation(..., augment=None)` applies the augmentation after normalization and before the vision tower; `augment=None` leaves evaluation and clean-reference inputs untouched.

4. **`ecsd/data/pairset.py`**
   - `paraphrases` (a `{canonical: [paraphrase, ...]}` bank) and `paraphrase_prob`; a task the bank does not cover keeps its canonical instruction.
   - Every sample carries `prompt` (canonical, never rewritten) and `prompt_perturbed` (a bank entry drawn with probability `paraphrase_prob`, else canonical); `collate` carries `prompt_perturbed` beside `prompt`, so the trainer decides which rows read which key.

5. **`scripts/train.sh`**
   - `calibrate aefd`, `calibrate direct_vel`, then the four training arms: `aefd`, `frozen_fm`, `direct_vel`, `full_fm`.
   - Each distilling arm reads `runs/calib_<arm>/grad_share.json` and fails if it is missing, so `aefd` and `direct_vel` each calibrate under their own expert freeze and clean-row mix; the FM arms pass `--aefd-weight 0`.
   - `aefd` and `frozen_fm` pass `--freeze-expert`; `direct_vel` and `full_fm` pass `--no-freeze-expert`.

### 5.2 Required checks

1. **`tests/test_flow.py` — the joint pass and the frozen expert.** The AEFD step's velocity pass equals openpi's training forward minus the loss, bit for bit (`torch.equal`, `atol=0`); freezing the expert leaves the expert no gradient slot at all and still delivers a gradient to VLM layer 17's `k_proj` and `v_proj` and to the vision tower under `gradient_checkpointing_enable()`; the reference pass under `torch.inference_mode()` builds no graph.
2. **`tests/test_ema.py` — the average and the reference are two different objects.** `theta_ema <- decay*theta_ema + (1-decay)*theta_student` in float32, once per optimizer step; only the selected tensors are averaged; a frozen reference is bit-for-bit unchanged across an optimizer step while the EMA moves.
3. **`tests/test_loss.py` — the objective.** Clean rows read `images_clean` and the canonical prompt and carry zero AEFD; `keep / (1 - clean_fm_prob)` keeps the expected batch mean equal to the perturbed-row mean; the AEFD term is the 7-channel MSE with a detached target, so no gradient reaches the last 25 channels through it; FM keeps all 32 channels and the total is `FM + weight * AEFD`, not a mixture; the clean mask is stratified per microbatch; and `is_expert_param` catches the action expert and no VLM tensor on real checkpoint names.
4. **`tests/test_augment.py` — the augmentation.** Masked-off rows come back bit-identical, one row's draw does not move another's, colour-protected rows get saturation exactly 1, and the additive noise reaches `agentview` (`base_0_rgb`) only.
5. **`tests/test_calibration.py` — the weight and its provenance.** The calibrated weight reaches the CLI from `grad_share.json`; a report measured under another `freeze_expert`, `clean_fm_prob`, channel count or loss name, or whose `weight` disagrees with its own ratio, is refused; `--aefd-weight` and `--aefd-calibration` are mutually exclusive, a training run must state one, and a calibration run states neither.

Plus `python -m pytest tests -q` and `ruff check ecsd tests tools`.

## 6. Final experiments

### 6.1 Pre-run empirical validation (150-step held-out 2×4 probe, 2026-12-02)

All 2×4 combinations (`{Freeze Expert, Train Expert} × {FM, 20%, 50%, λ=1.0}`) were measured on 8×A100 for 150 steps (`batch=8`, 64 train episodes, **16 disjoint held-out validation episodes**, `pi05_libero_jax2pt` init, `lr: 1e-5 → 1e-6`, `30% clean / 70% pert`, identical batches/noise/time). Early-dynamics measurements (1,200 samples; not a closed-loop claim):

| Arm | Expert | `λ` | Val `fm_c7` ↓ | Val `fm_p7` ↓ | `vel_inv` ↓ | `cam_inv` ↓ | Held-out Action L1 (clean) ↓ | Held-out Action L1 (pert) ↓ | VLM Grad Share `s0 → s50 → s150` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Init (`pi05_libero`) | — | — | 0.05832 | 0.07815 | 0.01992 | 0.03260 | **0.0790** | **0.1041** | — |
| `Frozen-Expert FM` | Freeze | `0` | 0.05809 | 0.07437 | 0.01419 | 0.02278 | 0.0815 *(+3.2%)* | 0.1051 | FM-only |
| `AEFD Final (20%)` | Freeze | `0.0870` | 0.05808 | 0.07399 | 0.01433 | 0.02314 | 0.0812 *(+2.8%)* | 0.1047 | `22.6% → 23.7% → 26.1%` |
| **`AEFD Final (50%)`** | **Freeze** | **`0.3479`** | **0.05807** | **0.07353** | 0.01474 | 0.02404 | **0.0792** *(+0.25%)* | **0.1043** | `53.9% → 54.1% → 51.4%` |
| `AEFD Final (λ=1.0)` | Freeze | `1.0000` | 0.05876 | 0.07376 | 0.01473 | 0.02387 | **0.0791** *(+0.13%)* | **0.1043** | `77.0% → 77.3% → 68.7%` |
| `Full-Param FM` | Train | `0` | 0.05674 | 0.07139 | **0.01169** | **0.01901** | 0.0852 *(+7.8%)* | 0.1086 *(+4.3%)* | FM-only |
| `DirectVel (20%)` | Train | `0.0870` | 0.05644 | 0.07071 | 0.01188 | 0.01941 | 0.0851 *(+7.7%)* | 0.1080 *(+3.7%)* | `22.6% → 22.7% → 27.5%` |
| `DirectVel (50%)` | Train | `0.3479` | **0.05620** | **0.07041** | 0.01263 | 0.02083 | 0.0822 *(+4.1%)* | 0.1074 *(+3.2%)* | `53.9% → 52.0% → 50.6%` |
| `DirectVel (λ=1.0)` | Train | `1.0000` | 0.05701 | 0.07082 | 0.01280 | 0.02097 | 0.0815 *(+3.2%)* | 0.1057 *(+1.5%)* | `77.0% → 76.2% → 67.7%` |

The table is the evidence for three of §4's fixed choices:

1. **Freezing the action expert preserves 10-step Euler ODE integration**: training the expert lowers one-step `fm_p7` (`0.0714` vs. `0.0744`) but degrades integrated 10-step sampled actions on held-out episodes (`act_c: 0.0790 → 0.0852`, `act_p: 0.1041 → 0.1086`), whereas freezing the expert + 50% distillation retains clean actions to within `+0.25%` (`0.0792`) and achieves the best perturbed action accuracy (`0.1043`).
2. **50% initial VLM gradient share (`λ ≈ 0.35`) is the operating point**: gradient share stayed stable (`53.9% → 51.4%`), whereas 20% (`λ ≈ 0.087`) barely separated from `Frozen-Expert FM` (`0.0812` vs. `0.0815`), and `λ = 1.0` began raising `fm_c7`.
3. **Gradient flow verified**: with `gemma_expert` + projections + time MLP frozen under `gradient_checkpointing_enable()`, `expert_grads == 0`, while VLM Layer 17, `k_proj`, and `vision_tower` all receive gradients cleanly (`r0 = 2.874`, `cos(g_FM, g_AEFD) = +0.5304`).

### 6.2 Full 2×2 experiment matrix

Run the complete **2×2 factorial (4 arms)** with identical mature initialization (`pi05_libero_jax2pt`), training data, online augmentations, verified paraphrases, and 10k-step budget.

Measured on this matrix so far (2026-12-03): `AEFD` 88.1% / 97.1% (LIBERO-Plus / plain LIBERO)
against `Frozen-Expert FM` 87.0% / 95.3%, i.e. +1.07 pp [+0.36, +1.76] and +1.75 pp
[+0.65, +2.80], with the initialisation at 84.1% / 97.0%. Protocol, per-track breakdown and the
limitations (single seed, no paraphrase bank) are in
[2026-12-03-aefd-10k-closed-loop.md](2026-12-03-aefd-10k-closed-loop.md); the `DirectVel` /
`Full-Param FM` sweeps that decide the freeze × distillation interaction were still queued there.

| Arm | VLM | Action expert | Objective | Role in 2×2 |
|---|---|---|---|---|
| `Full-Param FM` | Train | Train | FM | Baseline adaptation; isolates expert freezing against full-parameter FM |
| `Frozen-Expert FM` | Train | Freeze | FM | Isolates incremental value of functional distillation under frozen expert |
| `DirectVel` | Train | Train | FM + frozen-ref output distillation (50% VLM share) | End-to-end distillation comparator |
| `AEFD (ours)` | Train | Freeze | FM + shared-expert functional distillation (50% VLM share) | Proposed method (tests freezing × distillation synergy) |

External baselines: released pi0.5 LIBERO, OpenVLA-OFT, Cross-View Action Consistency; disclose protocol and input differences rather than claim a direct ranking where settings differ.

Evaluate full LIBERO (2,000 episodes) and LIBERO-Plus (10,030 instances) under the corrected protocol (`ecsd/eval/cluster.py --bench both`, `final_ema`). Report all perturbation tracks and base-task retention. Closed-loop success is the primary outcome; functional invariance is a diagnostic, not a replacement for task performance.

## 7. Research claim and limitations

The central hypothesis is that fixing mature manipulation computation as the shared functional reference allows targeted distillation to learn robust perception more effectively than end-to-end adaptation, preserving multi-step ODE action generation while adapting the VLM prefix to observation shifts.

The loss is mathematically equivalent to output distillation with a shared frozen action expert; do not claim that the MSE itself or the shared evaluator is novel. Freezing the expert may limit adaptation under severe out-of-distribution shifts, and the method's closed-loop advantage over `DirectVel` and `Frozen-Expert FM` is not yet established by full sweeps. The 10k-step budget and learning rate are fixed research choices; the 50% gradient share is motivated by the 150-step held-out probe, not an exhaustive full-sweep search. No new full closed-loop result is claimed yet.

## References within this repository

- [2026-12-02 full experiment](2026-12-02-aefd-vs-paired-fm-8xa100.md)
- [2026-12-02 diagnosis](2026-12-02-aefd-diagnosis-and-improvement-plan.md)
- [Trainer](https://github.com/AdamWong03/RIDE-VLA/blob/efcc100a0f81ceddbeceaa40cb93850ea4348af3/ecsd/train.py)
- [Joint pass](https://github.com/AdamWong03/RIDE-VLA/blob/efcc100a0f81ceddbeceaa40cb93850ea4348af3/ecsd/flow.py)
- [Launch script](https://github.com/AdamWong03/RIDE-VLA/blob/efcc100a0f81ceddbeceaa40cb93850ea4348af3/scripts/train.sh)
- [Checks](../../tests/)
