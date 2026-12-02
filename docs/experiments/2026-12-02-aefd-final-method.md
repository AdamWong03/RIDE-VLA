# AEFD Final: Reusing Manipulation Knowledge

**Status:** finalized implementation & experiment specification, validated by a 150-step held-out 2×4 dynamics probe on 8×A100; full 10k-step training and closed-loop LIBERO / LIBERO-Plus evaluation pending.

**Proposed paper title:** Reusing Manipulation Knowledge: Action-Expert Functional Distillation for Robust Vision-Language-Action Models

## 1. Research motivation

For a mature VLA, observation shifts do not necessarily change the physical manipulation problem. Robust perception should enable the reuse of existing manipulation capabilities under observation shifts, rather than require the policy to relearn manipulation.

The original AEFD uses a teacher action expert to evaluate functional equivalence, but deploys a separately trained student expert. Functional equivalence under one expert does not necessarily transfer to the other. The latest completed experiment and diagnosis (2026-12-02) motivate removing this separation:

- Paired FM raises LIBERO-Plus from 84.1% (released pi0.5 LIBERO) to 87.9%; original AEFD obtains 87.3%.
- Original AEFD reduces sampled-action invariance MSE by approximately 21x, but does not improve closed-loop success over FM.
- The same-clean-input model discrepancy MSE (`delta_lag`) is 10.4x the pure observation-perturbation discrepancy MSE (`delta_inv`), accounting for 96.4% of the AEFD loss at step 30k.
- Cross-expert discrepancy is 34.5% larger in AEFD than in FM.

These measurements motivate the design but do not establish the cause of all performance regressions.

## 2. Final method

Initialize from the released, LIBERO-finetuned pi0.5 checkpoint. Write the mature policy as

$$\pi_0 = D_0 \circ E_0.$$

Freeze the mature action expert $D_0$ and the reference observation encoder $E_0$. Train the student encoder $E_\theta$:

$$\pi_\theta = D_0 \circ E_\theta.$$

The shared expert is both the functional evaluator during training and the action generator at deployment. It includes the action expert transformer (`gemma_expert`), action input/output projections (`action_in_proj`, `action_out_proj`), and time-conditioning modules (`time_mlp_in`, `time_mlp_out`, plus `state_proj` if present). The student VLM (`vision_tower`, `multi_modal_projector`, and `language_model`, including native prefix K/V projections across all 18 layers) remains trainable.

### 2.1 Action-equivalent observation pairing

For a recorded physical state, pair its clean observation and canonical instruction $(o_c, l_c)$ with a perturbed observation and semantically equivalent instruction $(o_p, l_p)$. Both have the same physical state and expert action chunk $A$.

Use the existing six-category offline cache (`camera`, `lighting`, `background`, `sensor`, `appearance`, `combined`), supplemented with zero-overhead GPU online photometric/sensor augmentation and verified semantic paraphrases. Preserve task-relevant information (including color-grounding protection). No new physical-state trajectories or PE-SD transport.

### 2.2 Shared action-expert functional distillation

Use the native per-layer prefix K/V caches that the action expert actually consumes:

$$C_T = E_0(o_c, l_c),\qquad C_S = E_\theta(o_p, l_p).$$

For expert action chunk $A$ and a shared draw of noise $\epsilon$ and flow time $t$,

$$x_t = (1-t)A + t\epsilon,\qquad u_t = \epsilon - A.$$

The same frozen action-generation mechanism decodes both conditions:

$$v_T = D_0(C_T, x_t, t),\qquad v_S = D_0(C_S, x_t, t).$$

The functional distillation objective (seven real robot control channels, full horizon $H$) is

$$\mathcal L_{\mathrm{AEFD}} = \mathbb E_{\mathrm{pert}}\left[\frac{1}{7H}\|P_7(v_S) - \operatorname{sg}(P_7(v_T))\|_F^2\right].$$

Use the student's native K/V projections via the standard joint forward pass (`flow_pass(..., keep_prefix=False)`), not a reconstruction of its hidden states through the teacher's projections. No hidden-state or K/V matching loss. No separate cross-expert decode is necessary.

### 2.3 Joint correctness and functional supervision

Keep native 32-channel flow matching on every student sample, including clean and perturbed observations:

$$\mathcal L_{\mathrm{FM}} = \mathbb E\left[\frac{1}{32H}\|v_S - u_t\|_F^2\right].$$

The final objective has exactly two terms:

$$\boxed{\mathcal L = \mathcal L_{\mathrm{FM}} + \lambda \mathcal L_{\mathrm{AEFD}}.}$$

FM preserves action correctness; functional distillation teaches the student to use the mature action generator under altered observation conditions. Both losses optimize the same deployed student VLM through the same action-generation path. The expert is frozen, but gradients pass through it to all 18 layers of the student VLM and its vision encoder.

This is inspired by PhysWord's joint supervision of shared attributes and concrete physical behavior, not its word tokens or architecture.

### 2.4 Inference

Deploy the student VLM and the same frozen expert. Standard pi0.5 architecture, no additional parameters, sensors, or inference steps. Reference VLM is training-only. Evaluation uses the student-only EMA checkpoint (`final_ema`) under the exact existing `ecsd/eval/` protocol and `aefd.json` `input_contract`.

## 3. Differences from original AEFD

| Design | Original AEFD | Final AEFD |
|---|---|---|
| Goal | Functional invariance | Reuse manipulation knowledge under observation shifts |
| Initialization | `pi05_base_jax2pt` | `pi05_libero_jax2pt` |
| Reference | EMA teacher (lagging 2,000 steps) | Frozen reference (`pi05_libero_jax2pt`) |
| Interface | Per-layer hidden states (`states[:-1]`) | Native per-layer K/V (all 18 layers) |
| Projection | Teacher reprojects student states | Student native K/V |
| Evaluator | Teacher expert | Shared frozen expert |
| Deployment | Separately trained student expert | Same shared frozen expert |
| Student expert | Trainable | Frozen |
| FM and SD paths | Separate (`flow_pass` + `cross_velocity`) | Unified (single `flow_pass`) |
| Inference overhead | None | None |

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
| Initial SD gradient share | **50%** (updated from 20% based on §6.1 probe) |
| Lambda | Calibrate once on trainable VLM parameters over global batch (`λ = 1 / r`), then fix; `--aefd-warmup 0` (LR already warms up over 500 steps and step-0 `cos(g_FM, g_AEFD) = +0.53`) |
| Evaluation EMA | 0.999, student trainable weights only (`final_ema`); never used as distillation reference |
| Action horizon | 10 |
| Flow steps | 10 |
| Replan interval | 5 |
| State prompt | Off (`discrete_state=False`, consistent with `pi05_libero`) |

### 4.1 Calibration rule

Let $r = \|\nabla_{\theta_{\mathrm{VLM}}} \mathcal L_{\mathrm{AEFD}}\| / \|\nabla_{\theta_{\mathrm{VLM}}} \mathcal L_{\mathrm{FM}}\|$ measured over global-batch averaged gradients on trainable VLM parameters at step 0 (`--calibrate-grad-share 50 --calibrate-target 0.50`). For target share $s = 0.50$:

$$\lambda = \frac{s}{r(1-s)} = \frac{1}{r}.$$

The share is defined relative to the sum of gradient norms, not the norm of their vector sum. On a 64-sample probe at `clean_fm_prob=0.30`, $r_0 \approx 2.87$, giving $\lambda_{50\%} \approx 0.35$ (vs. $\lambda_{20\%} \approx 0.087$). No dynamic gradient balancing, timestep weights, channel weights, or extra auxiliary losses.

### 4.2 Data, online augmentation, and language paraphrases

- **Offline cache**: retain `pairs_v1` (all six categories: `camera`, `lighting`, `background`, `sensor`, `appearance`, `combined`).
- **GPU online photometric & sensor augmentation (`--online-aug-prob 0.6`)**:
  - Applied **on GPU** as fixed-shape, branchless vectorized PyTorch ops on normalized `[-1, 1]` tensors **strictly to perturbed rows** (never to `images_clean` or the 30% clean-FM anchor rows), avoiding any `torch.compile` graph breaks or `.item()` syncs (`< 0.3 ms/step` vs. `~1.15 s/step` = `< 0.03%` overhead).
  - Transforms per augmented perturbed row (matching OpenPI's photometric ranges while respecting color grounding):
    - Brightness multiplier $\sim U[0.7, 1.3]$ (both cameras)
    - Contrast multiplier $\sim U[0.6, 1.4]$ (both cameras)
    - Gamma exponent $\sim U[0.8, 1.25]$ (both cameras)
    - Saturation multiplier $\sim U[0.5, 1.5]$ (both cameras, **masked off** per row when the canonical prompt contains any color keyword in `ecsd.data.pairs.COLOR_TERMS`)
    - Mild additive Gaussian noise $\sigma \sim U[0.0, 0.02]$ on `agentview` (`base_0_rgb`) only, applied with probability `0.3` within augmented rows
    - Clamp back to `[-1, 1]`.
  - Keep `train=False` in OpenPI's `preprocess_observation_pytorch` (its random crop/rotation branch uses Python `if torch.abs(angle) > 0.1:` and would break pairing if applied inconsistently).
- **Verified instruction paraphrases (`--paraphrase-prob 0.5`, optional bank)**:
  - Apply **only on perturbed rows** (`prompt_perturbed`); the frozen reference and the 30% clean-FM anchor rows always use the canonical task instruction (`prompt`).
  - Paraphrases must preserve objects, colors, spatial relations, direction, and action order, and must be **strictly disjoint from LIBERO-Plus test instructions and instances**.
- **Scope note**: `Robot Initial States` and `Objects Layout` remain in the full evaluation but are not claimed to be explicitly solved by this same-state method.

## 5. Implementation specification (for coding agent)

This section is the exact implementation contract. Preserve backward compatibility with existing evaluation (`ecsd/eval/`), existing `aefd.json` `input_contract` keys, and existing non-regression tests.

### 5.1 File-by-file changes

1. **`ecsd/train.py`**:
   - Add parameter partition helper `is_expert_param(name: str) -> bool`: matches `gemma_expert`, `action_in_proj`, `action_out_proj`, `time_mlp_in`, `time_mlp_out`, `state_proj`.
   - Add CLI flags:
     - `--teacher-mode {frozen,ema}` (default: `frozen`)
     - `--distill-mode {shared_output,cross_aefd}` (default: `shared_output`)
     - `--freeze-expert / --no-freeze-expert` (default: `True`)
     - `--online-aug-prob` (float in `[0, 1]`, default: `0.6`)
     - `--paraphrase-file` (optional `Path` to verified JSON paraphrase map `{canonical_prompt: [paraphrase, ...]}`) and `--paraphrase-prob` (float in `[0, 1]`, default: `0.0` when no file given, `0.5` when file is provided)
   - Update Stage-2 defaults: `--steps 10000`, `--lr 1e-5`, `--min-lr 1e-6`, `--warmup 500`, `--clean-fm-prob 0.3`, `--ema 0.999`, `--ema-end 0.999`, `--aefd-warmup 0`, `--calibrate-target 0.50`.
   - When `--freeze-expert` is set: set `p.requires_grad_(False)` for all `is_expert_param(name)` on `student` **before** wrapping in DDP and building `MasterWeightAdamW` (which already filters `p.requires_grad`).
   - Separate the **distillation reference** from the **evaluation EMA**:
     - When `--teacher-mode frozen`: build one frozen `reference` model from `--init` (`requires_grad_(False)`, `eval()`) when `compute_aefd` or `--calibrate-grad-share` is active; skip building it entirely for FM-only arms (`--aefd-weight 0`) to save VRAM and load time. Never update `reference`.
     - Always maintain `eval_ema = EmaTeacher(eval_ema_model)` updated from `student` (decay `0.999`) for saving `final_ema` (note: when `--freeze-expert` is True, `eval_ema` only needs to average trainable VLM tensors; frozen expert weights are identical copies).
   - Unified forward path (`--distill-mode shared_output`):
     - `VelocityNet` uses `flow_pass(self.model, observation, x_t, time, keep_prefix=False)` (no prefix stack retained).
     - Reference uses `flow_pass(reference, obs_clean, x_t, time, keep_prefix=False)` under `torch.inference_mode()` (can be `torch.compile`'d via a lightweight `ReferenceNet` wrapper).
     - `student_batch`: for clean rows (`clean_mask`), substitute `images_clean` and canonical `prompt` (never apply online aug or paraphrase); for perturbed rows (`~clean_mask`), apply GPU online aug (if `online_aug_prob > 0`) and perturbed prompt (if paraphrases enabled).
     - Loss computation:
       ```python
       x_t, u_t = flow_terms(actions, noise, time)
       demo_row = demo_row_loss(v_student, u_t)  # 32-channel MSE, all rows
       if compute_aefd:
           aefd_row = aefd_row_loss(v_student, v_teacher)  # 7-channel MSE
           keep = (~clean_mask).to(dtype=aefd_row.dtype)
           aefd_row = aefd_row * (keep / (1.0 - clean_fm_prob))  # unbiased, DDP-additive
       loss = demo_row.mean() + weight * aefd_row.mean()
       ```
     - Keep `cross_aefd` + `ema` paths working if explicitly requested by flags, so historical tests stay green.
   - Calibration (`calibrate(...)`):
     - Measure norms over **trainable VLM parameters** (`p.requires_grad and not is_expert_param(name)`), averaged across DDP ranks.
     - Note: because `shared_output` uses a single `v_student` for both `L_FM` and `L_AEFD`, `demo_row.mean().backward(retain_graph=True)` followed by `aefd_row.mean().backward()` works cleanly out of one graph.
     - Save `"gradient_scope": "vlm_trainable_parameters_global_batch"`, `"teacher_mode"`, `"distill_mode"`, `"freeze_expert"`, `"clean_fm_prob"`, `"aefd_channels": 7`, `"loss": "fm_plus_weight_aefd"` in `grad_share.json`, and validate compatibility when `--aefd-calibration` is passed.
   - Record `"teacher_mode"`, `"distill_mode"`, `"freeze_expert"`, `"online_aug_prob"`, `"paraphrase_prob"` in `aefd.json` alongside unchanged `"input_contract"`.

2. **`ecsd/flow.py`**:
   - Ensure `VelocityNet` supports `keep_prefix: bool = False` (default `False` for `shared_output`, `True` only when `distill_mode == "cross_aefd"`).
   - Add `ReferenceNet(nn.Module)` wrapping `flow_pass(self.model, observation, x_t, time, keep_prefix=False)[0]` so the frozen reference forward can be `torch.compile`'d cleanly under `torch.inference_mode()`.
   - Keep `prefix_cache` and `cross_velocity` untouched for backward compatibility with existing tests and `tools/check_cross_expert.py`.

3. **`ecsd/model.py`**:
   - Add a standalone, branchless GPU tensor augmentation function `augment_perturbed_images(pixels: torch.Tensor, *, apply_mask: torch.Tensor, color_protected: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor`:
     - Input `pixels`: `(B, 2, 3, H, W)` float32 in `[-1, 1]`.
     - `apply_mask`: `(B,)` bool (`~clean_mask & (rand < online_aug_prob)`).
     - `color_protected`: `(B,)` bool (True if canonical prompt contains a word in `ecsd.data.pairs.COLOR_TERMS`).
     - Pure vectorized PyTorch ops (`torch.where`, no `.item()`, no Python branching), clamped to `[-1, 1]`.
   - Call it inside `Inputs.observation(...)` via optional keyword args (default `None` so evaluation and clean reference calls are bit-for-bit unchanged).

4. **`ecsd/data/pairset.py`**:
   - Accept optional `paraphrases: Mapping[str, Sequence[str]] | None = None` and `paraphrase_prob: float = 0.0`.
   - Keep `sample["prompt"]` as the canonical instruction; when paraphrases are provided, also populate `sample["prompt_perturbed"]` (drawn from `paraphrases[canonical]` with probability `paraphrase_prob`, else canonical) and include `"prompt_perturbed"` in `collate`.

5. **`scripts/train.sh`**:
   - Support all four Stage-2 arms and calibration cleanly with the new defaults (`ECSD_INIT` pointing to `pi05_libero_jax2pt`):
     - `calibrate` (VLM-scoped, target 0.50)
     - `<arm> aefd` (`--freeze-expert --teacher-mode frozen --distill-mode shared_output --aefd-calibration ...`)
     - `<arm> frozen_fm` (`--freeze-expert --aefd-weight 0`)
     - `<arm> direct_vel` (`--no-freeze-expert --teacher-mode frozen --distill-mode shared_output --aefd-calibration ...`)
     - `<arm> full_fm` (`--no-freeze-expert --aefd-weight 0`)

### 5.2 Required unit & regression checks

Before launching cluster training, verify:
1. **Frozen-expert gradient flow test (with `gradient_checkpointing_enable()`)**: assert `expert_grads == 0` on all `is_expert_param` tensors, and strictly positive grad norms on VLM Layer 17, VLM `k_proj`/`v_proj`, and `vision_tower`.
2. **Frozen-reference & student-EMA isolation test**: assert reference parameters are bit-for-bit unchanged across optimizer steps while `eval_ema` tracks student updates only.
3. **Clean-row isolation & unbiased scaling test**: assert clean rows receive `images_clean` + canonical `prompt`, zero online aug, and zero AEFD loss, and that `aefd_row.mean()` matches the perturbed-only mean in expectation.
4. **Online GPU augmentation test**: fixed shapes, finite values in `[-1, 1]`, `apply_mask=False` rows are bit-for-bit unchanged, and `color_protected=True` rows have zero saturation change.
5. **Calibration & metadata test**: VLM-scoped `grad_share.json` validation, `aefd.json` `input_contract` compatibility with `ecsd/eval/libero_plus.py`, plus full `python -m pytest tests -k "not cross_expert" -q` and `ruff check ecsd tests tools`.

## 6. Final experiments

### 6.1 Pre-run empirical validation (150-step held-out 2×4 probe, 2026-12-02)

Before committing 8×A100 compute, all 2×4 combinations (`{Freeze Expert, Train Expert} × {FM, 20%, 50%, λ=1.0}`) were probed on 8×A100 for 150 steps (`batch=8`, 64 train episodes, **16 disjoint held-out validation episodes**, `pi05_libero_jax2pt` init, `lr: 1e-5 → 1e-6`, `30% clean / 70% pert`, identical batches/noise/time). Early-dynamics measurements (1,200 samples; not a closed-loop claim):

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

Three concrete design decisions came out of this probe:
1. **Freezing the action expert preserves 10-step Euler ODE integration**: training the expert lowers one-step `fm_p7` (`0.0714` vs. `0.0744`) but degrades integrated 10-step sampled actions on held-out episodes (`act_c: 0.0790 → 0.0852`, `act_p: 0.1041 → 0.1086`), whereas freezing the expert + 50% distillation retains clean actions to within `+0.25%` (`0.0792`) and achieves the best perturbed action accuracy (`0.1043`).
2. **50% initial VLM gradient share (`λ ≈ 0.35`) is the clear operating point**: gradient share stayed stable (`53.9% → 51.4%`), whereas 20% (`λ ≈ 0.087`) barely separated from `Frozen-Expert FM` (`0.0812` vs. `0.0815`), and `λ = 1.0` began raising `fm_c7`.
3. **Gradient flow verified**: with `gemma_expert` + projections + time MLP frozen under `gradient_checkpointing_enable()`, `expert_grads == 0`, while VLM Layer 17, `k_proj`, and `vision_tower` all receive gradients cleanly (`r0 = 2.874`, `cos(g_FM, g_AEFD) = +0.5304`).

### 6.2 Full Stage-2 2×2 experiment matrix

Run the complete **2×2 factorial (4 arms)** with identical mature initialization (`pi05_libero_jax2pt`), training data, online augmentations, verified paraphrases, and 10k-step budget:

| Arm | VLM | Action expert | Objective | Role in 2×2 |
|---|---|---|---|---|
| `Full-Param FM` | Train | Train | FM | Baseline Stage-2 adaptation; isolates expert freezing vs. full-parameter FM |
| `Frozen-Expert FM` | Train | Freeze | FM | Isolates incremental value of functional distillation under frozen expert |
| `DirectVel` | Train | Train | FM + frozen-ref output distillation (50% VLM share) | End-to-end distillation comparator |
| `AEFD (ours)` | Train | Freeze | FM + shared-expert functional distillation (50% VLM share) | Proposed method (tests freezing × distillation synergy) |

Historical paired FM and original AEFD (from `pi05_base`, 30k steps) are reported as historical Stage-1 experiments, not matched Stage-2 controls.

External baselines: released pi0.5 LIBERO, OpenVLA-OFT, Cross-View Action Consistency; disclose protocol and input differences rather than claim a direct ranking where settings differ.

Evaluate full LIBERO (2,000 episodes) and LIBERO-Plus (10,030 instances) using the existing corrected protocol (`ecsd/eval/cluster.py --bench both`, `final_ema`). Report all perturbation tracks and base-task retention. Closed-loop success is the primary outcome; functional invariance is a diagnostic, not a replacement for task performance.

## 7. Research claim and limitations

The central hypothesis is that fixing mature manipulation computation as the shared functional reference allows targeted distillation to learn robust perception more effectively than end-to-end adaptation, preserving multi-step ODE action generation while adapting the VLM prefix to observation shifts.

The loss is mathematically equivalent to output distillation with a shared frozen action expert; do not claim that the MSE itself or the eliminated cross-expert decode is novel. Freezing the expert may limit adaptation under severe out-of-distribution shifts, and the method's closed-loop advantage over `DirectVel` and `Frozen-Expert FM` is not yet established by full sweeps. The 10k-step budget and learning rate are fixed research choices; the 50% gradient share is motivated by the 150-step held-out probe, not an exhaustive full-sweep search. No new full closed-loop result is claimed yet.

## References within this repository

- [Original AEFD](../ECSD.md)
- [2026-12-02 full experiment](2026-12-02-aefd-vs-paired-fm-8xa100.md)
- [2026-12-02 diagnosis](2026-12-02-aefd-diagnosis-and-improvement-plan.md)
