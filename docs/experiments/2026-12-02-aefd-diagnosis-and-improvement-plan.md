# First-Principles Diagnosis of AEFD vs. Paired-FM & Next-Iteration Improvement Plan

Follow-up analysis of [2026-12-02-aefd-vs-paired-fm-8xa100.md](2026-12-02-aefd-vs-paired-fm-8xa100.md), where both arms improved over the released `pi05_libero` checkpoint on LIBERO-plus (`fm` 87.9%, `aefd` 87.3% vs. `ref` 84.1%), yet **AEFD showed no gain over the paired-FM control** (`-0.61 pp [-1.31, +0.09]` on LIBERO-plus, `-1.20 pp [-2.35, -0.05]` on plain LIBERO), and **both arms regressed below `ref`** on Background Textures (`-2.4/-2.6`), Light Conditions (`-1.4/-1.3`), and Language Instructions (`-2.6/-4.0`).

All diagnostics below were measured directly on the saved step-30,000 checkpoints (`runs/aefd/{final,final_ema}`, `runs/fm/{final,final_ema}`, `pi05_base_jax2pt`, `pi05_libero_jax2pt`) and `pairs_v1`.

---

## 1. Executive Summary

1. **AEFD's invariance mechanism works**: even under severe signal corruption, `aefd_ema` cut camera velocity sensitivity by **46%** (`0.00275 → 0.00149`) and 10-step Euler sampled-action invariance MSE by **21×** (`0.00402 → 0.00019`), which is why Camera Viewpoints remained positive (`+0.81 pp`; `+2.1 pp` on `libero_spatial` and `libero_10`).
2. **Why AEFD lost overall — 96.4% EMA-lag hijacking**: under from-scratch fine-tuning (`pi05_base`), flat high LR (`5e-5` at `batch=64`), and slow EMA (`0.9995`, $\tau = 2000$ steps), **96.4% of the AEFD loss at step 30k is pure student-vs-teacher weight/basis lag on identical clean images**, and only **9.3%** is perturbation invariance. AEFD acted as a strong temporal brake pulling the student VLM backward toward a 2,000-step-old teacher, degrading clean `FM_7` by **+19.1%** (`0.04321 → 0.05146`) and erasing its invariance gains across plain LIBERO, Robot Initial States, Language, and Sensor Noise.
3. **Why an unadapted EMA teacher violates functional distillation**: on `pi05_base` (step 0), the pure invariance gradient has near-zero alignment with the task gradient (`cos = +0.1184`); by step 30k under EMA lag, it drops to `+0.0610`. Switching to a **converged, frozen clean specialist teacher (`pi05_libero`)** eliminates lag completely and raises pure invariance–task gradient alignment to **`+0.5071`** (**4.3×** step 0, **8.3×** step 30k), with direct velocity distillation reaching `+0.5195` (VLM) / `+0.6355` (Expert).
4. **Why both arms regressed below `ref` on Background / Lighting / Language**: forcing `preprocess(..., train=False)` disabled OpenPI's 100%-step online photometric/geometric augmentations while `pairs_v1` only stores `K=4` fixed variants per episode (~60–65% of episodes have zero lighting or background variants), and 30k flat-LR steps on 40 fixed prompt strings overfit the VLM language tower.
5. **Validated by held-out micro-ablation**: a 60-step controlled ablation from `pi05_libero` on 16 held-out validation episodes confirms that **Stage-2 frozen-teacher distillation** (`Frozen-AEFD` and `Frozen-DirectVel`) beats `paired-FM` simultaneously on perturbation invariance **and** clean action retention, whereas unanchored zero-lag self-consistency degrades both due to confirmation-bias drift.

---

## 2. Quantitative Root-Cause Analysis

### 2.1 Root Cause 1: 96.4% of AEFD Loss Is Stale EMA-Lag, Not Perturbation Invariance

Decompose the AEFD residual in `ecsd/train.py` by inserting $v_{\text{cross,clean}} = D_{\theta_T}(f_{\theta_S}(o_{\text{clean}}), x_t, t)$:

$$v_{\text{cross}} - v_T = \underbrace{\Bigl[D_{\theta_T}(f_{\theta_S}(o_{\text{pert}})) - D_{\theta_T}(f_{\theta_S}(o_{\text{clean}}))\Bigr]}_{\Delta_{\text{inv}}:\ \text{perturbation invariance}} + \underbrace{\Bigl[D_{\theta_T}(f_{\theta_S}(o_{\text{clean}})) - D_{\theta_T}(f_{\theta_T}(o_{\text{clean}}))\Bigr]}_{\Delta_{\text{lag}}:\ \text{EMA weight/basis lag}}$$

#### Evidence A — Training Curve Divergence (`metrics.jsonl`)

| Step Window | `fm_demo` (`fm`) | `fm_demo` (`aefd`) | Diff (`aefd` vs `fm`) | `aefd` Loss | `λ·aefd / fm_demo` |
|---|---:|---:|---:|---:|---:|
| 1k–2k (`lr ≤ 1e-5`, `ema ≤ 0.994`) | 0.02590 | 0.02555 | **-1.34%** | 0.00573 | 0.053 |
| 2k–5k (`ema → 0.9995`) | 0.02293 | 0.02276 | -0.73% | 0.00611 | 0.063 |
| 5k–10k (`lr → 5e-5`, `ema = 0.9995`) | 0.02038 | 0.02045 | **+0.36%** | 0.00743 | 0.085 |
| 10k–15k (flat `lr = 5e-5`) | 0.01773 | 0.01795 | +1.21% | 0.00783 | 0.103 |
| 15k–20k (flat `lr = 5e-5`) | 0.01427 | 0.01453 | +1.83% | 0.00814 | 0.132 |
| 20k–25k (flat `lr = 5e-5`) | 0.01231 | 0.01257 | +2.06% | **0.00888** | 0.166 |
| 25k–30k (flat `lr = 5e-5`) | 0.01051 | 0.01079 | **+2.73%** | 0.00872 | 0.190 |

Instead of decreasing as invariance improved, `aefd` loss **rose +55%** once `ema_decay` reached `0.9995` ($\tau = 2000$ steps) and `lr` hit flat `5e-5`. Exactly at that transition, `fm_demo(aefd)` flipped from better (`-1.34%`) to monotonically worse (`+2.73%`).

#### Evidence B — Exact Step-30k Decomposition (`runs/aefd/final` vs. `runs/aefd/final_ema`, `n=128`)

- Weight drift $\|\theta_S - \theta_T\| / \|\theta_T\|$: VLM `1.17%` ($\|\Delta\| = 55.46$), Expert `2.62%` ($\|\Delta\| = 19.50$).
- Student vs. EMA clean loss: `FM_7(student) = 0.06751` vs. `FM_7(EMA) = 0.05146` (+31% oscillation around the basin center due to flat `lr=5e-5` at `batch=64`).

| Component (7-ch MSE) | Overall | `camera` | `sensor` | `lighting` | `background` | `appearance` |
|---|---:|---:|---:|---:|---:|---:|
| `aefd_tot` | `0.01305` | `0.01626` | `0.01490` | `0.00932` | `0.00714` | `0.00820` |
| **`delta_lag` (same clean image)** | **`0.01258` (96.4%)** | `0.01546` (95.0%) | `0.01505` (101%) | `0.00903` (96.9%) | `0.00756` (106%) | `0.00843` (103%) |
| **`delta_inv` (pure perturbation)** | `0.00121` (9.3%) | `0.00191` | `0.00003` | `0.00047` | `0.00115` | `0.00006` |
| `lag / inv` ratio | **10.4×** | **8.1×** | **502×** | **19.2×** | **6.6×** | **140×** |

#### Evidence C — Cross-Model Task Fit vs. Invariance (`n=128` velocity, `n=32` 10-step Euler actions)

| Checkpoint | Clean `FM_7` ↓ | Pert `FM_7` ↓ | Vel Inv MSE_7 ↓ | Camera Vel MSE ↓ | Action L1 (clean / pert) ↓ | Action Inv L1 / MSE ↓ | L17 Prefix Drift ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ref (pi05_libero)` | 0.09309 | 0.11511 | 0.02655 | 0.04889 | 0.0885 / 0.1103 | 0.0477 / 0.01147 | 0.1879 |
| `fm_ema` | **0.04321** | **0.04444** | 0.00180 | 0.00275 | **0.0788 / 0.0800** | 0.0143 / 0.00402 | 0.1399 |
| `aefd_ema` | 0.05146 *(+19.1%)* | 0.05120 *(+15.2%)* | **0.00121** *(-33%)* | **0.00149** *(-46%)* | 0.0819 / 0.0815 | **0.0077 / 0.00019** *(21×↓)* | **0.1197** *(-14%)* |

---

### 2.2 Root Cause 2 & 3: Gradient Alignment Collapse, Gate-C Calibration Drift & Cross-Expert Asymmetry

Measured over 64 samples (1 global batch) with separate VLM (2.6B) vs. Action Expert (300M) norms:

| Regime | `‖g_FM‖` VLM / Expert Energy | Effective AEFD Share (All / VLM) | `‖g_LAG‖ / ‖g_INV‖` | `cos(FM, INV)` | `cos(AEFD, LAG / INV)` | Direct Vel `cos(FM)` (VLM / Exp) |
|---|---:|---:|---:|---:|---:|---:|
| **A: Step 0** (`pi05_base → pi05_base`) | 86.0% / 14.0% | 11.3% / 12.1% | 0.00× | `+0.1184` | `0.000 / +1.000` | `+0.2071 / +0.1606` |
| **B: Step 30k** (`aefd/final → final_ema`) | 39.6% / 60.4% | 24.5% / **34.0%** | **3.36×** | **`+0.0610`** | **`+0.867 / +0.258`** | `+0.7086 / +0.4886` |
| **C: Step 30k Self-SG** (`aefd/final → sg(S)`) | 39.6% / 60.4% | — | 0.00× | — | — | `+0.0095 / +0.0689` |
| **D: Clean Specialist** (`pi05_libero → pi05_libero`) | 68.0% / 32.0% | 39.3% / 44.0% | **0.00×** | **`+0.5071`** | `0.000 / +1.000` | **`+0.5195 / +0.6355`** |

Key structural findings:
1. **Calibration drift (2.8×)**: Gate C calibrated $\lambda = 0.23527$ at step 0 over all student parameters when VLM carried 86% of FM gradient energy. By step 30k, VLM FM gradient shrank 18× (`0.627 → 0.0347`) while AEFD VLM gradient stayed high (`0.0759`) due to lag, pushing AEFD's actual VLM gradient share to **34.0%**—87% of which aligned with `g_LAG` (`cos(LAG, INV) = -0.0890`).
2. **Cross-expert co-adaptation shock**: `MSE_7(D_T(f_S(clean)), D_S(f_S(clean)))` was **+34.5% larger** in AEFD (`0.00387`) than in FM (`0.00288`), because AEFD anchors `f_S` to the lagging `D_T` while `D_S` moves with `L_FM`.
3. **Gradient blind spots in `ecsd/flow.py`**: `prefix_cache(teacher, states[:-1])` uses the frozen teacher's `k_proj`/`v_proj` and drops `states[18]`, so student VLM **layer 17** receives zero AEFD gradient, student `k_proj`/`v_proj` receive no direct expert cross-attention gradient, and the student Action Expert receives zero invariance supervision (whereas in Regime D, direct velocity distillation gives the Action Expert a `+0.6355` FM-aligned gradient).

---

### 2.3 Root Cause 4: Offline Augmentation & Data Coverage Gaps (Both Arms vs. `ref`)

| Factor | `ref (pi05_libero)` | Current `fm` / `aefd` | Observed Impact |
|---|---|---|---|
| Online image aug (`preprocessing_pytorch.py`) | `train=True` (100% steps: crop 95%, ±5° rot, brightness `[0.7,1.3]`, contrast `[0.6,1.4]`, saturation `[0.5,1.5]`) | Forced `train=False` everywhere | `Light Conditions -1.4`, `Background Textures -2.4` |
| Offline cache diversity | N/A | `K=4` fixed variants/ep; `lighting` 12%, `background` 10% (~60–65% of episodes have 0 lighting/bg variants); bg only tints/flattens `mat_rgba` | Overfits to 1,536 fixed trajectories (`FM_7` 0.043 vs `ref` 0.093) |
| Clean sample budget | 7.68M clean samples (1,693 eps, `batch=256`) | 0.38M clean samples (20% × 1.92M, 1,536 eps, `batch=64`) | Higher SGD noise, 20× fewer clean views |
| Language diversity | `pi05_base` → `pi05_libero` (`batch=256`) | 30k flat `lr=5e-5` steps on 40 exact prompt strings | `Language Instructions -2.6 (fm) / -4.0 (aefd)` |

---

## 3. Held-Out Micro-Ablation Verification

60 steps from `pi05_libero_jax2pt`, `batch=8`, cosine `lr: 1.5e-5 → 1.5e-6` (10-step warmup), identical training batches and `(noise, t)` across all arms, evaluated on **16 held-out validation episodes**:

| Arm | Val Clean `FM_7` ↓ | Val Pert `FM_7` ↓ | Vel Inv ↓ | Cam Inv ↓ | Action L1 Clean ↓ | Action L1 Pert ↓ | Action Inv L1 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Init (`pi05_libero`) | 0.04830 | 0.06081 | 0.01636 | 0.02428 | **0.0761** | 0.0795 | 0.0343 |
| 1. `paired-FM` (control) | 0.04811 | 0.05588 | 0.01129 | 0.01643 | 0.0807 *(+6.0%)* | 0.0821 | 0.0280 |
| 2. `Frozen-AEFD (λ=0.25)` | 0.04791 | 0.05598 | 0.01112 | 0.01617 | 0.0800 | 0.0819 | 0.0274 |
| 5. `Frozen-AEFD (λ=1.00)` | 0.04844 | 0.05594 | **0.01091** | **0.01587** | 0.0784 | 0.0819 | **0.0258** |
| 3. `Frozen-DirectVel (λ=0.25)` | **0.04646** | **0.05505** | 0.01119 | 0.01625 | 0.0781 | 0.0817 | 0.0262 |
| 4. `Frozen-DirectVel (λ=1.00)` | 0.04721 | 0.05553 | 0.01112 | 0.01619 | **0.0771** | **0.0813** | 0.0259 |
| 7. `Frozen-DirectVel + 0.2 CleanFM` | 0.04767 | 0.05633 | 0.01166 | 0.01700 | **0.0761** *(0% drop)* | **0.0813** | 0.0268 |
| 6. `Zero-Lag Self-Inv (λ=1.00)` | 0.05141 | 0.05904 | 0.01125 | 0.01644 | 0.0823 | 0.0844 | 0.0259 |

Takeaways:
- **Frozen clean teacher works**: both `Frozen-AEFD` and `Frozen-DirectVel` beat `paired-FM` on invariance **and** clean action retention.
- **Role separation**: `Frozen-AEFD (λ=1.0)` achieves the lowest velocity/camera/action invariance error (`0.01091 / 0.01587 / 0.0258`); `Frozen-DirectVel` achieves the best clean/perturbed task accuracy (`fm_c7=0.04646`, `fm_p7=0.05505`, `act_c=0.0771`, `act_p=0.0813`); `Frozen-DirectVel + 0.2 CleanFM` preserves `pi05_libero`'s clean action accuracy with **0.0% forgetting** (`0.0761 → 0.0761`).
- **Self-consistency without a clean anchor fails**: Arm 6 (`Zero-Lag Self-Inv`) degrades every task metric (`fm_c7=0.05141`, `act_c=0.0823`) because the clean branch drifts alongside the perturbed branch.

---

## 4. Improvement Plan

### P0 — Stage-2 Frozen Clean Teacher & Optimization Fixes

1. **Two-stage distillation from converged clean specialist (`pi05_libero_jax2pt`)**:
   - Initialize both student $S$ and teacher $T_0$ from the converged clean LIBERO checkpoint (`pi05_libero_jax2pt`, 97.0% plain LIBERO).
   - Add `--teacher-mode {frozen,ema}` to `ecsd/train.py`, defaulting to `frozen` for Stage-2 runs (zero EMA lag; $T_0$ doubles as a functional trust-region anchor preserving clean/language/lighting/background performance). Still maintain a separate evaluation EMA shadow of $S$ (`final_ema`) for smooth closed-loop rollouts.
   - Note: if a single-stage from-`pi05_base` ablation is ever required for the paper, keep AEFD off during Stage-1 convergence and turn it on only with cosine LR decay and fast EMA (`0.995–0.999`), never flat `5e-5` + `0.9995`.
2. **Cosine LR decay & short post-training budget**:
   - `batch=64`, `steps=5,000–10,000` (vs. 30,000 from scratch: 3–6× faster), `warmup=500`, `lr=1.5e-5`, **`min_lr=1.5e-6`** (10× cosine decay), `clean_fm_prob=0.3–0.4`.
3. **Compare both distillation paths & fix K/V blind spots**:
   - Add `--distill-mode {cross_aefd,direct_vel,hybrid}`:
     - `cross_aefd`: $L_{\text{FM}} + \lambda \|D_{T_0}(\text{KV}_{T_0}(f_S(o_{\text{pert}}))) - D_{T_0}(f_{T_0}(o_{\text{clean}}))\|_7^2$ (also test student-projected K/V variant `cross_aefd_student_kv` so student `k_proj`/`v_proj` receive direct expert gradients).
     - `direct_vel`: $L_{\text{FM}} + \lambda \|D_S(f_S(o_{\text{pert}})) - D_{T_0}(f_{T_0}(o_{\text{clean}}))\|_7^2$ (updates both VLM and Action Expert, zero expert-swap shock).
     - `clean_fm_plus_distill` (Arm 7 variant): clean rows receive `L_FM`, perturbed rows receive `L_distill` (plus optional small perturbed `L_FM`), minimizing target variance from $u_t$ on perturbed inputs.
   - Use stronger distillation weights (`λ ∈ {0.5, 1.0}`) since $v_{T_0}(o_{\text{clean}})$ is a zero-noise target; optionally restrict or upweight distillation to $t \in [0.2, 1.0]$ where visual conditioning governs the action.
   - If using Gate C calibration, scope norms to **VLM parameters** (`--calibrate-scope vlm`) at the Stage-2 init checkpoint (`pi05_libero`), not `pi05_base`.

### P1 — Zero-Overhead Online Photometric/Sensor Augmentation & Language Robustness

1. **GPU-vectorized online appearance/lighting/sensor augmentation on `images_perturbed` only**:
   - **Performance impact: negligible (< 0.03% of step time)**. Current step breakdown on 8×A100 is `data_s = 0.00019 s` vs. `compute_s = 1.09 s` (`fm`) / `1.52 s` (`aefd`). Applying vectorized PyTorch elementwise transforms (brightness `[0.7, 1.3]`, contrast `[0.6, 1.4]`, saturation `[0.5, 1.5]` masked out for color-keyword prompts, gamma `[0.8, 1.25]`, mild additive Gaussian noise on `agentview`) on GPU to `(8, 2, 3, 224, 224)` (~9.6 MB) after `div_(127.5).sub_(1.0)` takes **< 0.3 ms/step** on A100, keeps tensor shapes static (`torch.compile`-safe, zero graph breaks), and leaves `images_clean` untouched so same-state pairing remains exact.
   - Apply with e.g. `p = 0.5–0.7` on `images_perturbed` (and optionally mild photometric jitter on clean-FM rows at `p = 0.3`) to eliminate the 60–65% episode gap on lighting/appearance and prevent memorization of the `K=4` fixed offline variants.
2. **Offline prompt paraphrase bank (zero simulator cost)**:
   - Generate 20–30 verified semantic paraphrases per task for the 40 LIBERO tasks and sample them on the student side during training while keeping the teacher's canonical prompt (or matching prompts). This directly targets the `Language Instructions` track (currently 80.7%–84.7%) without violating same-state equivalence.
3. **Optional cache upgrade (if pushing Background Textures further)**:
   - Replace `mat_texid = -1` solid-color flattening in `ecsd/data/render.py` with procedural/real texture swaps (wood, marble, fabric, checkerboard) on non-protected background materials.

### P2 — Verification Experiment Matrix (Low Compute First)

Run a fast 8×A100 (or 4×A100) Stage-2 comparison at **5,000 steps** (~1.5–2 hours/arm on 8×A100) from `pi05_libero_jax2pt`, `batch=64`, `lr=1.5e-5 → 1.5e-6`, `warmup=500`, `clean_fm_prob=0.3`, with GPU online photometric augmentation enabled:

| Arm | Objective | Purpose |
|---|---|---|
| `s2_fm` | Paired-FM (`λ=0`) | Stage-2 control with identical init, schedule, and online aug |
| `s2_frozen_aefd` | Frozen `pi05_libero` teacher, `cross_aefd` (`λ=0.5` or `1.0`) | Tests core AEFD hypothesis with lag eliminated |
| `s2_frozen_direct` | Frozen `pi05_libero` teacher, `direct_vel` (`λ=0.5` or `1.0`) | Tests whether full-model functional distillation beats VLM-only cross-decode |
| `s2_distill_clean_anchor` | Clean-FM + Frozen `direct_vel` (`λ=1.0`) | Tests zero-forgetting clean-anchored distillation (Arm 7) |

**Fast gating evaluation before full 10,030-instance sweeps**:
1. Run plain LIBERO (2,000 instances) + LIBERO-plus targeted subset (`Camera Viewpoints`, `Sensor Noise`, `Background Textures`, `Light Conditions`, `Language Instructions`, `--per-track 20`).
2. **Success gate**: plain LIBERO $\ge$ `97.0%` (matching/beating `ref`), no regression on Light/Background/Language vs. `ref`, and a statistically clear margin of `s2_frozen_aefd` / `s2_frozen_direct` over `s2_fm` before committing to the full 10,030-instance sweep and multi-seed confirmation.
