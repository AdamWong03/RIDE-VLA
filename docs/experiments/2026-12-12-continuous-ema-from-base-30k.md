# Continuous from-base EMA at 30k: 90.5% on LIBERO-Plus, from the base checkpoint

**Correction, 2026-12-13.** Both 30k runs trained with SD and seed 42. The run labelled
`control` is a repeat of the main recipe. The matched augmented FM-only result is pending.
Section 3 preserves the original scores and intervals with corrected labels.

## 1. What ran

| | |
|---|---|
| Student initialisation | released `pi05_base_jax2pt` (no LIBERO fine-tune) |
| Teacher | full-model FP32 EMA of the Student, decay 0.999, one update per optimiser step, BF16 forward copy on the GPU |
| Steps / samples | 30,000 optimiser steps at effective batch 256 (`--batch 64 --accum 4`, 8 rows per rank) = **7.68 M samples** |
| Phase 1 (steps 1-10,000) | the official LIBERO stream, `lambda = 0`, openpi's own `train=True` preprocessing |
| Phase 2 (steps 10,001-30,000) | `pairs_v2` only: Student reads the perturbed view on every row, Teacher the clean view and the canonical instruction, online augmentation 0.6, paraphrase 0.5 |
| lambda | measured at completed step 10,000 on the Student and EMA *as they stood there*: r = 3.564 over 50 effective batches (12,800 rows), lambda_max = 0.07014 for a 20% VLM gradient share, ramped over 2,000 steps |
| LR | peak 5e-5, cosine floor 3e-5, warmup 1,000 |
| Memory / speed | 48.7 GiB per card; 2.90 s/step in phase 1, 3.6 s/step in phase 2, on 8xA100 |
| Final training loss | `fm_demo` 0.0034, `aefd` 0.0055, teacher step norm 22.2 (the average never stalled) |

The microbatch size is engineering, not contract: the contract fixes the effective batch at 256. A
measured A/B with 16 rows per rank (`--batch 128 --accum 2`) came out seven times slower in phase 1
(19.96 s/step against 2.88), so 8 rows per rank stays.

## 2. Closed loop (same protocol as every other arm)

| checkpoint | LIBERO-Plus | plain LIBERO |
|---|---|---|
| EMA (the teacher average) | **90.5%** (9073/10030) | **97.0%** (1939/2000) |
| Student | **88.7%** (8893/10030) | **96.2%** (1923/2000) |

Reference points from the same evaluator and protocol:

| arm | LIBERO-Plus | plain LIBERO |
|---|---|---|
| **this run, EMA** | **90.5%** | **97.0%** |
| **this run, Student** | **88.7%** | 96.2% |
| AEFD 10k, mature init (previous best) | 88.1% | 97.1% |
| DirectVel 10k, mature init | 88.4% | 96.5% |
| released pi0.5-LIBERO (the mature init itself) | 84.1% | 97.0% |
| from-base arms that distilled towards the base checkpoint | 0.0-0.1% | 0.1% |

## 3. Two SD runs with the same training seed

The original wrapper forwarded `--sd-target-share=0`, but the training shell ignored trailing
options. Job 106087050 saved `sd_target_share=0.2` in `args.json` and calibrated λ = 0.07202685
in `grad_share_step10000.json`. All 400 paired log windows have positive SD loss and weight.
The main run (106058842) calibrated λ = 0.07013776. Both checkpoints report
`objective=aefd`, `teacher_mode=ema` and `distill_mode=shared_output`.

| checkpoint | LIBERO-Plus | plain LIBERO |
|---|---|---|
| AEFD Student | 88.66% (8893/10030) | 96.15% (1923/2000) |
| AEFD EMA | **90.46%** (9073/10030) | **96.95%** (1939/2000) |
| SD repeat Student (old control label) | 88.25% (8851/10030) | 96.30% (1926/2000) |
| SD repeat EMA (old control label) | 90.24% (9051/10030) | 96.60% (1932/2000) |

Unit-paired bootstrap over units (1,005 for LIBERO-Plus, 200 for LIBERO), 20,000 draws:

| comparison | LIBERO-Plus | plain LIBERO |
|---|---|---|
| SD main − repeat, Student | +0.42 pp [−0.35, +1.19] | −0.15 pp [−1.15, +0.85] |
| SD main − repeat, EMA | +0.22 pp [−0.46, +0.90] | +0.35 pp [−0.55, +1.30] |
| EMA − Student, SD main | +1.79 pp [+1.11, +2.49] | +0.80 pp [−0.10, +1.75] |
| EMA − Student, SD repeat | +1.99 pp [+1.37, +2.62] | +0.30 pp [−0.75, +1.40] |

The two runs both scored higher with EMA than with their respective Students on LIBERO-Plus.
Neither comparison estimates the benefit of SD over augmented FM or independent training-seed variability.

## 4. Where the gain sits, track by track (LIBERO-Plus)

| track | EMA | Student | AEFD 10k (mature init) | pi0.5 init |
|---|---|---|---|---|
| Background Textures |  94.8% |  92.2% |  93.9% |  96.3% |
| Camera Viewpoints |  92.6% |  91.8% |  90.5% |  71.6% |
| Language Instructions |  86.1% |  83.8% |  84.2% |  84.7% |
| Light Conditions |  96.4% |  96.7% |  96.5% |  96.6% |
| Objects Layout |  87.0% |  86.1% |  85.3% |  86.0% |
| Robot Initial States |  83.3% |  79.2% |  77.8% |  74.9% |
| Sensor Noise |  95.6% |  93.7% |  92.0% |  85.8% |

The largest gains over the released checkpoint are on Camera Viewpoints, Sensor Noise and Robot
Initial States. The last of these changes the physical state. Report it separately from observation shifts.

## 5. What this supports, and what it does not

Supports:

1. This recipe reached 90.46% on LIBERO-Plus from `pi05_base_jax2pt`.
2. EMA is a promising deployment choice for this recipe.

The incremental effect of SD, the effect of the warmup alone and generalization across seeds
remain open. The 10k mature-initialization runs used 640k presentations versus 7.68M here.
Their freeze × distillation interaction and the SD main effect answer different questions.

## 6. Reproduce

Keep the historical `_continuous_ema_control` directory intact. On the cluster, use a fresh
run tag and select the arm explicitly. The continuous launcher passes `--aefd-weight 0` for
both arms. Verify `sd_target_share` in the resolved configuration before a long run.

```bash
# data: the corrected pair cache; the gate must exit 0 before a run
python tools/check_stream_equivalence.py --pairs .../pairs_v2 --official .../libero \
    --norm-stats .../libero/norm_stats.json --n 200 --matched-samples 32

# Matched Full K FM on the cluster. The existing main SD run is retained.
GPUS=8 LOG_EVERY=50 SAVE_TRAINING_STATE=1 TEACHER_EMA_DEVICE=cuda \
  bash scripts/cluster_train.sh continuous_ema --sd-target-share=0 --seed=42 --tag=_k4_fm_s42

# New evaluation directories keep the original results intact.
bash scripts/cluster_eval.sh runs/continuous_ema_k4_fm_s42/final runs/eval_k4_fm_s42
bash scripts/cluster_eval.sh runs/continuous_ema_k4_fm_s42/final_ema runs/eval_k4_fm_s42_ema
```

Artifacts: `runs/continuous_ema_continuous_ema/{final,final_ema,step_10000*,step_20000*}`,
`grad_share_step10000.json`, `train_state_step{10000,20000}.pt`, and the evaluation directories
`runs/eval_cemA_main` (Student) and `runs/eval_cemA_main_ema` (EMA).

