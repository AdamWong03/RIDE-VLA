# Continuous from-base EMA at 30k: 90.5% on LIBERO-Plus, from the base checkpoint

**Status.** The main arm and the matched FM-only control of §3 are both complete and evaluated on
both benchmarks, Student and EMA. Section 3 is the comparison that decides the objective.

The [December 15 follow-up](2026-12-15-distillation-diagnosis.md) checks the warmup RNG states,
measures the clean-view advantage at three checkpoints, and compares the first five sampled actions.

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

## 3. The matched FM-only control

The control is a run that differs from the main arm in exactly one field. `args.json` for the two
runs agrees on init, cache, warmup, batch, accumulation, learning rate, augmentation, paraphrase
bank and seed, and disagrees only on `out` and `sd_target_share` (0.2 against 0.0); the launcher
parses `--sd-target-share`, `--seed` and `--tag` and refuses anything it does not recognise
(`c5ae6da`), which is what makes that claim checkable from the recorded arguments rather than assumed.

| | LIBERO-Plus Student | LIBERO-Plus EMA | plain LIBERO Student | plain LIBERO EMA |
|---|---|---|---|---|
| AEFD, SD on (106058842) | 88.66% (8893/10030) | **90.46%** (9073/10030) | 96.15% (1923/2000) | 96.95% (1939/2000) |
| FM-only control (106179730) | **89.34%** (8961/10030) | **90.50%** (9077/10030) | **97.25%** (1945/2000) | **97.30%** (1946/2000) |

The control is the same recipe with `--sd-target-share 0`: same `pairs_v2` cache, same 10k official
warmup, same 20k paired phase, same 64 × accum 4, the same LR schedule, augmentation, paraphrase
bank and seed 42. It builds no reference model (peak 41.9 GiB against 48.7), runs no teacher forward
(2.78 s/step in the paired phase against 3.6), writes no `grad_share_step*.json`, and logs
`aefd_weight = 0` and an SD loss of exactly zero for all 30,000 steps.

Unit-paired bootstrap over units (1,005 for LIBERO-Plus, 200 for LIBERO), 20,000 draws, control
minus SD, so a positive number means the *control* is better:

| comparison | LIBERO-Plus | plain LIBERO |
|---|---|---|
| EMA − EMA | +0.04 pp [−0.65, +0.72] | +0.35 pp [−0.50, +1.25] |
| Student − Student | +0.67 pp [−0.13, +1.49] | **+1.10 pp [+0.20, +2.05]** |

**The distillation term is null here, and on plain LIBERO it is worse than null.** The SD arm's EMA
sits +1.79 pp above its own Student on LIBERO-Plus [+1.11, +2.49], which reads like the distillation
working. The control, with no distillation at all, still shows **+1.16 pp [+0.60, +1.72]**: most of
that gap is the averaged weights, and the SD arm's larger gap comes from a *lower Student*, not from
a higher average (90.46% against 90.50%). What remains of the method's incremental value from base is
a null EMA effect and a Student a point worse on plain LIBERO.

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

1. This recipe reaches 90.46-90.50% on LIBERO-Plus from `pi05_base_jax2pt`, i.e. without the
   LIBERO-finetuned initialisation that the earlier 2×2 started from (that checkpoint scores 84.1%
   on the same protocol), using 7.68M samples.
2. The EMA of the weights is worth +1.8 pp over the Student, in *both* arms, so it is a property of
   averaging and not of the objective.
3. **The distillation term contributes nothing measurable from base** at this budget: +0.04 pp on
   the EMA comparison and +0.67 pp on the Student comparison over LIBERO-Plus, with the Student
   *losing* 1.10 pp on plain LIBERO when SD is on.

Does not support a claim that SD helps from base. The mature-initialisation result (+1.07 / +1.75 pp)
was measured against a teacher that could already drive; here the teacher is the Student's own
1000-step-lagged average, and the pair of experiments says the term is worth what the teacher is
worth. Remaining open: whether a longer warmup (so the average lags a better Student) or a slower
teacher decay changes that, and whether the plain-LIBERO loss is a real cost of distilling from a
weaker teacher.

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

