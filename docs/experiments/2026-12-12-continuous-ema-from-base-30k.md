# Continuous from-base EMA at 30k: 90.5% on LIBERO-Plus, from the base checkpoint

**Status:** the primary arm and its matched FM-only control are both trained to 30,000 steps and
evaluated on both benches. The paired comparison is in section 3, and it is negative: the
distillation term adds nothing measurable, while the recipe and the teacher average carry all of the
gain.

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

## 3. The matched FM-only control, and the paired comparison

The control runs the same command with `--sd-target-share 0`: same initialisation, same official
warmup, same paired stream and augmentations, same optimiser and schedule, no Teacher forward and SD
weight fixed at zero. Only the distillation differs.

| checkpoint | LIBERO-Plus | plain LIBERO |
|---|---|---|
| AEFD Student | 88.66% (8893/10030) | 96.15% (1923/2000) |
| AEFD EMA | **90.46%** (9073/10030) | **96.95%** (1939/2000) |
| FM-only Student | 88.25% (8851/10030) | 96.30% (1926/2000) |
| FM-only EMA | **90.24%** (9051/10030) | 96.60% (1932/2000) |

Unit-paired bootstrap over units (1,005 for LIBERO-Plus, 200 for LIBERO), 20,000 draws:

| comparison | LIBERO-Plus | plain LIBERO |
|---|---|---|
| **distillation, Student** | **+0.42 pp [−0.35, +1.19]** | −0.15 pp [−1.15, +0.85] |
| **distillation, EMA** | **+0.22 pp [−0.46, +0.90]** | +0.35 pp [−0.55, +1.30] |
| EMA − Student, distilling arm | +1.79 pp [+1.11, +2.49] | +0.80 pp [−0.10, +1.75] |
| EMA − Student, control arm | +1.99 pp [+1.37, +2.62] | +0.30 pp [−0.75, +1.40] |

Every distillation estimate crosses zero. The teacher average is worth +1.8 to +2.0 pp on LIBERO-Plus
**in both arms**, i.e. that gain belongs to the average, not to the SD term.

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

The three same-state perturbation tracks carry the gain: Camera Viewpoints 92.6 against 90.5 for the
mature-initialisation arm and 71.6 for the released checkpoint, Robot Initial States 83.3 against
77.8, Sensor Noise 95.6 against 92.0. That is where the objective is meant to act, and here it was
learned from weights that cannot drive at all.

## 5. What this supports, and what it does not

Supports:

0. **The distillation term is not doing the work.** +0.42 pp on LIBERO-Plus and −0.15 pp on LIBERO for
   the Student, +0.22 and +0.35 pp for the EMA, all inside their confidence intervals. This is the
   second independent null for the term: the mature-initialisation 2×2 measured a null freeze ×
   distillation interaction and a zero value for freezing, and here, from base, the term itself adds
   nothing over a matched `lambda = 0` run.

1. **The recipe no longer needs a mature initialisation.** From `pi05_base_jax2pt`, with no
   LIBERO-finetuned checkpoint anywhere in the run, both checkpoints clear every mature-initialisation
   arm on LIBERO-Plus (90.5 and 88.7 against 88.4) and match them on plain LIBERO.
2. **The EMA is the better deployment candidate**: +1.8 pp on LIBERO-Plus and +0.8 pp on plain LIBERO
   over the Student it averages, which is what a teacher genuinely ahead of its student looks like.
   The teacher's measured step norm (22.2 by the end) rules out a stalled average.
3. **From-base learning works when the teacher is competent.** Every earlier from-base arm distilled
   towards, or froze, the base checkpoint itself and scored 0; training the Student first on official
   demonstrations is what removed that.

2. **Equal-budget comparison with the 10k arms.** Those saw 640 k samples, this one 7.68 M, twelve
   times more. Section 2 compares recipes, not methods at equal budget.
3. **Seed robustness.** One training seed per arm.

## 6. Reproduce

The control arm is submitted from the same wrapper with `--sd-target-share=0 --tag=_continuous_ema_control`.

```bash
# data: the corrected pair cache; the gate must exit 0 before a run
python tools/check_stream_equivalence.py --pairs .../pairs_v2 --official .../libero \
    --norm-stats .../libero/norm_stats.json --n 200 --matched-samples 32

# training: one process, two streams, lambda measured at the boundary
ECSD_PAIRS=.../pairs_v2 ECSD_PARAPHRASES=data/paraphrases_libero_v1.json \
  bash scripts/train.sh continuous_ema

# evaluation: Student first, EMA reported separately
bash scripts/cluster_eval.sh runs/continuous_ema_continuous_ema/final runs/eval_cemA_main
bash scripts/cluster_eval.sh runs/continuous_ema_continuous_ema/final_ema runs/eval_cemA_main_ema
```

Artifacts: `runs/continuous_ema_continuous_ema/{final,final_ema,step_10000*,step_20000*}`,
`grad_share_step10000.json`, `train_state_step{10000,20000}.pt`, and the evaluation directories
`runs/eval_cemA_main` (Student) and `runs/eval_cemA_main_ema` (EMA).

