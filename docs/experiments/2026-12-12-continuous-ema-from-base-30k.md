# Continuous from-base EMA at 30k: 90.5% on LIBERO-Plus, from the base checkpoint

**Status:** the primary arm of the continuous-EMA specification is trained to 30,000 steps and
evaluated on both benches. Its matched FM-only control is still training, so the paired comparison
that isolates the distillation term is not in this document.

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

## 3. Where it wins (LIBERO-Plus, per track)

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

## 4. What this supports, and what it does not

Supports:

1. **The recipe no longer needs a mature initialisation.** From `pi05_base_jax2pt`, with no
   LIBERO-finetuned checkpoint anywhere in the run, both checkpoints clear every mature-initialisation
   arm on LIBERO-Plus (90.5 and 88.7 against 88.4) and match them on plain LIBERO.
2. **The EMA is the better deployment candidate**: +1.8 pp on LIBERO-Plus and +0.8 pp on plain LIBERO
   over the Student it averages, which is what a teacher genuinely ahead of its student looks like.
   The teacher's measured step norm (22.2 by the end) rules out a stalled average.
3. **From-base learning works when the teacher is competent.** Every earlier from-base arm distilled
   towards, or froze, the base checkpoint itself and scored 0; training the Student first on official
   demonstrations is what removed that.

Does not support:

1. **"The distillation term produced 90.5%."** This arm has no sibling at the same recipe with
   `lambda = 0` yet; the matched FM-only control is training. Until it lands, the honest attribution is
   the *recipe* (official warmup + continuous EMA + 7.68 M samples), not the SD term alone.
2. **Equal-budget comparison with the 10k arms.** Those saw 640 k samples, this one 7.68 M, twelve
   times more. Section 2 compares recipes, not methods at equal budget.
3. **Seed robustness.** One training seed.

## 5. Reproduce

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

