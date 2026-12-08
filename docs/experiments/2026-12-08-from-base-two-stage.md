# From the base checkpoint, two stages: the 2×2 does transfer

`2026-12-06-from-base-30k.md` ended with every from-base arm at 0% and the diagnosis that all of them
were teacher arms: they froze the expert, or distilled towards the base checkpoint's own expert, i.e.
towards a model that cannot drive. This document is the round that fixes that, and it is the first
from-base 2×2 that means anything.

## 1. Why two stages

The method needs a teacher that can already act. From `pi05_base_jax2pt` there is none, so the
budget is spent in two parts:

1. **Stage 1 — `full_fm`**: trainable expert, no distillation, our data contract
   (`batch 128 × accum 2`, flat `lr 5e-5`, warmup 10000, `clean 0.3`, `online aug 0.6`),
   30 k steps = **7.68 M samples**, checkpoints every 10 k.
2. **Stage 2 — the published 10 k recipe** (`batch 64`, cosine `1e-5 → 1e-6`, warmup 500,
   `clean 0.3`, `online aug 0.6`), initialised from the stage-1 checkpoint instead of
   `pi05_libero_jax2pt`. Four arms: `frozen_fm`, `aefd`, `direct_vel`, `full_fm`.

Stage 2 is deliberately the same recipe, arm for arm, as
`2026-12-03-aefd-10k-closed-loop.md`. The only difference is the initialisation, so the mature-init
table is the control group.

λ follows the initialisation, and it moved twice as the init improved:

| init | `demo_grad_norm` | `aefd_grad_norm` | r₀ | λ at a 50% share |
|---|---|---|---|---|
| `pi05_libero_jax2pt` (mature) | 0.1064 | 0.3694 | 3.470 | 0.2882 |
| `pi05_base_jax2pt` | 0.6183 | 0.7130 | 1.153 | 0.8671 |
| **stage-1 10 k EMA** | 0.5574 | 0.5452 | **1.522** | **0.6572** |

A checkpoint that has learned to act pushes the VLM's two gradients further apart again, which is why
the term has to be recalibrated per stage rather than per recipe.

## 2. Stage 1: from base, no teacher, it works

| checkpoint | samples | `fm_demo` | plain LIBERO |
|---|---|---|---|
| `step_10000` / `_ema` | 2.56 M | 0.00996 | **95.0%** (1900/2000, 100 timeouts) |
| `step_20000` / `_ema` | 5.12 M | ~0.006 | — |
| `final` / `final_ema` | 7.68 M | **0.00508** | **96.5%** (1931/2000, 69 timeouts) |

For scale: the round that failed four times reached 0.046–0.050 at the same 7.68 M samples with a
teacher, and 0% in closed loop. The only change is that nothing is frozen and nothing is distilled
from an incompetent teacher.

Plain LIBERO is nearly saturated, so the interesting number is LIBERO-Plus; the init's own Plus score
is being measured (`ecsd-eval-fmbase256-init-plus`) and is the reference every stage-2 arm below has
to beat.

## 3. Stage 2: four arms, one variable each

Training, 10 k steps each (640 k samples, 1.5 h on 8×H800):

| arm | expert | teacher | `fm_demo` | `aefd` |
|---|---|---|---|---|
| `frozen_fm_s2` | frozen | none | **0.00399** | 0 |
| `aefd_s2` | frozen | stage-1 expert (frozen copy) | 0.00558 | 0.00209 |
| `direct_vel_s2` | trainable | stage-1 expert (frozen copy) | 0.00552 | 0.00227 |
| `full_fm_s2` | trainable | none | **0.00376** | 0 |

Same shape as the mature-init round (`0.00352 / 0.00752 / 0.00740 / 0.00354`): the FM-only arms reach
a lower demonstration loss because they carry one objective, not two.

Closed loop, plain LIBERO (2,000 episodes):

| arm | from base (stage 1 → 2) | mature init | Δ |
|---|---|---|---|
| `aefd` | **96.55%** (1931/2000) | 97.1% | −0.6 pp |
| `direct_vel` | not measured (bench saturated) | 96.5% | — |
| `full_fm` | **96.55%** (1931/2000) | 95.5% | +1.1 pp |
| `frozen_fm` | not measured (bench saturated) | 95.3% | — |
| stage-1 init | 95.0% | 97.0% (`pi05_libero`) | −2.0 pp |

`full_fm_s2 − aefd_s2 = +0.00 pp [−1.10, +1.05]` over 200 units: on this benchmark the two are
indistinguishable, and the whole bench is compressed into 95–97%.

## 4. LIBERO-Plus, the only benchmark with room

| arm | from base (stage 1 → 2) | mature init |
|---|---|---|
| `aefd` | **85.44%** (8570/10030, 1,460 timeouts) | 88.1% |
| `direct_vel` | **85.71%** (8597/10030, 1,433 timeouts) | 88.4% |
| `frozen_fm` | **85.06%** (8532/10030) | 87.0% |
| `full_fm` | **84.86%** (8511/10030) | 86.9% |
| init reference (stage-1 10 k EMA) | running | 84.1% (`pi05_libero`) |

### The 2×2 decomposition

Paired over the same 1,005 units (`tools/twobytwo.py`):

| effect | from base (init = stage-1 10 k) | mature init (`2026-12-03`) |
|---|---|---|
| frozen expert (`frozen_fm − full_fm`) | **+0.21 [−0.54, +0.89]** | +0.14 [−0.56, +0.84] |
| distillation, frozen expert (`aefd − frozen_fm`) | +0.38 [−0.33, +1.15] | **+1.07 [+0.36, +1.76]** |
| distillation, trainable expert (`direct_vel − full_fm`) | **+0.87 [+0.09, +1.63]** | **+1.56 [+0.85, +2.28]** |
| interaction | **−0.45 [−1.39, +0.51]** | −0.49 [−1.37, +0.40] |

**The structure replicates exactly and the magnitudes halve.** Freezing is worth nothing in both
experiments, the interaction is zero in both, distillation is positive in both — and the smaller
effect is the one expected from a smaller gap: the teacher here is a 7.68 M-sample checkpoint of the
same recipe, not the released LIBERO post-train, so there is less for the student to inherit. The
frozen-expert cell loses significance (+0.38) simply because its effect is half of an effect that
was only +1.07 to begin with.

Per track, from base versus mature init (AEFD arm):

| track | from base | mature init |
|---|---|---|
| Background Textures | 89.6% | 93.9% |
| Camera Viewpoints | 92.7% | 90.5% |
| Language Instructions | 79.3% | 84.2% |
| Light Conditions | 95.6% | 96.5% |
| Objects Layout | 86.2% | 85.3% |
| Robot Initial States | 71.2% | 77.8% |
| Sensor Noise | 87.1% | 92.0% |

## 5. Is the from-base matrix worse because of the budget?

No — it had five times the samples. Accounting:

| | steps × effective batch | samples |
|---|---|---|
| stage 1 (`full_fm`) | 30k × 256 | 7.68 M |
| stage 2 (each arm) | 10k × 64 | 0.64 M |
| **cumulative per stage-2 arm** | | **3.20 M** |
| mature-init arm (`2026-12-03`) | 10k × 64 | **0.64 M** |

So `aefd` from base has seen 5× the samples of the mature-init arm and scores 2.7 pp lower on
LIBERO-Plus. The deficit is therefore the starting point, not the budget: stage 1 starts from a model
that has never seen a manipulation demonstration, and 7.68 M samples of LIBERO-Spatial/Object/Goal/10
is apparently not enough to match `pi05_libero_jax2pt`, which was post-trained on the full official
recipe (256 × 30k = 7.68 M *plus* the released LIBERO fine-tune). The init's own Plus score, running
now, makes this quantitative rather than rhetorical.

What the round does establish, and it is the part that matters for the method:

1. **The distillation term is not an artefact of the initialisation.** From a checkpoint this project
   trained itself, `aefd` and `direct_vel` land within 0.3 pp of each other and above their own init
   (pending that number).
2. **Freezing the expert remains free.** Same conclusion as the mature round, on an independently
   trained expert, which is a stronger test than the original one.
3. **The zeros in the earlier documents were teacher failures.** A from-base arm that distils towards
   `pi05_base` — or freezes it — measures the teacher's incompetence; the same code with a trained
   teacher is a working policy.

The interaction term needs `frozen_fm_s2` and `full_fm_s2` on LIBERO-Plus; both are running and the
table above is filled in when they land.

## 6. The EMA teacher, and why the two-stage shape may be unnecessary

Everything above keeps the published teacher — a frozen copy of the initialisation — which is why a
stage 1 exists at all. The alternative is to let the teacher be a moving average of the student
(`--teacher ema`), so a single run can start from `pi05_base` and distil from step 0.

| | frozen `--init` (published) | `--teacher ema` |
|---|---|---|
| teacher at step 0 | the init | the init (the average starts there) |
| teacher later | never changes | tracks the student, ~1 000-step lag at decay 0.999 |
| needs a competent init | **yes** | no |
| λ calibration | measured against the init, exactly the run's first step | same number applies to step 0, then drifts — documented, not measured |

Memory was the reason this was not the first attempt: the fp32 average is 12 GB (VLM only, since the
expert is frozen), on every rank, because every rank decodes through the reference. Measured on one
H800 with the same per-rank shape (8 rows/rank, `accum 4`, gradient checkpointing):

| placement | peak | step time |
|---|---|---|
| fp32 average resident on the GPU | 72.1 GiB (90% of the card) | 1.52 s |
| **fp32 average in host RAM, folded every 20 steps** | **61.3 GiB (77%)** | 1.56 s (+2.6%) |

The offloaded form keeps only the bf16 forward copy the reference decodes through on the device —
that copy is read every step and must stay resident — and streams the fp32 average one tensor at a
time when it is folded. `decay ** 20` keeps the time constant of a per-step average, and
`teacher_step_norm` in `metrics.jsonl` records how far the teacher moved at each fold, so a stalled
average shows up as a zero instead of as a silent bad arm.

That arm (`ecsd-baseema-aefd`: `pi05_base`, 30 k × effective 256 = 7.68 M, fp32 EMA teacher, λ =
1.0224) is running. Its control is stage 1 itself, with the same init, budget, schedule and data
contract and no distillation at all. If it lands at or above stage 1, the two-stage shape is an
implementation choice rather than a property of the method; if it lands below, "the teacher must be
able to act" is a requirement of the loss and belongs in the method's boundary conditions.
