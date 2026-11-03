# ECSD-v2 (A): distil the visual contribution, not the hidden state

Status: **the A arm is trained (30k) and evaluated on LIBERO-plus: 86.39% pooled, -0.45
points against the hidden-state arm, McNemar p = 0.072 — inert, not a win.**
Record: [experiments/2026-11-03-libero-plus-pi05-ecsd-v2-visual-steps30000.md](experiments/2026-11-03-libero-plus-pi05-ecsd-v2-visual-steps30000.md).
The in-distribution LIBERO number for this arm is still unmeasured.

Reference config: `configs/libero_pi05_ecsd_v2_visual.yaml`
Probe: `RIDE_VLA/tests/check_pi05_visual_evidence.py` · `scripts/cluster_probe_pi05.sh`
Unit test: `RIDE_VLA/tests/test_visual_evidence.py`

## 1. The single change

The distillation target moves off the action expert's full hidden state and onto what the
**image tokens alone** contribute to the action rows, after that stream's `o_proj`:

```
E^l = W_o^{suffix}( A^l[..., -H:, :V] @ V^l[..., :V, :] )        (B, horizon, width)
```

`A` is the **actual joint softmax** over the full prefix+suffix sequence, `V = 512` the
number of visual columns (two 224 px views; derived from the tensors, never hard-coded),
`H = 8` the action horizon. Everything else in the recipe is frozen (§4).

## 2. Why the locus

Teacher and student share the real action chunk, the robot state, the flow noise and the
flow time. The only difference between them is the observation. The full hidden state
therefore carries a large common component, and what the loss measures is mostly *not*
the perturbation.

Measured on the real checkpoint, batch 4 of real LIBERO frames, mild appearance pair,
**identical weights in both branches** (so the only difference is the perturbed view):

| layer | visual contribution, `1-cos` | hidden state, `1-cos` | ratio |
|---|---|---|---|
| 16 | 2.13e-4 | 1.81e-5 | 11.8x |
| 17 | 7.06e-5 | 6.08e-6 | 11.6x |

The old loss (`1 - cos(H_S, H_T)`) reported **6.4e-4** at the end of the 30k baseline run
that scored 98.20% LIBERO / 86.84% LIBERO-plus. That is ~35x larger than the same-weight
hidden-state sensitivity, so during training the term was dominated by the **EMA
teacher/student weight gap**, not by robustness to the perturbation. Two consequences:
the objective did not describe what the method claims, and no amount of tuning its weight
could fix that, because the two components are not separable inside one cosine.

**Caveat, stated up front:** the action tokens give only **4% (layer 16) and 10%
(layer 17)** of their attention mass to those 512 visual columns, which are 76% of the
670-token joint sequence. The visual path is thin, so the ceiling of this mechanism may be
low. The closed-loop answer (§8) is that it is: the locus change moves nothing outside
noise.

## 3. Implementation invariants

Four properties make the exported tensor mean what it says; each has a test.

1. **The slice comes from the real softmax.** No re-normalised visual-only sub-softmax:
   that would report a contribution the model never computes.
2. **Recording never changes the forward.** `suffix_out`/`v_t` are bit-identical with
   recording on and off (measured relative error **0.0**, bf16 included).
3. **The exported tensor is the additive contribution.** `o_proj` is applied inside
   `forward_shared_gemma_layer`, so what leaves the layer is what enters the action
   expert's residual stream, not an intermediate no layer uses.
4. **The slice is aligned.** Splitting the action rows by token group and summing them
   must reproduce an independent reduction over all columns:
   `sum(parts) == full`, measured **2.2e-7 / 2.4e-7** relative (fp32) and 2.6e-3 (bf16,
   which is accumulation-order rounding, not a misaligned slice).

Two details that fall out of this model rather than of the plan:

* The decomposition is **3 groups**, not 4: with `discrete_state_input: true` the state is
  written into the prompt and the suffix is exactly the 8 action tokens
  (`S = 670 = 512 visual + 150 prompt + 8 action`).
* `o_proj` has no bias in this checkpoint (verified over all 813 tensors), so projecting
  the parts separately cannot double-count one.

Recording is opt-in per layer (`ecsd.evidence_source: visual_attention`, default
`hidden`). Only the two record layers pay for it, and they fall back to the **eager**
attention kernel even under `PI05_JOINT_ATTN=sdpa`, because SDPA exposes no weights; the
framework logs a warning when that happens, since it makes those two layers take a
different kernel than the other sixteen.

## 4. What is frozen (this is a single-variable experiment)

| knob | value | note |
|---|---|---|
| loss | cosine, `distill_weight 0.5`, warmup 1000 | unchanged from the 30k baseline |
| EMA | 0.99 → 0.9995, ramp 5000 | unchanged |
| perturbations | same sampler, same category/severity probabilities | unchanged |
| paraphrase bank | unchanged (the legacy, unverified bank) | see caveat in §7 |
| data mix, schedule, LRs, batch, steps | unchanged | 8 x 4, 30k, 0.96M samples |

So a delta against the existing checkpoint is attributable to the locus and to nothing
else.

## 5. Diagnostics the old recipe did not have

Cosine is scale invariant: a student can satisfy it by **attending to the images less**,
and with only `distill_loss` logged there was no way to see that. The ecsd forward now
also logs, on the visual locus only, without touching any loss:

`visual_mass_student`, `visual_mass_teacher`, `visual_mass_ratio`,
`evidence_norm_student`, `evidence_norm_teacher`

Measured over the A run (batch means per step bucket):

| | 0–2k | 6–12k | 18–24k | 24–30k |
|---|---|---|---|---|
| `distill_loss` (1-cos) | 1.66e-2 | 3.34e-3 | 1.79e-3 | **8.4e-4** |
| `visual_mass_ratio` (S/T) | 1.151 | 1.111 | 1.109 | 1.081 |
| `evidence_norm` S / T | 29.3 / 25.1 | 30.1 / 27.6 | 25.7 / 23.1 | 27.7 / 25.6 |

Reading: the target started an order of magnitude further away than in the baseline
(1.66e-2 vs 1.8e-3) and converged 20x instead of 3x, i.e. the new locus was actively
fitted. The mass and norm are flat within 7-8% and the student consistently carries 8-11%
*more* visual drive than the clean-view teacher, which is the expected direction for a
harder view. **No collapse.** The baseline run's `distill_loss` went 1.8e-3 → 6.4e-4 over
the same budget; the two losses are not comparable in value, only in trend.

`distill_gate_rate` was renamed `distill_ramp`: it always logged the warmup coefficient
and the old name read as a per-sample gate rate.

## 6. Why not the relative-magnitude MSE (B) — yet

The B arm replaces the cosine with a teacher-normalised MSE, `||E_S - E_T||^2 / ||E_T||^2`,
which is the right way to also constrain magnitude (with `r = |E_S|/|E_T|` and `c = cos` it
equals `r^2 + 1 - 2rc = (r-1)^2 + 2r(1-c)`, so shrinking to zero costs 1 and direction is
weighted by `r`). Two reasons it is not in the first run:

**(a) Its weight cannot be carried over.** Measured on the same batch (probe, bf16,
batch 4), the gradient norm ratio and the weight that puts the term at 10% of the
flow-matching gradient:

| calibrated on | `|g_VE| / |g_FM|` | `distill_weight = 0.1 * G_FM / G_VE` |
|---|---|---|
| last two layers, all attention (`9.4M`) | 4.13e-1 | **0.24** |
| last two layers, `o_proj` only (`4.2M`) | 7.60e-2 | 1.32 |
| `action_in/out_proj` (`66k`) | 7.85e-4 | 127 |

The spread across `theta*` is 525x, so "the right lambda" is meaningless without naming
the parameter set. Two consequences: the B proposal's `lambda = 0.01` is **0.41% of the FM
gradient** on the strongest visual path (a no-op, indistinguishable from plain FM +
augmentation), while the shipped `0.5` is **20.7%** — a defensible operating point. And
switching loss shapes invalidates the calibration anyway, because the loss magnitude moves
from ~1.4e-4 to O(1).

**(b) One variable at a time.** Locus + loss shape in one run gives two mechanisms and no
attribution.

The decision is pre-registered, and the A run's logs already answer part of it:

| what the A run showed | reading | next |
|---|---|---|
| `visual_mass_ratio` and norms flat, LIBERO-plus camera/init improve | the locus is the win | keep A, B becomes an increment |
| flat, no improvement | the locus is inert in this perturbation regime | B (same direction) will not fix it |
| mass ratio or norms fall while `distill_loss` stays low | collapse: the student buys the cosine by looking at the images less | run B, with lambda re-derived by the probe |

The measured trend is the first or second row, not the third, so B is deferred rather than
rejected. **The closed-loop result picks the second row**: `visual_mass_ratio` went
0.976 -> 1.084 over the run (median 1.101, no collapse) while LIBERO-plus came out at
86.39% vs 86.84% for the hidden-state arm (-0.45 points, McNemar p = 0.072 over the same
10030 tasks), with the two categories the locus was meant to buy — camera viewpoints and
robot initial states — the two that moved down by ~1 point (neither significant). So the
locus is **inert in this perturbation regime**, and B is the next attempt at the same
ceiling rather than an increment on top of a win.

## 7. Running it

```bash
# A: 8 GPUs, 30k steps, ~5.2 h (measured 0.63 s/step on the baseline run)
bash scripts/cluster_train_pi05.sh --config configs/libero_pi05_ecsd_v2_visual.yaml
NUM_GPUS=8 CONFIG=configs/libero_pi05_ecsd_v2_visual.yaml bash scripts/train_pi05_ecsd.sh

# reproduce the probe numbers (1 GPU, minutes): transparency, identity, signal, lambda
bash scripts/cluster_probe_pi05.sh                     # real init + real data
bash scripts/cluster_probe_pi05.sh --perturb sensor --severity moderate
bash scripts/cluster_probe_pi05.sh --perturb mixed     # the shipped training mix

# evaluation of the trained arm (what was actually run for the A record: 4 GPUs, 12.2 h)
bash scripts/eval_libero_plus.sh --gpus 4 --shards 6               # 10030 tasks
bash scripts/eval_libero.sh --gpus 8 --shards 5 --trials 50        # 2000 episodes, ~20 min
```

`scripts/train_pi05_ecsd.sh` honours `$CONFIG` and `scripts/cluster_train_pi05.sh` takes
`--config`; the run id defaults to the yaml's own `run_id`, so the two cannot disagree.
`--single-model` on the probe drops the EMA teacher (one 3.3B policy, ~7 GiB bf16), which
with the loaded checkpoint is exactly the step-0 configuration.

## 8. Known caveats

* **The closed-loop result exists and is a null result.** LIBERO-plus 86.39% pooled
  (8665/10030) against 86.84% for the hidden-state arm at the same step budget: -0.45
  points, McNemar p = 0.072, largest per-category move 1.6 points. The one cell that is
  not noise-shaped is spatial/language (-4.6 points, 18 baseline-only wins and 0 v2-only
  wins), concentrated on two task families. See the record for the per-suite and paired
  tables.
* **LIBERO (in-distribution) is still unmeasured for this arm**, so "does the locus change
  cost anything on the data it was trained on" is open; the baseline's 98.20% is quoted
  only as a target.
* **The language branch is still inert.** The shipped paraphrase bank is the legacy,
  unverified one, so `language` and `combined` samples fall back to the original text
  (`fallback/no_verified_paraphrase` = 54,071 of 120,000 samples in the A run, 53,645 in
  the baseline). Language robustness is therefore untested by both arms, and the -4.5
  point LIBERO-plus language delta of the baseline is not addressed here.
* **Comparison targets, from the baseline checkpoint at the same step budget:**
  LIBERO 98.20%; LIBERO-plus 86.84% pooled, with camera viewpoints 70.8% and robot
  initial states 81.1% as the two weakest categories. The A arm's row is 86.39% pooled,
  camera viewpoints 69.7%, robot initial states 79.5% — the two "weakest categories" got
  slightly weaker, not better.
