# AEFD against its paired-FM control, 1.92M samples, both benchmarks

Two arms, identical in everything except one flag: `--aefd-calibration`
(effective weight **0.16244** on the seven physical action channels) against `--aefd-weight 0`.
Same initialisation (`pi05_base_jax2pt`, converted from the released orbax `pi05_base`), same
statistics, same data (`pairs_v1`, 1,536 episodes / 230,963 states × 4 render variants), same
30,000 steps, same schedule, same EMA, same discrete-state contract.

This is the first pair trained under the aligned recipe of `docs/ECSD.md` §4.1.3 — global 64 ×
30,000 = **1.92M samples** rather than the entry's 7.68M — and the first pair evaluated with the
input contract the trainer actually fed (see "The contract defect" below).

## Configuration

| field | value |
|---|---|
| init | `pi05_base_jax2pt` (released `pi05_base`, orbax → PyTorch, 812 tensors) |
| model | π0.5, action_dim 32, action_horizon **10**, max_token_len 200 |
| state prompt | **on**: `Task: …; State: <8 numbers>;` (the only proprioception path π0.5 has) |
| data | `pairs_v1`: per state one clean render + one perturbed render (camera / lighting / background) |
| statistics | `pi05_libero_gs/.../libero/norm_stats.json`, sha256 `b3a44bb2…c960bd84` |
| schedule | 30,000 steps, global batch 64, AdamW β(0.9, 0.95), ε 1e-8, wd 1e-10, clip 1.0 |
| lr | 5e-5 flat (warmup 10,000, cosine floor = peak) |
| EMA (teacher) | 0.99 → 0.9995 over 5,000 steps; **evaluation uses the raw student weights** |
| AEFD λ | 0.16244, from a 50-step 7-channel gradient-share calibration at a 15% target |
| journal | `runs/fm8`, `runs/aefd8` (not in git; 7 GB per checkpoint) |

Training terminal values, from `metrics.jsonl`:

| arm | `fm_demo` | `aefd` | `grad_norm` | s/step |
|---|---|---|---|---|
| `fm8` (λ=0) | 0.01184 | — | 0.1303 | 1.42 |
| `aefd8` (λ=0.16244) | **0.01071** | 0.00852 | 0.1411 | 1.44 |

The AEFD arm's flow-matching loss is *lower* than the control's, so the distillation term is not
paid for out of demonstration fit.

## Protocol

Both benchmarks, one trial per instance, seed 7, `--flow-steps 10 --replan-steps 5`, ten settle
steps, rotation then `resize_with_pad 224`, chunk length from each checkpoint's own `aefd.json`.

* **LIBERO-plus**: 10,030 instances over four suites, the benchmark's own
  `task_classification.json` tracks, per-suite step budgets 220/280/300/520.
* **plain LIBERO** (anchor): 2,000 instances, fifty start states per task, the published per-suite
  budgets.

Deltas and intervals below are a **paired bootstrap over evaluation cells** (a cell is one
`suite/start/count=10` group, the unit the results are written in), 4,000 resamples.

## LIBERO-plus

| track | `fm8` (λ=0) | `aefd8` (λ=0.16244) | Δ |
|---|---|---|---|
| Background Textures | 83.7% | 86.2% | +2.4 |
| Camera Viewpoints | 35.6% | **42.8%** | **+7.2** |
| Language Instructions | 70.1% | 71.4% | +1.2 |
| Light Conditions | 86.3% | 88.0% | +1.8 |
| Objects Layout | 57.8% | 59.0% | +1.1 |
| Robot Initial States | 48.8% | 50.8% | +2.0 |
| Sensor Noise | 32.7% | **39.1%** | **+6.4** |
| **total** | **56.8%** | **60.1%** | **+3.30**  (95% CI +2.21 … +4.38) |

Ten thousand and thirty instances per arm. All seven tracks move in the same direction; the two
that move most are the two that corrupt the observation pixel-wise rather than changing what is in
front of the camera — the direction the objective predicts, since the teacher is asked to keep its
action decision when only the observation changes.

## plain LIBERO

| suite | `fm8` | `aefd8` | Δ |
|---|---|---|---|
| `libero_spatial` | 97.2% | 97.8% | +0.6 |
| `libero_object` | 93.2% | 96.2% | +3.0 |
| `libero_goal` | 89.6% | 87.6% | −2.0 |
| `libero_10` | 77.4% | 83.0% | +5.6 |
| **total** | **89.3%** | **91.2%** | **+1.80**  (95% CI −0.05 … +3.70) |

Two thousand instances per arm. The interval includes zero: **the in-distribution gain of this
pair is not established**, only the perturbation gain is.

## The anchor, and what it says about the harness

The released LIBERO checkpoint (`pi05_libero`) on the same client and protocol:

| | this client | published | Δ |
|---|---|---|---|
| plain LIBERO, 2,000 instances | 96.5% | 96.85% | −0.35 |
| LIBERO-plus, 10,030 instances | 80.1% | 85.7% | −5.6 |

Plain LIBERO reproduces (per-suite 99.4 / 98.0 / 97.4 / 91.4 against 98.8 / 98.2 / 98.0 / 92.4), so
the client, the PyTorch port and the simulator are not where a score goes wrong.

LIBERO-plus reproduces to 5.6 points overall, but **six of seven tracks sit within 4.7 points**
(Background 94.5 vs 94.6, Language 84.9 vs 85.6, Light 95.4 vs 96.9, Camera 71.2 vs 75.4,
Robot 72.8 vs 77.5, Sensor 85.6 vs 89.7) while **Objects Layout reads 64.3% against 85.7%**
(−21.4). That single track carries 3.3 of the 5.6 total gap by instance weight. The earlier
suspicion recorded in `2026-11-19` — that the `_level`/`_moved` variants restore the wrong object
layout — is still unverified, and until it is, Layout is the one column whose *absolute* value this
harness cannot be trusted for. The arms compared here are all measured through the same client, so
the paired deltas are unaffected.

## The contract defect, and why both arms are state-in-prompt

The two arms above were trained while `ecsd/train.py` built its data pipeline without a
`discrete_state` argument, so `Inputs` took its class default (**on**) and the tokenizer wrote
`State: <8 numbers>;` into every prompt — while the model config followed OpenPI's `pi05_libero`
entry (**off**) and `aefd.json` recorded that off value. Evaluation obeys the record, so the first
evaluation of `fm8` fed prompts *without* the state line and scored 19.6% on LIBERO-plus; the same
weights scored 56.8% once the record was corrected. For π0.5 the prompt is the only proprioception
path (`embed_suffix` projects `state` only when `not pi05`), so this was a train/eval input
mismatch, not a model difference.

Commit `347c859` makes the choice one contract: `--discrete-state/--no-discrete-state` (default:
follow the entry) drives both the config and the data pipeline, and `aefd.json` records the value
the pipeline actually used. The two checkpoints here predate that flag; their `aefd.json` carries
`discrete_state: true` with a `discrete_state_correction` note, which is the contract they were
trained on.

## What this supports, and what it does not

Supported: under this recipe, on 10,030 LIBERO-plus instances, adding the calibrated AEFD term to
the paired-FM control improves every perturbation track, pooled +3.3 points (CI +2.2 … +4.4), with
the largest gains on the observation-corruption tracks.

Not supported by this record:

* **No statement about the official budget.** Both arms saw 1.92M samples, a quarter of
  `pi05_libero`'s 7.68M, and both are ~7 points below the released checkpoint in distribution
  (89.3 / 91.2 vs 96.5). The comparison to the published table is a comparison of *controls*, not
  of absolute quality.
* **No in-distribution claim** (CI includes zero at 2,000 instances).
* **No seed variance.** One seed per arm; the intervals above cover sampling noise over instances,
  not over training runs.
* **No EMA-shadow number.** Evaluated weights are the raw student; OpenPI evaluates a
  `ema_decay=0.999` shadow, so these numbers are not the same object as a published one.
* **No shuffled-pair control.** Pairing is fixed by construction; whether the gain comes from
  same-state pairing or from seeing two views at all is not separated here.
* Runs at 7.68M samples (global 128 × 2 accumulated micro-batches × 30,000 steps) are in flight and
  are not part of this record.

## Reproduce

```bash
bash scripts/train.sh fm8   fm                                 # control
bash scripts/train.sh aefd8 aefd --aefd-calibration runs/calib8/grad_share.json
python -m ecsd.eval.cluster --ckpt runs/fm8/final   --bench both
python -m ecsd.eval.cluster --ckpt runs/aefd8/final --bench both
```
