# AEFD against its paired-FM control, 8×A100, both benchmarks, and the reference re-scored

Two arms, identical in everything except one flag: `--aefd-calibration`
(effective weight **0.23527** on the seven physical action channels) against `--aefd-weight 0`.
Same initialisation (`pi05_base_jax2pt`), same statistics, same data, same 30,000 steps, same
schedule, same EMA, same clean-FM mix, same `discrete_state` contract.

This is the first pair trained on the **rebuilt** offline cache (six perturbation categories,
`workspace_offset[2]` look-at heights, terminal action chunks padded instead of dropped) and the
first evaluated together with the released pi0.5 checkpoint **re-scored under the same
EGL-guarded protocol**, so every number below shares one client, one seed and one step budget.

## Configuration

| field | value |
|---|---|
| init | `pi05_base_jax2pt` (released `pi05_base`, orbax → PyTorch, 812 tensors, 7.23 GB) |
| model | π0.5, action_dim 32, action_horizon **10**, max_token_len 200 |
| state prompt | **off** (`discrete_state: false`, OpenPI's own `pi05_libero` entry) |
| data | `pairs_v1`: 1,536 episodes / **244,787 states** × 4 variants, all six categories |
| variant mix drawn | camera .534, sensor .127, lighting .121, background .100, appearance .062, combined .056 |
| statistics | `pi05_libero_gs/.../libero/norm_stats.json`, sha256 `b3a44bb2…c960bd84` |
| schedule | 30,000 steps, global batch 64, AdamW β(0.9, 0.95), ε 1e-8, wd 1e-10, clip 1.0 |
| lr | 5e-5 flat (warmup 10,000, cosine floor = peak) |
| optimizer | FP32 master weights + FP32 moments, ZeRO-1 sharded across 8 ranks, FP32 L2 clip |
| clean-FM anchor | `--clean-fm-prob 0.2`, stratified per microbatch (measured mean 0.193) |
| EMA (teacher) | 0.99 → 0.9995 over 5,000 steps; **evaluation uses `final_ema`** |
| AEFD λ | 0.23527, 50-step 7-channel gradient-share calibration at a 15% target |
| saves | final only (`--save-every 0`): `final` + `final_ema`, 7.8 GB each |
| journal | `runs/fm`, `runs/aefd` (not in git) |

Gate C on this cache: `demo_grad_norm 0.6814`, `aefd_grad_norm 0.5111`,
`aefd_per_demo 0.7501`, `aefd_channels 7`, `clean_fm_prob 0.2`, λ **0.23527**
(`runs/calib/grad_share.json`). The old, deleted calibration carried λ 0.1764 from a
3-category cache; the six-category cache moves it by 33%.

Training terminal values, mean of the last five records of `metrics.jsonl`:

| arm | `fm_demo` | `aefd` | `grad_norm` | s/step |
|---|---|---|---|---|
| `fm` (λ=0) | **0.00949** | — (not computed) | 0.0523 | 1.12 |
| `aefd` (λ=0.23527) | 0.00972 | 0.00775 | 0.0624 | 1.52 |

The AEFD arm's flow-matching loss is 2.4% *higher* than the control's — within run-to-run noise
on this metric, and unlike the pre-fix pair it is no longer lower, so nothing here suggests the
distillation term improves demonstration fit either.

## Protocol

Both benchmarks, one trial per instance, `env.seed(7)` before every reset, runtime EGL
`make_current()` guard (`egl_context_guard: true` in every `protocol.json`),
`--flow-steps 10 --replan-steps 5`, ten settle steps, rotation then `resize_with_pad 224`, chunk
length and state contract from each checkpoint's own `aefd.json`. The three `protocol.json`
records differ only in checkpoint identity, weights bytes, mtime and the statistics digest.

* **LIBERO-plus**: 10,030 instances over four suites, the benchmark's own
  `task_classification.json` tracks, per-suite step budgets 220/280/300/520.
* **plain LIBERO** (anchor): 2,000 instances, fifty start states per task, the published per-suite
  budgets.

Deltas and intervals are a **paired bootstrap over evaluation cells** (a cell is one
`suite/from<start>_<count>` unit, the unit the results are written in), 4,000 resamples. The two
runs of a comparison always share the same unit names and instance counts.

## LIBERO-plus

| track | ref (pi0.5) | `fm` (λ=0) | `aefd` (λ=.235) | fm−ref | aefd−ref | aefd−fm [95% CI] |
|---|---|---|---|---|---|---|
| Camera Viewpoints | 71.6% | **91.1%** | **91.9%** | +19.4 | +20.3 | +0.81 [−0.88, +2.51] |
| Robot Initial States | 74.9% | 78.3% | 76.5% | +3.4 | +1.5 | −1.87 [−4.04, +0.26] |
| Background Textures | 96.3% | 93.9% | 93.7% | −2.4 | −2.6 | −0.19 [−2.05, +1.69] |
| Light Conditions | 96.6% | 95.2% | 95.3% | −1.4 | −1.3 | +0.09 [−1.91, +2.01] |
| Sensor Noise | 85.8% | 92.9% | 91.7% | +7.1 | +5.9 | −1.25 [−2.83, +0.38] |
| Objects Layout | 86.0% | 85.4% | 85.3% | −0.6 | −0.7 | −0.13 [−1.79, +1.47] |
| Language Instructions | 84.7% | 82.1% | 80.7% | −2.6 | −4.0 | −1.43 [−3.37, +0.46] |
| **ALL** (n=10,030) | **84.1%** | **87.9%** | **87.3%** | **+3.86 [+2.81, +4.91]** | **+3.25 [+2.14, +4.33]** | **−0.61 [−1.31, +0.09]** |

## plain LIBERO

| suite | ref | `fm` | `aefd` | aefd−fm [95% CI] |
|---|---|---|---|---|
| libero_spatial | 99.0% | 98.8% | 97.8% | −1.00 [−3.00, +0.80] |
| libero_object | 99.2% | 97.8% | 96.2% | −1.60 [−4.20, +0.80] |
| libero_goal | 98.0% | 97.8% | 97.8% | ±0.00 [−1.60, +1.60] |
| libero_10 | 92.0% | 93.8% | 91.6% | −2.20 [−5.20, +0.60] |
| **ALL** (n=2,000) | **97.0%** | **97.0%** | **95.8%** | **−1.20 [−2.35, −0.05]** |

## What this says

**The paired same-state data is worth about four points on LIBERO-plus, and the distillation
term is worth nothing measurable.** Both arms beat the released checkpoint
(fm +3.86 [+2.81, +4.91], aefd +3.25 [+2.14, +4.33]) and the entire gain sits on the two tracks
the cache actually perturbs most: Camera Viewpoints +19/+20 and Sensor Noise +6/+7. That is the
*objective* of the cache, not of AEFD — the two arms share it.

Against each other, AEFD is **−0.61 pt [−1.31, +0.09] on LIBERO-plus** (CI includes zero) and
**−1.20 pt [−2.35, −0.05] on plain LIBERO** (marginal). No track shows a significant AEFD gain;
the point estimates are negative on four of seven LIBERO-plus tracks and on three of four plain
LIBERO suites. The honest reading is **no evidence of improvement**, with a point estimate that
leans slightly negative. It is not evidence that AEFD *hurts*: with a single seed per arm, a
−1.2 pt difference on 2,000 instances is inside the range a seed change alone can produce, and
that is the measurement this experiment does not have.

Two caveats that bound the conclusion:

* **One seed per arm.** Nothing here estimates run-to-run variance. The paired bootstrap above
  measures sampling noise over instances within these two runs, not over training runs.
* **The anchor moved.** Plain LIBERO reads 97.0% for the reference, so the 2,000-instance bench is
  close to its ceiling and its 2-point differences are small-count events; LIBERO-plus is where
  the signal is, and there the two arms are indistinguishable.

## Operational notes

The first two attempts at this pair died after 6-7 hours: the
filesystem stalled while rank 0 wrote a 7.2 GB checkpoint, ranks 1..7 sat at the barrier, and the
600 s NCCL watchdog aborted every rank (`Watchdog caught collective operation timeout …
ALLREDUCE … NumelIn=75016224`). Recovered state: `step_20000` written but `step_20000_ema` not,
and a half-written `.tmp_step_15000`. Two changes came out of it: `--save-every` now defaults to
**0** (final only, no mid-run 14 GB write), and `setup_distributed` asks for a **30-minute**
collective timeout. The runs reported here completed clean with that policy.

## Artifacts

| path | contents |
|---|---|
| `runs/fm`, `runs/aefd` | `args.json`, `metrics.jsonl`, `final`, `final_ema` (7.8 GB each) |
| `runs/calib/grad_share.json` | Gate C report (λ, 7 channels, `clean_fm_prob`) |
| `runs/eval_ref` | released `pi05_libero_jax2pt`, 1,005 + 200 units |
| `runs/eval_fm_ema`, `runs/eval_aefd_ema` | the two arms, same unit names |

## Follow-up

First-principles diagnosis of why AEFD failed to beat `fm` (96.4% EMA-lag hijacking of the distillation loss, unadapted `pi05_base` teacher, flat LR / calibration drift, and disabled online photometric augmentation) plus held-out micro-ablation results and the Stage-2 improvement plan are recorded in [2026-12-02-aefd-diagnosis-and-improvement-plan.md](2026-12-02-aefd-diagnosis-and-improvement-plan.md).
