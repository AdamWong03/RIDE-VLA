# AEFD from the base checkpoint, all-perturbed contract, self-average teacher

**Arm:** `_baseema0` (`ecsd-baseema-aefd`). One run from `pi05_base_jax2pt`, every training row
perturbed, distillation reference = the student's own fp32 moving average. This is the method record:
the configuration, the objective, the teacher's storage, what the run emits, and how it is read.

## 1. Configuration

| knob | value |
|---|---|
| init | `pi05_base_jax2pt` (released base weights, no LIBERO fine-tune) |
| data | `pairs_v1`, six categories, 1,536 episodes |
| budget | 30,000 optimizer steps × effective batch 256 = **7.68 M samples** |
| microbatch | `--batch 64 --accum 4`, 8 rows/rank on 8 ranks, `--grad-checkpoint` |
| optimiser | flat `lr 5e-5`, warmup 10,000 |
| data contract | `--clean-fm-prob 0` (every row perturbed), `--online-aug-prob 0.6` |
| expert | frozen (`--freeze-expert`); the VLM is the only thing that trains |
| teacher | `--teacher ema`, decay 0.999, fp32, host RAM, folded every 20 steps |
| λ | from `runs/calib_aefd_baseema0` (measured at this init, batch shape and clean fraction) |
| eval EMA | the same object as the teacher average |

## 2. The objective

```python
student = net(observation(student_view(batch, clean=0), image_key=PERTURBED, augment=aug))
teacher = reference_net(observation(batch, image_key=CLEAN))          # inference_mode, no graph

L = ‖ v_student − u_t ‖²  +  λ · ‖ v_student[:7] − v_teacher[:7] ‖²
```

`x_t = t·ε + (1−t)·a` and `u_t = ε − a` are openpi's flow state and target, drawn once per row and
shared by both decodes, so the two velocity fields are compared at the same point of the same flow
and the difference is a difference of *function*, not of state.

- First term: the demonstration's flow-matching loss on all 32 channels, every row.
- Second term: squared difference on LIBERO's seven real control channels only — padding is not a
  robot decision and receives no target. No gradient enters the teacher (`detach` + `inference_mode`).
- `clean_fm_prob = 0`, so the `1/(1−p)` normalisation factor of the term is 1 and `λ` keeps its
  meaning: the share of VLM gradient norm that AEFD adds relative to `L_FM`.
- λ is measured, not assumed: 50-step calibration at the run's initialisation, batch shape and clean
  fraction, λ = 1/r₀ for a 50% share, guarded so a report from a different contract is refused
  (`clean_fm_prob`, `freeze_expert` and `teacher` must all match).

The teacher reads the clean view and the canonical instruction; the student reads the perturbed view
and the perturbed instruction. That asymmetry is the objective: the decisions taken under a perturbed
observation are pulled towards the ones taken under the nominal observation of the same state.

## 3. The teacher: an fp32 average that lives in host RAM

At decay 0.999 the average lags the student by ~1,000 steps, and at step 0 it *is* the init, so the
term starts from the init's own view gap rather than from zero.

The average is 12 GB in fp32 (VLM only: averaging a frozen expert would only burn bandwidth) and it
has to be reachable from every rank, because every rank decodes through the reference. Measured on
one H800 with the exact per-rank shape:

| placement | peak | step time |
|---|---|---|
| fp32 average resident on the GPU | 72.1 GiB (90% of 80) | 1.52 s |
| **fp32 average in host RAM, folded every 20 steps** | **61.3 GiB (77%)** | 1.56 s (+2.6%) |

Only the bf16 forward copy stays on the device — it is read every step, so it cannot be offloaded.
The average is folded `--teacher-ema-every 20` students at a time with `decay ** 20` (identical time
constant) and streamed one tensor at a time, so the transient is a single tensor rather than a second
model. fp16 would halve the shadow again and is available (`--teacher-ema-dtype fp16`), but bf16
cannot hold a 1e-3 update while fp32 needs no argument about it.

## 4. What the run emits

| artefact | purpose |
|---|---|
| `metrics.jsonl`: `fm_demo`, `aefd`, `teacher_step_norm`, `peak_gpu_gib` | `teacher_step_norm` is 0 for a stalled average; peak memory shows the offload holding |
| `final` (student) **and** `final_ema` (the teacher) | the teacher is the evaluation EMA, so one run yields both weight sets and both get scored |
| `step_10000` / `step_20000` (+ EMA) | a budget curve without a rerun |
| `aefd.json`: `teacher`, `clean_fm_prob`, `freeze_expert`, λ | a checkpoint can never be scored as another method |

Comparison arms, all measured under the same protocol: `full_fm_fmbase256aug6/final_ema` (same init
and data contract, λ = 0, i.e. no distillation term) at 96.5% plain LIBERO and 84.84% at its 10k
LIBERO-Plus point; `pi05_libero_jax2pt` itself at 97.0% / 84.1%.

Reading rule, fixed before the run: if `final_ema` reaches the `λ = 0` arm and `final ≤ final_ema`,
the single run is a working substitute for a two-stage shape; if `final < final_ema`, the teacher is
being dragged down and the next object is an anchored average `θ_T = α·θ_init + (1−α)·EMA(θ_S)`,
α ≈ 0.05; if both fall well below the `λ = 0` arm, the clean-row anchor is not optional at this
contract and the re-test is `clean_fm_prob 0.1`.

## 5. What this arm assumes

1. **The clean view is never trained directly.** No row shows the student a clean render, while every
   evaluation feeds clean renders; that behaviour is constrained only through weight sharing with the
   perturbed-view forward and through a teacher that is a copy of the same weights.
2. **The teacher's weights are shaped by the same rows.** A moving target can degrade in lockstep
   with the student; the ≈1,000-step lag and `L_FM` are the brakes.
3. **Agreement is reachable by ignoring the image.** The term is minimised by making the two views
   agree, and a moving teacher cannot push back with a fixed target; `L_FM` punishes the degenerate
   version, but `L_FM` itself is fitting demo actions to perturbed frames.

These are the reasons the arm is scored on closed loop rather than on the training loss.

## 6. Reproduce

```bash
# 1. λ for this contract
RUN_TAG=_baseema0 TEACHER=ema TEACHER_EMA_DEVICE=cpu TEACHER_EMA_EVERY=20 \
  BATCH=64 ACCUM=4 GRAD_CHECKPOINT=1 CLEAN_FM_PROB=0 ONLINE_AUG_PROB=0.6 \
  LR=5e-5 MIN_LR=5e-5 WARMUP=10000 \
  ECSD_INIT=/nfs/ofs-llm-ssd/models/openpi/pi05_base_jax2pt \
  bash scripts/train.sh calibrate aefd
# 2. the arm (7.68M samples, ~13 h on 8×H800)
RUN_TAG=_baseema0 TEACHER=ema TEACHER_EMA_DEVICE=cpu TEACHER_EMA_EVERY=20 \
  BATCH=64 ACCUM=4 GRAD_CHECKPOINT=1 CLEAN_FM_PROB=0 ONLINE_AUG_PROB=0.6 \
  LR=5e-5 MIN_LR=5e-5 WARMUP=10000 STEPS=30000 SAVE_EVERY=10000 \
  ECSD_INIT=/nfs/ofs-llm-ssd/models/openpi/pi05_base_jax2pt \
  bash scripts/train.sh aefd
# 3. closed loop (A100: H800 shared pods expose no EGL device)
bash scripts/cluster_eval.sh runs/aefd_baseema0/final_ema runs/eval_aefd_baseema0_ema --server-wait 900
```
