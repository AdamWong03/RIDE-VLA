# AEFD implementation and experiment contract

## 1. Objective

At the same physical state, the teacher sees the clean observation and the student
sees a re-rendered or sensor-perturbed observation. Both use the same noisy action
`x_t` and flow time `t`:

```
v_S     = D_S(z_S, x_t, t)
v_T     = D_T(z_T, x_t, t)
v_cross = D_T(z_S, x_t, t)
L       = mean_32((v_S - (noise - actions))²)
        + lambda * mean_7((v_cross - stop_gradient(v_T))²)
```

The FM term retains OpenPI's 32-channel objective. AEFD averages only the first
seven physical action channels over the full horizon. The remaining 25 channels
are logged as `aefd_padding_mse`, detached from the objective.

`z_S` is the per-layer prefix stack, not a single final hidden vector.
`ecsd/flow.py` constructs the teacher's per-layer prefix K/V cache from that stack
using the teacher's norm/projections/rotary positions. Gradients pass through the
frozen teacher expert to the student's prefix. Teacher parameters are frozen.
Both teacher reference and cross decode use the cached path, avoiding a joint-vs-cache
rounding difference inside the distillation loss.

This asks whether a representation change affects the teacher's action prediction.
It does not by itself prove better supervision than direct velocity consistency.
The EMA teacher uses FP32 shadow parameters and BF16 forward parameters.

## 2. Perturbations

`ecsd/data/render_cache.py` builds observation pairs at the same recorded simulator
state. `ecsd/data/pairs.py` defines camera, lighting, background and sensor variants.
No new physical-state trajectories are introduced by this objective. Training reads
the cache without running MuJoCo. Both images use the same orientation and resize.

## 3. Results and provenance

- [Previous experiments](experiments/prior-work.md): paired-flow consistency,
  re-render checks and a **separate** teacher-action distribution audit.
- [First AEFD run](experiments/2026-11-19-libero-plus-aefd-steps30000.md): 30k arms
  exist, with partial evaluations. They predate the raw-state/7-channel/calibration
  corrections. Their unequal evaluated subsets and unresolved reference gap do not
  establish a valid null result for corrected AEFD.
- The 112-instance coverage result (80.4% without state prompt, 84.8% with it) is a
  small, ordered subset. It is not the full 10,030-instance LIBERO-plus benchmark.

No corrected training run or corrected full benchmark result is claimed here.

## 4. Training configuration

`python -m ecsd.train --help` is the authoritative list of run options. Defaults:
8-action horizon, 32 internal action channels, discrete state prompt, and a lambda
taken from a calibration report rather than from a constant. Distillation is
measured on LIBERO's seven physical control channels only; the padding channels
carry no robot decision and receive FM supervision alone. Because both sides of the
distillation are zero on those channels, a 32-wide mean square is exactly
`7/32` of the intended objective, so a lambda quoted for the wide form is 4.6x too
small once the padding is excluded -- the reason `--aefd-calibration` refuses a
report whose `aefd_channels` is not 7.

The calibration in use (`runs/calib7/grad_share.json`, 50 steps, 15% target) reads
`aefd_per_demo = 1.0006`, i.e. the two gradients have almost identical norms under
the corrected state contract, so the weight that puts AEFD at 15% of the gradient is
**0.1764**. Warmup 1,000 steps, EMA 0.99 to 0.9995 over 5,000 steps. The CLI takes the
training budget and global batch explicitly. The paired-FM control uses exactly
the same pipeline with `--aefd-weight 0`.

The previous 8x A100 30k runs reported about 0.93 s/step; that is a historical
measurement, not a timing claim for this revision. Full-model cross-decode checks
must be repeated on the actual checkpoint and runtime used for the next run.

## 5. Active repository

| Path | Role |
|---|---|
| `ecsd/data/` | statistics, alignment, same-state rendering, cache and paired loader |
| `ecsd/model.py` | OpenPI model loading and common training/evaluation inputs |
| `ecsd/flow.py` | prefix stack, cross decode and inference sampling |
| `ecsd/train.py` | native FM, 7-channel AEFD, FP32 EMA and calibration |
| `ecsd/eval/` | LIBERO-plus client and resumable work queue |
| `tools/check_cross_expert.py` | real-checkpoint numerical and gradient checks |
| `tools/check_render.py`, `tools/verify_state_alignment.py` | data checks |
| `tests/` | regression and numerical checks |
| `docs/experiments/` | results with protocol caveats |

Removed from the active tree: old teacher-action sampling/filter audit, its tests,
and the unused generated-state substitution sampler. Their source is preserved in
Git history at `62618b1`; they are not part of the AEFD objective.

## 6. Input and output contract

| Batch field | Shape | Meaning |
|---|---|---|
| `images_clean`, `images_perturbed` | B,2,3,224,224 | uint8, rotated 180 degrees and resize-padded |
| `state` | B,8 | **raw** end-effector position, axis-angle and two finger positions |
| `actions` | B,H,7 | all seven channels q99-normalised, including signed gripper |
| `prompt` | B strings | task instruction |

Training: cache raw state → PairedDataset raw state → Inputs quantile normalisation
once → eight discretised state values in the prompt.

Evaluation: environment raw state → policy_batch → the same Inputs operation →
the same prompt format. The separate observation state tensor is padded to 32;
the prompt currently contains eight physical state values, not 32 padded values.

The trainer compares the state/action q01/q99 values in `--dataset-stats` against
`--norm-stats` before model loading. A mismatch fails. The latter statistics are
saved with the checkpoint and loaded by evaluation. Inputs scales uint8 images to
[-1, 1] once; action labels are only padded to 32, not normalised a second time.

`aefd.json` records the actual weight, seven-channel objective and input contract.
Evaluation reads its state-prompt flag, horizon and token limit and rejects a
conflicting override. Bare external checkpoints need explicitly chosen settings;
the fallback remains state prompt on, horizon 8, token limit 200, which differs
from the official `pi05_libero` configuration and must not be called identical.

## 7. Evaluation protocol and unresolved baseline

The client uses one trial per instance; full counts are Spatial 2402, Object 2518,
Goal 2591 and Long 2519. Rendering is 256 pixels, policy input 224 pixels, seed 7,
10 settle steps, and **one step budget for every suite: 1,000 actions**, which is the
scale of the simulator's own horizon rather than the per-suite caps openpi's client
uses for standard LIBERO. Those caps (220/280/300/520) were measured to bind: on
`libero_goal`, holding the checkpoint, the instances and the seed fixed, a 300-action
cap scores 66.4% with 34% of all failures ending *at* the cap, and a 750-action cap
scores 86.7%. A failure that ends at the cap is not a wrong action, so the client now
records `timeout_count` per track and builds each environment with
`horizon = budget + settle steps`, so the environment's clock and the episode's
cannot disagree (they did, and `env.step` raised `executing action in terminated
episode` instead of returning `done`). Physics is pinned to robosuite
1.4.0 and MuJoCo 2.3.7. Euler steps and executed actions are explicit settings:
`--flow-steps 10 --replan-steps 5` executes five actions from each eight-action chunk;
`--replan-steps 0` executes the full chunk.

A run writes `protocol.json` with checkpoint identity, statistics digest, model input
settings, suite selection and execution settings. It refuses to reuse a results queue
with different settings. `--per-track 4` is coverage only (112 instances).

The first AEFD record reports a large reference-model gap on the full sweep. Two
candidate causes have since been tested and neither survived:

* scene and init-state mapping. Instances of the object-layout family resolve to their
  own per-instance state file (`init_files/libero_newobj/<suite>/<instance>.pruned_init`,
  one per instance, `benchmark/__init__.py:226`) and that state agrees with the
  environment's own reset to 0.03, so the client is not overwriting a layout with the
  base one. Applying a *different* instance's state does erase the layout, which is what
  a wrong index would look like -- the index is right.
* initial robot pose. The state is applied with the robot joints taken from the
  environment after reset, which is what the variant robot classes require.

The step budget above is the measured cause of the gap and the only protocol change
adopted here. The reference gap is still open until the reference is re-scored under
this budget; until then no arm-to-published comparison is quoted.
A valid comparison needs the same checkpoint, statistics, tasks and execution settings,
and a complete reference run. Partial rates on different subsets are not paired evidence.

### 7.1 Process topology, and why the client was replaced

The first client stepped a lockstep pool of environments inside one process per
card. It batches the policy call, which is all the pool was ever for, but it still
advances one environment at a time on one core: a unit of ten instances took 96 s,
of which about 38 s was MuJoCo and rendering, and throughput was
**376 instances/hour overall and 140/hour late in a run**. A node has 96 cores and
eight cards, so the simulator rather than the model was the constraint, and it was
pinned to a single core per card.

`ecsd/eval/cluster.py` separates the two roles. One **server** process per card holds
the model and runs one forward for whatever requests have arrived; one or more
**shard** processes per card each own a single environment, import no torch, and ask
the server for a chunk every `replan_steps` actions. Requests travel over an `AF_UNIX`
socket as pickled `(images, state, prompt)` tuples. The server waits
`BATCH_WINDOW_S = 50 ms` for company before a forward, which is the setting that
decides whether the card sees batches or a queue of single queries.

Two measured regressions are worth recording because both were silently slow rather
than wrong, and both were diagnosed from the server's own `mean batch` line rather
than from wall clock:

| setting | mean batch | throughput |
| a 10 ms window | 1.00 | 171 instances/hour |
| phase child inheriting `--gpus 1 --shards 1` | 1.00 | 181 instances/hour |
| 50 ms window, fan-out preserved | 3.1-3.5 | **2984-3347 instances/hour** |

64 shards on 8 cards therefore finish a 10,030-instance sweep in about 3 hours per
arm. The protocol is untouched by the topology: the queue, the per-instance
environment, the settle steps, the budget and the model settings are the same, so a
results directory written by either client is resumable by the other.

### 7.2 One submission, both benchmarks

`--bench both` runs LIBERO-plus and then plain LIBERO, all cards in each phase. The
two are separate checkouts with separate `libero` packages and each needs its own
`LIBERO_CONFIG_PATH` before the import, so a phase is a child process. LIBERO-plus
runs first because it is the measurement; plain LIBERO is the anchor, and it keeps its
published per-suite caps (220/280/300/520) and ten start states per task so that its
numbers stay comparable to the table it exists to check.

Measured on the released checkpoint through this client: plain LIBERO **38/40**
(9-10 of 10 in each suite) on one card, and **96.1%** pooled over 1,470 instances for
the AEFD arm against **93.9%** over 1,550 for the paired-FM control. Both sit at the
published pi0.5 standard-LIBERO level (about 96.8%), which is the evidence that the
observation, action, gripper and prompt conventions are right before any LIBERO-plus
rate is read as a property of the method.

## 8. Verification before an experiment

1. The same physical state must yield identical training/evaluation normalised state
   and discrete prompt tokens. `tests/test_inputs.py` exercises both real data paths.
2. Cross-decode parity: run the numerical tests and `tools/check_cross_expert.py` on
   the intended checkpoint. Joint vs joint and cache vs cache are the appropriate
   parity checks; BF16 joint vs cached accumulation may differ.
3. AEFD gradients reach the student prefix, no teacher parameter receives gradients,
   and padding outputs receive no direct AEFD gradient. FM still supervises all 32.
4. Calibrate after fixing the input and loss contracts. Check the applied weight and
   logs, then evaluate a matched paired-FM control with the same protocol.

## 9. Gradient calibration and decision rule

Let r be the ratio of the measured AEFD and FM gradient norms over all student
parameters. For the additive objective, a target share s of their norm sum requires:

```
lambda = s / (r * (1 - s))
```

This is not a fraction of the vector-summed gradient norm; cancellation and gradient
alignment are separate questions. Distributed calibration averages gradients across
ranks before measuring norms. The reported target is based on the ratio of mean
norms over calibration batches and need not hold on each later batch.

`--calibrate-grad-share N` writes `grad_share.json` and exits without training.
Start the actual run with `--aefd-calibration PATH/grad_share.json`, or explicitly
pass the reported `--aefd-weight`. These options are mutually exclusive. Reports
from the former 32-channel objective or incorrect formula are rejected. Calibration
must be repeated for a different checkpoint, data distribution or loss definition.
The weight is logged and stored in `args.json` and the checkpoint metadata; warmup
still ramps toward it. Run calibration and training into separate output directories.

AEFD's benefit remains an experimental question: compare corrected arms on identical
complete task sets, after validating the reference protocol. Do not infer benefit or
failure from training loss alone or from the historical sampled-action audit.
