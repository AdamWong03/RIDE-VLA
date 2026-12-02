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

`ecsd/data/render_cache.py` builds observation pairs offline at the same recorded simulator
state across all six categories in `ecsd/data/pairs.py` (`camera`, `lighting`, `background`,
`sensor`, `appearance`, `combined`). Camera variants use LIBERO-plus-aligned orbit, distance
and in-place rotation moves (`ecsd/data/cameras.py`) with the wrist camera kept fixed;
lighting and background shifts are bidirectional; pure `sensor` (applied to `agentview` only,
matching LIBERO-plus) and `appearance` variants reuse the clean rendered frames with zero
extra simulator renders; `combined` re-renders first and then applies the image-domain op.
No new physical-state trajectories are introduced. Training reads the offline cache without
running MuJoCo or online augmentations, and `ecsd/data/pairset.py` keeps all frames of every
episode by repeating the final action past episode end (matching LeRobot).

## 3. Results and provenance

No corrected full-benchmark result is claimed in this document yet. The record of a training run
lives beside its checkpoints (`runs/<arm>/args.json`, `<arm>/aefd.json`, `<arm>/metrics.jsonl`) and
the evaluation record lives in `runs/<arm>__eval/protocol.json` plus `results/`.

## 4. Training configuration

`python -m ecsd.train --help` is the authoritative list of run options. Defaults:
ten-action horizon, 32 internal action channels, no discrete state prompt, and a lambda
taken from a calibration report rather than from a constant. Distillation is
measured on LIBERO's seven physical control channels only; the padding channels
carry no robot decision and receive FM supervision alone. Because both sides of the
distillation are zero on those channels, a 32-wide mean square is exactly
`7/32` of the intended objective, so a lambda quoted for the wide form is 4.6x too
small once the padding is excluded -- the reason `--aefd-calibration` refuses a
report whose `aefd_channels` is not 7.

Calibration (`--calibrate-grad-share 50 --calibrate-target 0.15`) must be run against the
active checkpoint and offline pair cache before training. Defaults are tuned for 8xA100 80 GB:
global `--batch 64` (8 rows/rank, `--accum 1`), `--steps 30000`, `--warmup 10000`, `--lr 5e-5`,
`--min-lr 5e-5`, `--action-horizon 10`, `--save-every 0` (final only), AEFD warmup 1,000 steps, and EMA
decay ramping 0.99 to 0.9995 over 5,000 steps. The student runs forward/backward in BF16 while
`MasterWeightAdamW` maintains FP32 master weights and FP32 AdamW moments sharded across DDP
ranks (ZeRO-1 style) with FP32 global L2 gradient clipping, preventing BF16 rounding stalls at
`lr=5e-5`. Both student (`step_<N>`, `final`) and EMA teacher (`step_<N>_ema`, `final_ema`)
checkpoints are saved automatically. By default `--clean-fm-prob 0.2` feeds 20% of rows in each microbatch (stratified) the clean
view on the student FM branch while masking those rows out of `L_AEFD` (scaling perturbed rows
by `1 / (1 - p)`), anchoring both student and EMA teacher on nominal clean views without
changing tensor shapes or cache layout. The paired-FM control uses the identical pipeline and
data mix with `--aefd-weight 0` (skipping the unused teacher/cross-decode graph for speed).

The previous 8x A100 30k runs reported about 0.93 s/step; that is a historical
measurement, not a timing claim for this revision. Full-model cross-decode checks
must be repeated on the actual checkpoint and runtime used for the next run.

### 4.1.1 Aligning the budget with `pi05_libero`

openpi's `pi05_libero` entry is `batch_size=256` *global*, 30,000 steps, `warmup_steps=10_000`,
`CosineDecaySchedule(peak_lr=5e-5, decay_lr=5e-5)` (i.e. constant after warmup),
`AdamW(clip_gradient_norm=1.0)`, `ema_decay=0.999`, `action_horizon=10`,
`discrete_state_input=False`. Its 7.7M samples are eight times the 0.96M of the arms recorded
here, which had `--batch 32`, warmup 500, horizon 8. Both sides are global batches split by world
size (`local_batch_size = batch_size // process_count` there, `args.batch // world` here), so that
factor is real and not a units mistake.

A global 256 does not fit on an 80 GB card: at 32 rows per rank the step reached 78.27 GiB and
died asking for 968 MiB more. The memory a step needs is set by rows *per rank*; the budget is set
by `batch x steps`. The shape this section first proposed, global 128 for 60,000 steps, is
superseded by §4.1.3: `--accum` decouples the two quantities, and the same-base literature says the
7.7M samples were never what carried the result.

`--action-horizon 10`, `--warmup 10_000` and no discrete state prompt are the defaults, matching
the entry. The lambda is horizon-invariant and batch-invariant, since both losses average over
rows, horizon and the same seven channels, so a calibration taken at one shape transfers to the
other.

### 4.1.2 Starting from the released weights

Two things the entry does not carry, and a third that cannot be copied from it.

**The initialisation has to be converted.** `--init` reads a PyTorch directory holding
`model.safetensors`; the released parameters are orbax. `tools/convert_official_checkpoint.py`
runs OpenPI's own mapping and verifies the result against its source, so the weights this
repository trains from are the published ones and not a re-export of unknown provenance:

```bash
JAX_PLATFORMS=cpu third_party/openpi/.venv/bin/python -m tools.convert_official_checkpoint \
  --source /nfs/ofs-llm-ssd/models/openpi/pi05_base_gs \
  --out    /nfs/ofs-llm-ssd/models/openpi/pi05_base_jax2pt --verify
```

**The statistics have to be named explicitly.** `pi05_base` ships per-robot statistics
(`arx`, `droid`, `franka`, ...) and no LIBERO entry, so `--norm-stats` must point at the LIBERO
statistics that the released LIBERO checkpoint carries:

```
/nfs/ofs-llm-ssd/models/openpi/pi05_libero_gs/assets/physical-intelligence/libero/norm_stats.json
```

This is not interchangeable with any other LIBERO `norm_stats.json` on disk: pi0.5 normalises by
quantiles, and a different conversion of the same dataset puts `state.q01` a factor of two away in
some dimensions, which changes the action scale the model is asked to produce.

**EMA checkpoints are saved alongside student checkpoints.** Both `final` (raw student) and
`final_ema` (the FP32 EMA shadow cast to BF16, plus intermediate `step_<N>_ema` snapshots) are
written as evaluable OpenPI checkpoints so closed-loop evaluation can score EMA weights directly,
matching OpenPI's own evaluation of EMA weights.

### 4.1.3 The alignment run: 64 rows for 30,000 steps

The budget question was settled by counting samples, not by copying the entry's batch. Runs whose
base is the same openpi pi0.5 checkpoint and whose benchmark is LIBERO, restricted to those that
report a closed-loop number:

| Run | Batch | Steps | Samples | Mean success |
|---|---|---|---|---|
| LeRobot "Reproducing pi0.5" (`pi05_libero`) | 256 | 6,000 | 1.54M | 97.5 (97/99/98/96) |
| Jinfeng50 reproduction (`pi05_base`, openpi recipe) | 64 | 30,000 | 1.92M | 96.35 (98.4/98.4/96.8/91.8) |
| openpi `pi05_libero` (`pi05_base`) | 256 | 30,000 | 7.68M | 96.85 |

The 7.68M budget therefore does not carry the result: 1.92M sits half a point under the entry and
1.54M beats it in a different harness. Eight times the compute does not buy back half a point. The
run is **global 64 for 30,000 steps** - 1.92M samples, 8 rows per rank, `--accum 1`, which keeps
`static_graph` on because accumulation is no longer needed. On this repository's 230,963 states that
is 8.3 passes, against the entry's 28 passes over 273,465 LIBERO frames.

What the same-base runs agree on, and this run therefore keeps: AdamW betas (0.9, 0.95), weight
decay 1e-10, gradient clipper 1.0, action horizon 10 on LIBERO (50 on RoboTwin and real robot, 16 on
DROID). What travels with the batch is the learning rate and the warmup: the 256-row cluster holds
5e-5 after a 10,000-step warmup, the 32-64-row cluster runs 2.5e-5 to 2.5e-6 with a 1,000-step
warmup. The reproduction above kept the 5e-5 / 10,000 schedule at 64 rows and landed at 96.35, so
this run keeps it too rather than moving two things at once.

The gradient-share target stays at 15%, and the gate refuses a report whose `aefd_channels`
is not 7. With 8xA100 defaults built into `ecsd.train` (`--batch 64`, `--steps 30000`,
`--action-horizon 10`, `--save-every 0`, single `--norm-stats`), launching a run only
needs paths and objective:

```bash
# Gate C at the launch shape; writes runs/calib/grad_share.json and exits
torchrun --nproc_per_node 8 -m ecsd.train \
  --init "$ECSD_INIT" --norm-stats "$ECSD_NORM_STATS" --data "$ECSD_PAIRS" \
  --out runs/calib --calibrate-grad-share 50

# the two arms, same shape; only the objective differs
... --out runs/aefd --aefd-calibration runs/calib/grad_share.json
... --out runs/fm   --aefd-weight 0
```

**One control this run does not have.** Cross-View Action Consistency reports that shuffling the
pairs, so the consistency term sees non-matching states, collapses its gain to 25.8%, which is how
they show the term needs action-equivalent pairing rather than acting as smoothing. This run pairs
`aefd8` against `fm8` only, so it can show the term helps and cannot show why. Say that in the
writeup rather than leaving it for a reviewer to ask.

**One discontinuity to carry.** The four arms recorded under §3 read their quantiles from
`.../pi05_libero_v044/assets/libero/norm_stats.json`, which is no longer on this disk; only `_gs`
and `_jax2pt` remain. Every arm from §4.1.2 onwards normalises with `_gs`, so a comparison across
that boundary spans two normalisations, and the earlier arms cannot be re-run bit for bit.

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

Every number quoted in this document was measured with the client in `ecsd/eval/` on the released
checkpoint, and the protocol that produced it is the one described above.

## 6. Input and output contract

| Batch field | Shape | Meaning |
|---|---|---|
| `images_clean`, `images_perturbed` | B,2,3,224,224 | uint8, rotated 180 degrees and resize-padded |
| `state` | B,8 | **raw** end-effector position, axis-angle and two finger positions |
| `actions` | B,H,7 | all seven channels q99-normalised, including signed gripper |
| `prompt` | B strings | task instruction |

Training: cache raw state → `PairedDataset` raw state → `Inputs` quantile normalisation once
(and prompt tokenisation under the checkpoint's `discrete_state` setting; OpenPI's `pi05_libero`
default is `False`).

Evaluation: environment raw state → `policy_batch` → the same `Inputs` operation → the same
prompt format.

A single `--norm-stats` file drives both `DatasetSpace` action normalisation and the saved
checkpoint assets (`validate_norm_stats` verifies exact agreement). `Inputs` scales uint8
images to `[-1, 1]` once; action labels are only zero-padded to 32, not normalised a second time.

`aefd.json` records the objective, weight, optimizer precision (`fp32_master`), checkpoint weight
source (`student` or `ema`), and `input_contract`. Evaluation reads `discrete_state`,
`action_horizon` and `max_token_len` from `aefd.json` and rejects checkpoints without a recorded
contract.

## 7. Evaluation protocol and the reference baseline

The client is openpi's LIBERO client with LIBERO-plus's one protocol change: one trial
per instance instead of fifty per task. Full counts are Spatial 2402, Object 2518,
Goal 2591 and Long 2519. Rendering is 256 pixels, policy input 224 pixels, one seed (7)
for every environment, 10 settle steps, and **the benchmark's own per-suite step budget
(220/280/300/520/400)** — the caps every published LIBERO and LIBERO-plus number is quoted
under. LIBERO-plus states its only required modification is `num_trials_per_task` 50 -> 1,
and the hosted harness documents the benchmark as 280-520 steps per episode. A larger
budget is not neutral: it converts episodes the reference scores as failures into
successes, in the generous direction, and hides exactly the slowness a policy has.
Failures that end at the cap are still reported as `timeout_count` per track, and each
environment is built with `horizon = budget + settle steps` so the environment's clock and
the episode's cannot disagree (they did, and `env.step` raised `executing action in
terminated episode` instead of returning `done`). Euler steps and executed actions are
explicit settings: `--flow-steps 10 --replan-steps 5` executes five actions from each
ten-action chunk.

A run writes `protocol.json` with checkpoint identity, statistics digest, model input
settings, suite selection, execution settings and `"egl_context_guard": true` (runtime
per-call EGL `make_current()` wrapper in `ecsd/eval/libero_env.py` preventing cross-env FBO
corruption when `--envs-per-shard > 1`, plus `env.seed(7)` before every reset). It refuses
to reuse a results queue from a mismatched or pre-fix protocol. `--per-track 4` is coverage
only (112 instances).

An earlier multi-env (`--envs-per-shard 4`) reference-model gap on LIBERO-plus was traced to
robosuite's `MjRenderContext` omitting `self.gl_ctx.make_current()` before offscreen GL/MuJoCo
render calls when multiple environments share one shard process, causing cross-env framebuffer
bleed (most visible on Objects Layout and mixed scenes). `ecsd/eval/libero_env.py` now installs
an idempotent runtime EGL context guard (`patch_robosuite_render_context`) and seeds every
environment before `reset()`, giving exact 0.0 pixel MAE between `--envs-per-shard 4` and `1`
without modifying `.venv` site-packages.

**The baseline is measured, not pending.** The released pi0.5 LIBERO checkpoint, scored with this
client on the complete sweep under this protocol, reads **84.1% of the 10,030 LIBERO-plus
instances** — Camera Viewpoints 71.6, Robot Initial States 74.9, Objects Layout 86.0, Language
Instructions 84.7, Sensor Noise 85.8, Background Textures 96.3, Light Conditions 96.6 — and
**97.0% of the 2,000 plain LIBERO instances** (Spatial 99.0, Object 99.2, Goal 98.0, Long 92.0).
The 25.4% and 60.8% the camera and robot-initial tracks read in the pre-fix records were the
framebuffer bleed, not the checkpoint: the same client, on the same instances, moved 25-45 points
once every environment bound its own GL context. Arms are compared against these numbers rather
than against a published figure measured by a different client; the first pair so compared is
`docs/experiments/2026-12-02-aefd-vs-paired-fm-8xa100.md` (+3.9 and +3.3 pt over the reference on
LIBERO-plus, with the AEFD term indistinguishable from the paired-FM control).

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

#
### 7.1.1 Environments per shard: 4, measured

A shard is a CPU process: after one reply it executes `replan_steps` actions (5 x 27 ms = 135 ms)
and asks again, while a forward with a 10-step Euler loop costs 550-1000 ms. Unmultiplexed, a shard
is therefore busy about a fifth of the time and the card idles between ticks. A shard now steps K
environments in lockstep and asks for all of their chunks in one message, which the server flattens
into one forward together with every other shard's tick.

Measured on one A100, eight shards, LIBERO-plus, 200-action budget, 240 instances per arm:

| `--envs-per-shard` | mean batch | throughput |
| 1 | 3.21 | 525 instances/h |
| **4** | **7.65** | **1171 instances/h** |

2.2x on the same card, which turns a full LIBERO-plus sweep from 3.5 h into 1.1 h on eight cards.
Above 4 the marginal cost of a row (about 36 ms of the fit `L = 330 + 36 B`) takes over: the
asymptote is `5/0.036` = 139 env-steps/s per card, so more shards or a larger K past that point buy
nothing. The default is now 4, and `--bench both --replan-steps 5` are defaults as well because
every recorded run used them.

## 7.2 One submission, both benchmarks

`--bench both` runs LIBERO-plus and then plain LIBERO, all cards in each phase. The
two are separate checkouts with separate `libero` packages and each needs its own
`LIBERO_CONFIG_PATH` before the import, so a phase is a child process. LIBERO-plus
runs first because it is the measurement; plain LIBERO is the anchor, and it keeps its
published per-suite caps (220/280/300/520) and ten start states per task so that its
numbers stay comparable to the table it exists to check.

Plain LIBERO is the anchor: its published per-suite numbers (98.8 / 98.2 / 98.0 / 92.4,
96.85 average) are a known result for a known checkpoint, so it is the only place where a wrong
observation, action, gripper or prompt convention shows up as a number rather than as a suspicion.
Earlier claims here -- "38/40 on one card", "96.1% for the AEFD arm against 93.9% for the paired-FM
control" -- were measured by a loop whose Robot-Initial-States handling was wrong, and the records
they came from are deleted rather than annotated.

The released checkpoint is the anchor, and on the protocol used everywhere here — the four
suites, fifty start states per task, 2,000 instances — it reproduces the published table to 0.35
points:

| suite | this client | published |
| --- | --- | --- |
| `libero_spatial` | 99.4% | 98.8% |
| `libero_object` | 98.0% | 98.2% |
| `libero_goal` | 97.4% | 98.0% |
| `libero_10` | 91.4% | 92.4% |
| **total** | **96.5%** | **96.85%** |

`libero_goal` on its own, five hundred episodes: 487/500 = 97.4% here, and 490/500 = 98.0% through
OpenPI's own JAX server and its own client. Two consequences. The client, the PyTorch port and the
simulation stack are not where a score would go wrong, so a number that disagrees with the
published table is a number about the weights. And `discrete_state` follows OpenPI's `pi05_libero`
entry, which turns it off, rather than the `Pi0Config(pi05=True)` default that turns it on: the
`false` path above is what reaches the published level.

The two contracts differ by eight state tokens in the prompt, which is measurable on a single real
`libero_goal` observation with eight draws each: the per-dimension difference from OpenPI's server
is 0.0009-0.0073 with `discrete_state=false` — the sampling noise of the mean — and 0.0025-0.0228
with `true`.

Weights arrive here through `tools/convert_official_checkpoint.py`, which runs OpenPI's own
conversion over `gs://openpi-assets` parameters and then checks the tensors it wrote against a
fresh conversion of the same source; a correct bf16 conversion sits at bf16 rounding (0.4%).


### 7.3 The protocol we run, and why every knob matches the reference

LIBERO-plus ships no rollout script: it is a drop-in `libero` package whose only stated protocol
change is one trial per instance over the 10,030 instances. The reference loop is therefore openpi's
`examples/libero/main.py`, and this client aligns to it parameter by parameter -- `np.random` seeded
once per shard process (the benchmark draws its noise perturbations from that global RNG *while* an
episode runs), the recorded init-state row applied verbatim, `env.seed = 7` for every environment,
`replan_steps = 5`, `num_steps_wait = 10`, `obs[::-1, ::-1]` plus resize-with-pad to 224, no gripper
remap, one trial per instance, and the per-suite step budget.

Two things used to differ on purpose and no longer do, because a generous protocol cannot be
compared with a published one:

* **The prompt is the benchmark's own `task.language`.** For every variant whose name encodes its
  perturbation, LIBERO-plus derives that string from the file name, so a policy is asked to
  "pick up the black bowl ... on the plate view 0 0 100 0 0 initstate 12". It is benchmark noise,
  and removing it is worth about **+1.07 overall and +8.08 pp on Camera Viewpoints** for a released
  checkpoint (LIBERO-plus issues #61, #65). That is a reason to report cleaned numbers as a separate
  ablation, not a reason to silently score a different benchmark.
* **The step budget is the per-suite table.** A single large budget for every suite is the more
  generous protocol by construction: it converts episodes the reference scores as failures into
  successes, and it therefore hides exactly the slowness that makes a policy need more steps.
  Whatever a policy's ceiling is, a number measured under a budget the reference does not use is
  not the benchmark's number.

The one axis on which the *checkpoint* may differ from openpi's config is `discrete_state`, and it is
recorded per checkpoint rather than chosen at evaluation time: openpi's `pi05_libero` sets
`discrete_state_input=False`, which leaves pi0.5 with **no proprioception at all** (zeroing the state
leaves the chunk bit-for-bit identical), while `Pi0Config(pi05=True)` defaults it on and pi0.5's
pretraining format is `Task: ..., State: <256 bins>;\nAction: `. Each checkpoint is evaluated under
the setting its own `aefd.json` records, and the released checkpoints staged here record `false` —
the setting that reaches the published table in §7.2.

### 7.4 Which number to compare against

Two conventions circulate under the name "Total" and they are not interchangeable. The pi0.5 paper
averages the seven categories with equal weight -- the published **85.7** is that mean -- while the
LIBERO-plus leaderboard pools every case. On this instance list the two differ by about 1.5 points,
because Camera Viewpoints (1,599 cases) and Sensor Noise (1,601) are the two hardest categories and
carry three times the weight of Background Textures (1,076).

`workqueue.pooled_total` prints the **seven-category mean first** and the case-weighted rate beside
it, because the paper quotes the mean of the seven tracks while the loop produces a rate over
10,030 instances; both are reported so that neither has to be recomputed.

There is no published pi0.5 row for LIBERO-plus to anchor against -- the leaderboard carries pi0 and
pi0-Fast only, and the paper evaluates no other pi0.5 -- so the numbers a run produces here are
compared against the released checkpoint measured **by this client** on the same 10,030 instances.
That comparison is the anchor: any track that moves when only the checkpoint changes is a track
where the client, not the model, is being measured.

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
