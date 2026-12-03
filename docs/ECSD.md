# AEFD implementation and experiment contract

Method and experiment specification: [experiments/2026-12-02-aefd-final-method.md](experiments/2026-12-02-aefd-final-method.md).
This document is the data, training and evaluation contract the code implements.

## 1. Objective

At the same physical state, the student sees a re-rendered or sensor-perturbed observation and the
frozen reference sees the clean one. Both use the same noisy action `x_t` and flow time `t`, and
both are decoded by the *same* frozen action expert:

```
v_S = D0(E_theta(o_p, l_p), x_t, t)
v_T = D0(E0(o_c, l_c),      x_t, t)

L = mean_32((v_S - u_t)²)  +  lambda * mean_7((P7(v_S) - stop_gradient(P7(v_T)))²)
```

`D0` is the LIBERO-finetuned action expert of the initialisation checkpoint: the expert
transformer (`gemma_expert`), the action projections (`action_in_proj`, `action_out_proj`) and the
time conditioning (`time_mlp_in`, `time_mlp_out`, plus `state_proj` on a pi0 checkpoint). It is
frozen, and it is the expert that is deployed: the same parameters evaluate during training and
generate at inference, so functional agreement under `D0` is agreement under the deployed policy.

`E_theta` is the whole student VLM -- `vision_tower`, `multi_modal_projector` and `language_model`,
including every layer's native `k_proj`/`v_proj`. The distillation gradient therefore lands on the
representation the student actually builds; there is no hidden-state or key/value matching loss, no
prefix stack, and no second decode path.

The FM term keeps OpenPI's 32-channel objective on every row. AEFD averages the first seven
physical action channels over the full horizon, on perturbed rows only. Because both sides are zero
on the padding channels, a 32-wide mean square of the same difference is exactly `7/32` of the
intended objective; a lambda quoted for the wide form is 4.6x too small once padding is excluded,
which is why `--aefd-calibration` refuses a report whose `aefd_channels` is not 7.

## 2. Perturbations

`ecsd/data/render_cache.py` builds observation pairs offline at the same recorded simulator state
across all six categories in `ecsd/data/pairs.py` (`camera`, `lighting`, `background`, `sensor`,
`appearance`, `combined`). Camera variants use LIBERO-plus-aligned orbit, distance and in-place
rotation moves (`ecsd/data/cameras.py`) with the wrist camera kept fixed; lighting and background
shifts are bidirectional; pure `sensor` (applied to `agentview` only, matching LIBERO-plus) and
`appearance` variants reuse the clean rendered frames with zero extra simulator renders; `combined`
re-renders first and then applies the image-domain op. No new physical-state trajectories are
introduced.

Measured on this stack (MuJoCo 3.6, 2x256² cameras, one frame each, MAE against the unperturbed
render on a 0-255 scale; the 224² set the training pipeline renders is in
`ecsd/data/render.py`):

```
camera +3 cm          cam_pos         11.7
light intensity x0.6  light_diffuse   16.2
table colour          mat_rgba        34.5
table colour (dark)   mat_rgba        52.7
```

A full re-render of both cameras costs 2.5 ms; at 224² one frame is 2.1 ms. Changing a
task-relevant object's appearance, or the geometry a task depends on, is deliberately not a
perturbation: those change the manipulation problem rather than the image of it.

Training reads the offline cache and adds two image-domain perturbations on perturbed rows only:

* **GPU online photometric and sensor augmentation** (`ecsd.model.augment_perturbed_images`, on
  normalized `[-1, 1]` tensors, per row, applied to `--online-aug-prob` of the perturbed rows):
  brightness U[0.7, 1.3], contrast U[0.6, 1.4], gamma U[0.8, 1.25], saturation U[0.5, 1.5] with the
  saturation factor forced to 1 when the canonical prompt names a colour, mild Gaussian noise
  sigma U[0, 0.02] on `agentview` for a further 0.3 of the augmented rows, then clamped. It is
  branchless and never syncs to the host, so it stays inside the compiled step.
* **Verified instruction paraphrases** (`--paraphrase-file`, drawn at `--paraphrase-prob`):
  rewrites that preserve objects, colours, spatial relations, direction and action order, and are
  strictly disjoint from LIBERO-Plus test instructions and instances. The bank this repository ships
  is `data/paraphrases_libero_v1.json`: 40 tasks, 4 rewrites each where the model produced that many,
  keyed by `episode.task` read out of the pair cache itself, with every rejected candidate and every
  adjudication reason kept in `data/paraphrases_libero_v1.meta.json`. It is produced by
  `tools/build_paraphrase_bank.py`, whose hard guard is limited to what can never be equivalent
  (colour set, counts, negation, narrowing words) and whose location differences are recorded and
  adjudicated rather than deleted; `--avoid` takes the `(:language ...)` strings of the LIBERO-Plus
  bddl files so a rewrite cannot reproduce a test instruction.

The 30% clean-FM anchor rows and every reference forward read the identity render and the canonical
instruction; nothing in the online path may touch them. `ecsd/data/pairset.py` keeps all frames of
every episode by repeating the final action past episode end, matching LeRobot.

## 3. Experiment matrix

Four arms share the initialisation, the data, the augmentation, the clean-row mix and the step
budget, and differ only in what trains and what the objective contains:

| Arm | VLM | Action expert | Objective |
|---|---|---|---|
| `full_fm` | train | train | FM |
| `frozen_fm` | train | freeze | FM |
| `direct_vel` | train | train | FM + frozen-reference output distillation |
| `aefd` | train | freeze | FM + shared-expert functional distillation |

`full_fm` is the full-parameter adaptation baseline, `frozen_fm` isolates the value of freezing the expert,
`direct_vel` is the end-to-end distillation comparator, and `aefd` is the method. The two
distilling arms take their weight from a calibration report measured for their own expert freeze and
clean-row fraction; `scripts/train.sh calibrate <arm>` writes it and the trainer refuses any other.

Every arm is scored on the full LIBERO (2,000 episodes) and LIBERO-Plus (10,030 instances) sweeps
with the protocol in §7, using the student-only EMA checkpoint (`final_ema`). Closed-loop success is
the outcome; the perturbation tracks and base-task retention are reported beside it. Functional
invariance measured on sampled actions is a diagnostic, not a replacement for task performance.

## 4. Training configuration

| Setting | Value |
|---|---|
| Initialisation | released `pi05_libero_jax2pt` |
| Student VLM | trains: `vision_tower`, `multi_modal_projector`, `language_model` |
| Action expert | frozen: `gemma_expert`, `action_in_proj`, `action_out_proj`, `time_mlp_in`, `time_mlp_out`, `state_proj` when present |
| Steps | 10,000 |
| Global batch | 64 (8 rows/rank on 8xA100, `--accum 1`) |
| Peak / minimum LR | 1e-5 / 1e-6 |
| Warmup | 500 steps |
| Schedule | cosine decay |
| Optimizer | FP32 master-weight AdamW, beta (0.9, 0.95), wd 1e-10, clip 1.0, ZeRO-1 sharded over trainable parameters |
| Clean rows | 30%, stratified per microbatch: identity render and canonical instruction |
| Perturbed rows | offline variant + online augmentation at 0.6 + paraphrase at 0.5 when a bank is given |
| Evaluation EMA | 0.999 over the trainable VLM tensors, saved as `final_ema` |
| Action horizon / flow steps / replan | 10 / 10 / 5 |
| State prompt | off (`discrete_state=False`, following OpenPI's `pi05_libero`) |

The student runs forward and backward in BF16 while `MasterWeightAdamW` keeps FP32 master weights
and FP32 AdamW moments, sharded across DDP ranks, with FP32 global L2 gradient clipping. A pure-BF16
update rounds back to zero for any weight whose half-ULP exceeds the step; the FP32 master
accumulates every update exactly.

Weights arrive as a PyTorch directory holding `model.safetensors`. `tools/convert_official_checkpoint.py`
runs OpenPI's own mapping over `gs://openpi-assets` parameters and then checks what it wrote against
a fresh conversion of the same source; a correct bf16 conversion sits at bf16 rounding (0.4%).
`--norm-stats` must point at the LIBERO statistics the released LIBERO checkpoint carries
(`.../assets/physical-intelligence/libero/norm_stats.json`); it is not interchangeable with another
LIBERO `norm_stats.json` on disk, because pi0.5 normalises by quantiles and a different conversion
of the same dataset moves `state.q01` by a factor of two in some dimensions.

### 4.1 Calibration rule

Let `r = ||grad_AEFD|| / ||grad_FM||`, measured at step 0 over the trainable VLM parameters, on
gradients averaged across DDP ranks over the global batch. For the additive objective, a target
share `s` of the two norms' sum requires

```
lambda = s / (r * (1 - s))            s = 0.5  =>  lambda = 1 / r
```

This is a share of the sum of the norms, not of the vector sum; gradient cancellation and gradient
alignment are separate questions. `--calibrate-grad-share N` writes `grad_share.json` and exits
without training; a run then starts with `--aefd-calibration PATH`, or with an explicit
`--aefd-weight`, and the two are mutually exclusive. The report records `gradient_scope`
(`vlm_trainable_parameters_global_batch`), `freeze_expert`, `clean_fm_prob`, `aefd_channels`,
`loss` and the weight, and `--aefd-calibration` refuses a report measured under a different expert
freeze or clean-row fraction, or one whose weight disagrees with its own ratio and target.
Calibration is repeated whenever the checkpoint, the data or the loss definition changes.

There is no dynamic gradient balancing, no timestep weighting and no channel weighting.
`--aefd-warmup` exists but the recipe leaves it at 0: the learning rate already warms up over 500
steps and the two gradients are aligned at step 0.

## 5. Active repository

| Path | Role |
|---|---|
| `ecsd/data/` | statistics, alignment, same-state rendering, cache, paired loader with the paraphrase bank |
| `ecsd/model.py` | OpenPI model loading, the common training/evaluation inputs, GPU online augmentation |
| `ecsd/flow.py` | the joint pass at a given flow state, and the Euler sampler |
| `ecsd/train.py` | native FM, seven-channel AEFD against the frozen reference, FP32 master AdamW, evaluation EMA, calibration |
| `ecsd/eval/` | LIBERO-plus client and resumable work queue |
| `tools/` | alignment, render and numerical checks, checkpoint conversion, step-cost benchmark |
| `tests/` | unit and regression tests |

## 6. Input and output contract

| Batch field | Shape | Meaning |
|---|---|---|
| `images_clean`, `images_perturbed` | B,2,3,224,224 | uint8, rotated 180 degrees and resize-padded |
| `state` | B,8 | **raw** end-effector position, axis-angle and two finger positions |
| `actions` | B,H,7 | all seven channels q99-normalised, including signed gripper |
| `prompt` | B strings | the canonical task instruction |
| `prompt_perturbed` | B strings | the perturbed branch's instruction: the canonical one, or a drawn paraphrase |

Training: cache raw state → `PairedDataset` raw state → `Inputs` quantile normalisation once (and
prompt tokenisation under the checkpoint's `discrete_state` setting; OpenPI's `pi05_libero` default
is `False`). Evaluation: environment raw state → `policy_batch` → the same `Inputs` operation → the
same prompt format.

A single `--norm-stats` file drives both `DatasetSpace` action normalisation and the saved
checkpoint assets (`validate_norm_stats` verifies exact agreement). `Inputs` scales uint8 images to
`[-1, 1]` once; action labels are only zero-padded to 32, not normalised a second time.

`aefd.json` records `objective`, `aefd_channels`, `init`, `teacher_mode`, `distill_mode`,
`freeze_expert`, `online_aug_prob`, `paraphrase_prob`, `clean_fm_prob`, `optimizer_precision`, the
weight source (`student` or `ema`) and `input_contract`. Evaluation reads `discrete_state`,
`action_horizon` and `max_token_len` from `aefd.json` and rejects checkpoints without a recorded
contract.

## 7. Evaluation protocol and the reference baseline

The client is OpenPI's LIBERO client with LIBERO-plus's one protocol change: one trial per instance
instead of fifty per task. Full counts are Spatial 2402, Object 2518, Goal 2591 and Long 2519.
Rendering is 256 pixels, policy input 224 pixels, one seed (7) for every environment, 10 settle
steps, and the benchmark's own per-suite step budget (220/280/300/520). LIBERO-plus states its only
required modification is `num_trials_per_task` 50 -> 1, and the hosted harness documents the
benchmark as 280-520 steps per episode. A larger budget is not neutral: it converts episodes the
reference scores as failures into successes, and hides exactly the slowness a policy has. Failures
that end at the cap are reported as `timeout_count` per track, and each environment is built with
`horizon = budget + settle steps` so the environment's clock and the episode's cannot disagree (they
did, and `env.step` raised `executing action in terminated episode` instead of returning `done`).
Euler steps and executed actions are explicit settings: `--flow-steps 10 --replan-steps 5` executes
five actions from each ten-action chunk.

A run writes `protocol.json` with checkpoint identity, statistics digest, model input settings,
suite selection, execution settings and `"egl_context_guard": true` (runtime per-call EGL
`make_current()` wrapper in `ecsd/eval/libero_env.py`, which prevents cross-env framebuffer bleed
when `--envs-per-shard > 1`, plus `env.seed(7)` before every reset). It refuses to reuse a results
queue from a mismatched protocol. `--per-track 4` is coverage only (112 instances).

Every knob matches the reference loop, openpi's `examples/libero/main.py`: `np.random` seeded once
per shard process (the benchmark draws its noise perturbations from that global RNG while an episode
runs), the recorded init-state row applied verbatim, `env.seed = 7` for every environment,
`replan_steps = 5`, `num_steps_wait = 10`, `obs[::-1, ::-1]` plus resize-with-pad to 224, no gripper
remap, one trial per instance, and the per-suite step budget. Two knobs that a generous protocol
would change are deliberately left alone:

* **The prompt is the benchmark's own `task.language`.** For every variant whose name encodes its
  perturbation, LIBERO-plus derives that string from the file name, so a policy is asked to "pick up
  the black bowl ... on the plate view 0 0 100 0 0 initstate 12". Removing it is worth about +1.07
  overall and +8.08 pp on Camera Viewpoints for a released checkpoint (LIBERO-plus issues #61, #65),
  which makes it a separate ablation rather than a silently different benchmark.
* **The step budget is the per-suite table**, not one large budget for every suite.

`discrete_state` is a property of the checkpoint, recorded in its `aefd.json` and never chosen at
evaluation time: openpi's `pi05_libero` sets `discrete_state_input=False`, which leaves pi0.5 with no
proprioception at all (zeroing the state leaves the chunk bit-for-bit identical), while
`Pi0Config(pi05=True)` defaults it on. The two contracts differ by eight state tokens in the prompt,
which is measurable on a single real `libero_goal` observation with eight draws each: the
per-dimension difference from OpenPI's server is 0.0009-0.0073 with `discrete_state=false` -- the
sampling noise of the mean -- and 0.0025-0.0228 with `true`.

**The baseline is measured, not published.** The released pi0.5 LIBERO checkpoint, scored with this
client on the complete sweep under this protocol, reads **84.1% of the 10,030 LIBERO-plus
instances** -- Camera Viewpoints 71.6, Robot Initial States 74.9, Objects Layout 86.0, Language
Instructions 84.7, Sensor Noise 85.8, Background Textures 96.3, Light Conditions 96.6 -- and
**97.0% of the 2,000 plain LIBERO instances** (Spatial 99.0, Object 99.2, Goal 98.0, Long 92.0).
Arms are compared against these numbers rather than against a published figure measured by a
different client.

The client is checked against OpenPI's own serving path on the same episodes: `libero_goal` over
five hundred episodes scores 487/500 here and 490/500 through OpenPI's JAX server and client. The
client, the PyTorch port and the simulation stack are therefore not where a score goes wrong; a
number that disagrees with the published table is a number about the weights.

### 7.1 Process topology

`ecsd/eval/cluster.py` separates simulation from inference. One **server** process per card holds
the model and runs one forward for whatever requests have arrived; one or more **shard** processes
per card each own a single environment, import no torch, and ask the server for a chunk every
`replan_steps` actions. Requests travel over an `AF_UNIX` socket as pickled `(images, state, prompt)`
tuples. The server waits `BATCH_WINDOW_S = 50 ms` for company before a forward, which is the setting
that decides whether the card sees batches or a queue of single queries.

A shard is a CPU process: after one reply it executes `replan_steps` actions (5 x 27 ms = 135 ms)
and asks again, while a forward with a 10-step Euler loop costs 550-1000 ms. A shard therefore steps
K environments in lockstep and asks for all of their chunks in one message, which the server
flattens into one forward together with every other shard's tick. Measured on one A100, eight
shards, LIBERO-plus, 200-action budget, 240 instances per arm:

| `--envs-per-shard` | mean batch | throughput |
|---|---|---|
| 1 | 3.21 | 525 instances/h |
| **4** | **7.65** | **1171 instances/h** |

Above 4 the marginal cost of a row (about 36 ms of the fit `L = 330 + 36 B`) takes over: the
asymptote is `5/0.036` = 139 env-steps/s per card, so more shards or a larger K past that point buy
nothing. With 64 shards on 8 cards the 50 ms window holds a mean batch of 3.1-3.5 and the sweep runs
at 2984-3347 instances/hour, about three hours per arm.

### 7.2 One submission, both benchmarks

`--bench both` runs LIBERO-plus and then plain LIBERO, all cards in each phase. The two are separate
checkouts with separate `libero` packages and each needs its own `LIBERO_CONFIG_PATH` before the
import, so a phase is a child process. LIBERO-plus runs first because it is the measurement; plain
LIBERO is the anchor, and it keeps its published per-suite caps (220/280/300/520) and ten start
states per task so that its numbers stay comparable to the table it exists to check.

### 7.3 Which number to compare against

Two conventions circulate under the name "Total" and they are not interchangeable. The pi0.5 paper
averages the seven categories with equal weight -- the published **85.7** is that mean -- while the
LIBERO-plus leaderboard pools every case. On this instance list the two differ by about 1.5 points,
because Camera Viewpoints (1,599 cases) and Sensor Noise (1,601) are the two hardest categories and
carry three times the weight of Background Textures (1,076).

`workqueue.pooled_total` prints the seven-category mean first and the case-weighted rate beside it,
because the paper quotes the mean of the seven tracks while the loop produces a rate over 10,030
instances; both are reported so that neither has to be recomputed. There is no published pi0.5 row
for LIBERO-plus to anchor against -- the leaderboard carries pi0 and pi0-Fast only, and the paper
evaluates no other pi0.5 -- so a run is compared against the released checkpoint measured by this
client on the same instances.

## 8. Verification before an experiment

1. `python -m pytest tests -q` and `ruff check ecsd tests tools`. The numerical tests pin the
   properties the method rests on: the joint pass equals openpi's training forward minus the loss
   (`tests/test_flow.py`), freezing the expert still leaves the VLM a gradient through the last
   layer's `k_proj`/`v_proj` and the vision tower (`tests/test_flow.py`), the frozen reference never
   moves and only the selected tensors are averaged into the evaluation EMA (`tests/test_ema.py`),
   clean rows carry the identity render and the canonical instruction with exact zero AEFD, and the
   `keep/(1-p)` scaling keeps the expected AEFD equal to the perturbed-row mean
   (`tests/test_loss.py`), masked-off rows come back bit-for-bit unchanged under online augmentation
   and a colour-grounded row is never desaturated (`tests/test_augment.py`), and a calibration report
   measured for another configuration is refused (`tests/test_calibration.py`).
2. The same physical state must yield identical training and evaluation normalised state and prompt
   tokens (`tests/test_inputs.py` exercises both real data paths).
3. `tools/check_render.py` and `tools/verify_state_alignment.py` check the pair cache the run reads:
   one state, one action chunk, both branches from the same renderer.
4. Calibrate after fixing the input and loss contracts, check the applied weight in `args.json` and
   in the log, then run the matched arms into separate output directories.
