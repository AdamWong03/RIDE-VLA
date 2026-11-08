# Paired-flow self-distillation: dual-view FM + one-sided action-flow SD

Status: **trained on LIBERO (2000 episodes/arm, §10). Physical-state expansion and
simulator-side Level 2 are wired and measured per task (§12), not yet trained with.** The previous two arms are recorded —
98.20% LIBERO / 86.84% LIBERO-plus (`ecsd`, hidden state) and 86.39% LIBERO-plus (`ecsd`
v2, visual attention, -0.45, McNemar p = 0.072) — and they are references, not a baseline
this method may be credited against.

Reference config: `configs/libero_pi05_paired_flow_sd.yaml`
Code: `ride_vla/frameworks/pi05_intent.py` (`train_variant: paired_flow_sd`)
Level-1 data path: `ride_vla/data/{dataset_space,trajectory_retargeter,online_demo_generator,online_state_sampler}.py`
Level-2 data path: `ride_vla/data/scene_renderer.py` (camera / light / scene material)
Tests: `RIDE_VLA/tests/test_paired_flow_sd.py`, `test_ride_perturbation.py`,
`test_dataset_space.py`, `test_online_state_sampler.py`, `test_level1_state_pipeline.py`,
`test_scene_renderer.py`
Checks: `tools/check_level1_yield.py`, `tools/check_level2_render.py`
run (none exists). State the provenance of every number in the final table.

## 1. The single change

Two views of the *same* physical state and the *same* expert action chunk, evaluated by
the same parameters, both with an autograd graph:

```
L = 0.5 * ( FM(v_clean, u) + FM(v_perturbed, u) )        # both branches train
  + weight * || P(v_perturbed) - sg[P(v_clean)] ||^2     # one-sided, real dims only
```

`P` selects the real robot-action channels (7 for `openpi_libero_all`) out of the head's
32. `u = noise - action` is the shared flow target. No teacher copy, no EMA, no new
parameters, no extra inference step.

Three things are frozen:

* **No EMA teacher.** `ecsd_teacher`, `update_ema()`, `teacher_ready`, `ecsd_ema_step`
  are not created on this path. The "teacher" is the same policy at the same step.
* **No representation target.** No hidden state, visual-attention mass, cosine, InfoNCE,
  feature MSE, gate, or auxiliary head. The distilled object is the action velocity.
* **No third loss term.**

## 2. What it fixes in the previous variant

`train_variant: output_consistency` already had the shape `clean + perturbed velocity
MSE`, but its clean forward runs under `torch.no_grad()` and its clean flow-matching
term is then multiplied by a weight and added:

```python
with torch.no_grad():
    loss_act_clean, v_clean, _ = self._policy_forward(...)   # no graph
total = w_student * loss_act_pert + w_teacher * loss_act_clean + w_oc * loss_out
```

`loss_act_clean` is a constant, so that term contributes **zero gradient**: the clean
branch never trained. The claim "both views keep real action supervision" was not true
of the code. `test_output_consistency_does_not_train_the_clean_branch` pins the
difference on a toy with a closed-form gradient (4.0 vs 5.0), and the variant now logs a
warning when selected. It is kept, unchanged, so the old runs stay reproducible.

## 3. What the loss can and cannot do

Ignoring the stop-gradient, the two flow-matching terms decompose exactly:

```
0.5*(|v_c-u|^2 + |v_p-u|^2) = |(v_c+v_p)/2 - u|^2 + 0.25*|v_c-v_p|^2
```

so paired FM already contains a **symmetric** consistency pull of weight 0.25. The extra
term is not "more of the same". With `sg` on the clean side, the objective is not the
gradient of any potential, and the perturbed branch's stationary point becomes

```
v_p* = (u + weight * v_c) / (1 + weight)
```

Three consequences, all of which have to be stated in any write-up:

1. **The fixed point is unchanged.** At `v_c = v_p = u` both terms vanish, so this
   objective does not change *what* the policy fits — only the path it takes there. The
   claim that it helps is an optimisation/inductive-bias claim, and it can only be
   settled by closed-loop numbers, never by a lower training loss.
2. **It is a target blend.** The perturbed branch is pulled toward the clean branch's
   prediction. That is useful exactly while the clean branch is the more accurate one,
   and harmful when it is not. `clean_is_better_frac` measures this per batch
   (`P(err_clean < err_pert)`); it is the diagnostic the old reliability gate was
   implicitly doing, kept as a **log only** — no gating.
3. **The weight's effective strength decays.** The pull scales with `|v_p - v_c|`, which
   shrinks as the branches agree. A fixed `weight` is therefore strong early and weak
   late. `flow_gap` must be logged next to the ablation or "SD made no difference" and
   "SD saturated in the first 2k steps" are indistinguishable.

## 4. Calibration of `weight`

`weight: null` is refused at construction. `0.0` is the documented way to run the
paired-FM arm (the ablation control).

```bash
bash scripts/cluster_train_pi05_pfsd.sh calibrate      # 200 steps at weight 0
```

`distill_grad_ratio` is `||d SD / d W_out|| / ||d FM / d W_out||` measured **at
weight 1**, so the weight giving the consistency term a `target` share of the FM
gradient is

```
weight = target / distill_grad_ratio,   target ~ 0.1-0.2
```

not `target * ratio` — the ratio is already normalised by FM. Measured on 1×A6000,
batch 1, VLM frozen: **0.018-0.022**, i.e. weight ≈ 7-8 for a 15% share. A frozen
backbone removes most of the gradient paths, so re-measure with the VLM unfrozen; the
job log prints the reading on every calibration step:

```
[pfsd] calib 200/200 distill_grad_ratio=0.0177 -> weight=0.0 (weight for a 15% share = 8.4865)
```

The probe is `||d SD / d W_out|| / ||d FM / d W_out||` on the action output projection
only: it is the last tensor both terms depend on and it is 1024x32, so two extra graph
traversals cost nothing. A full second backward would double step time and make the
calibration run unrepresentative of the real one.

**Do not reuse ECSD's 0.5.** That number was sized against a cosine *evidence* loss; a
velocity MSE has a different scale entirely.

## 5. Invariants (each has a test)

1. **Both branches train.** `FM_clean` and `FM_perturbed` both reach `backward()`.
   Verified by the closed-form gradient (`5.0` for dual-view FM vs `4.0` when the clean
   branch is detached).
2. **The consistency term is one-sided.** Gradient `5 + 2*lam*(v_p-v_c)*x_p`, not
   `5 + 2*lam*(v_p-v_c)*(x_p-x_c)`: `5.4` vs `5.2` on the toy. This is why the loss
   *value* derivative and the gradient disagree, and why the term is not a potential.
3. **Real channels only.** The padded channels' target is `noise - 0 = noise`, a function
   of the flow state alone, i.e. **identical across views by construction**. Including
   them would add a large trivially satisfied term and rescale the loss by 32/7. The
   flow-matching term keeps the upstream convention (all 32, so `fm_clean` /
   `fm_perturbed` stay comparable with `base`).
4. **One flow draw.** `noise` and `time` are sampled once per step and duplicated across
   the joint batch; the two branches never see different `(epsilon, t)`.
5. **Action labels are never perturbed.** `_assert_same_actions` raises otherwise.
6. **fp32 on the distilled difference.** `decode_action_velocity` already casts up from
   bf16; nothing here may re-cast down. Note the floor: both velocities are
   bf16-rounded, so a `flow_gap` below ~1e-3 relative is not resolvable — do not tune
   against it.

## 6. Observation perturbations

`perturbation.category_probs` no longer draws `clean`. Every paired step already has a
clean branch, so an identity "perturbation" is a zero consistency target that still pays
a second forward.

`realisable_sampling: true` (new default) samples from the categories that can actually
be built for *this* sample, instead of drawing `language` and silently degrading to an
identity pair when the instruction has no verified paraphrase.

That distinction is not cosmetic. `RIDE_VLA/data/processed_instructions.json` is the
legacy string-only bank, and `verified_only: true` accepts **0** of its candidates:

```
$ python -c "...VerifiedParaphraseBank('RIDE_VLA/data/processed_instructions.json')..."
bank entries: 0
```

The 30k ECSD runs recorded `fallback/no_verified_paraphrase = 54,071 of 120,000` samples
(45.1%) — every language draw, plus `combined`'s language half, became an identity pair.
**The language-robustness axis was never trained**, and nothing in the log said so,
because the nominal perturbation rate was 100% and the consistency loss was simply
comparing the model with itself.

Two metrics now make that impossible to miss:

| metric | what it means |
|---|---|
| `perturb_effective_rate` | fraction of pairs that differ from their clean branch at all |
| `perturb_language_rate` | fraction of language-intending draws that actually rewrote the text |

With redistribution the first stays 1.0 even when the bank is empty, so only the second
reveals a dead language axis. Fixing it needs a review pass, not a config flag:

```
python RIDE_VLA/data/prepare_verified_paraphrases.py \
    RIDE_VLA/data/processed_instructions.json \
    RIDE_VLA/data/processed_instructions_verified.json
# set "verified": true on the task-equivalent rewrites, then point
# framework.paraphrase_bank at the result
```

`camera`, `lighting`, `background` and `texture` are declared at probability 0.0 and
**raise if enabled**: they need a MuJoCo re-render of the same physical state, which is
gated on the LeRobot-frame → original-state index (§8).

## 7. Physical-state perturbations (Level 1) are not in this module

Robot-init and object-layout perturbations produce a **new physical state with new
action labels**, so they are not an observation transform and cannot live in
`PairedPerturbationSampler`. `perturbation.physical_state.robot_init: true` raises.

The rule that matters: **the two branches of a pair must share one physical state and one
action chunk.** Actions are never distilled across different physical states — that is
the failure mode the whole design exists to avoid, and it would teach the policy that a
new state should reproduce the old action.

## 8. Known gaps, in dependency order

1. **Plain π₀.₅ SFT baseline**: taken from published results, not run here. Whatever
   number is used must be quoted with its training data and protocol; the in-repo
   `98.20% / 86.84%` belongs to an *ECSD* arm, not to a vanilla π₀.₅.
2. **Language bank review**: without it, `language` and `combined` train nothing (§6).
3. **Level-1 trajectory generation**: wired and measurable (§12), but `object_layout`
   produces nothing above ~1 cm of displacement until the per-phase retarget exists, so
   its share is 0.0 in the reference config. `robot_init` works. The remaining risk is
   per-task yield, which is why it is measured per task by `tools/check_level1_yield.py`
   rather than assumed from one task.

### 8.1 Where the training frames actually come from

The LeRobot data in `playground/Datasets/LEROBOT_LIBERO_DATA` is not a conversion of the
official `libero_*_no_noops.hdf5`. The chain is:

```
LIBERO demo files
  -> OpenVLA regenerate_libero_dataset.py     (256x256, zero-valued no-op actions dropped)
  -> openvla/modified_libero_rlds             (RLDS)
  -> physical-intelligence/libero             (LeRobot v2.0, 1693 episodes / 273,465 frames)
  -> LEROBOT_LIBERO_DATA/*_no_noops_1.0.0_lerobot
```

273,465 frames is exactly the number in `configs/libero_pi05_ecsd.yaml`, which is what
pins this chain. Two consequences:

* `observation.state` is **float32[8]** (end-effector pose + gripper). The object poses
  and joint velocities exist only in the HDF5 `states` row, which is
  `sim.get_state().flatten()`. Nothing in the LeRobot dataset can restore a simulator.
* The 256×256 resolution and the no-op removal are OpenVLA's, not LIBERO's, so the
  *upstream of the upstream* is what has to be matched, not the official release.

Neither hub hosts the official one-file-per-suite `libero_*_no_noops.hdf5`:

| hub | what it has | usable? |
|---|---|---|
| ModelScope `liyixuan2026/libero_hdf5` | per-task HDF5, 128×128, **with** no-ops, empty `env_args` | no — different generation (89.2 vs 121.6 mean frames/episode) |
| ModelScope `a11111ad/openvla_modified_libero_rlds` | RLDS only | no — no MuJoCo state |
| HF `clip-rt/modified_libero_hdf5` | **per-task HDF5, 256×256, no-ops removed** | **yes — this is the source** |
| HF `yifengzhu-hf/LIBERO-datasets` | per-task HDF5, 128×128, with no-ops | no — same as ModelScope |

`clip-rt/modified_libero_hdf5` documents itself as the output of OpenVLA's
`regenerate_libero_dataset.py`, i.e. the immediate parent of our frames. It is per task
(~1.6-3.7 GB each, images included), so `resolve_hdf5_path` supports both layouts and the
per-task one is preferred when present. Only the tasks actually needed have to be fetched.

### 8.2 Measured: the mapping is `frame t ↔ states[t]`

`tools/verify_libero_state_alignment.py`, task `put the cream cheese in the bowl`
(39 demos / 40 LeRobot episodes), `libero_goal_no_noops`:

| gate | question | result |
|---|---|---|
| 1 · pairing | which demo is which episode | 36/39 match an episode by frame count; 3 demos have no length twin |
| 2 · frame↔state | is LeRobot frame `t` the same moment as `states[t]` | **5/5 aligned, offset 0**, contrast 1.91-2.28, residual MAE 2.57-2.90 |
| 3 · renderer | does this MuJoCo reproduce the recorded view | re-render MAE 3.34-4.22, `state_dim` 79 == HDF5 width |

So: **`frame t ↔ states[t]`, no offset, and the LeRobot frames are the 180°-rotated
renders** — the same `[::-1, ::-1]` the eval harness applies. Gate 2's residual (~2.6/255
≈ 1%) is the RLDS/LeRobot video re-encode, not misalignment.

Two things this measurement changed:

* **Length pairing alone is not a check.** On its own it paired 4 demos and got 3 of them
  wrong: several demos share a frame count with two or three episodes, so a greedy match
  picks arbitrarily. The wrong picks score MAE ≈ 11 against the HDF5's own frames; the
  right ones score ≈ 2.6. A factor of four — decisive, but only if someone looks. The tool
  therefore narrows by length and decides by pixels (`--pair-by pixels`, the default).
* **The HDF5 carries its own frames**, so gate 2 needs no simulator at all: it compares
  `obs/agentview_rgb[t]` against the LeRobot frame. Gate 3 (MuJoCo) only has to prove the
  renderer reproduces a view it did not record — which is exactly what camera/lighting
  perturbation depends on.

Unverified so far: the other three suites, and the wrist camera. The machinery is generic;
only the download is per-suite.
4. **Camera / lighting / background on *recorded* frames** (Level 2, re-render): needs the
   index above plus an EGL context per rendering process. Implemented and measured for
   *generated* episodes, which carry their own states (§12.2) — no HDF5 involved there.
5. **Data-layer migration**: `_perturb_examples` still runs inside `forward()` on PIL
   images. It should move to the dataset/online generator so the model only optimises.

## 9. Budget

Reproduce:

```bash
# 8x H800, 200 steps, measures distill_grad_ratio
bash scripts/cluster_train_pi05_pfsd.sh calibrate

# 8x H800, 30k steps.  sd_weight = 0.15 / distill_grad_ratio
bash scripts/cluster_train_pi05_pfsd.sh run --sd-weight 1.0 --run-id pfsd_w1.0

# paired-FM control: same sampler, same joint batch, no consistency term
bash scripts/cluster_train_pi05_pfsd.sh run --sd-weight 0 --run-id pfsd_w0
```

The arm being launched is a flag rather than an inherited `SD_WEIGHT`, so it appears in
the job log and in `ps` instead of depending on what the submitting shell happened to
export. Measured 8xH800 step time is 0.53 s at batch 4 (from the 30k ECSD run's
checkpoint timestamps), so one 30k arm is ~3-4 h and both arms fit in one night.

**A re-run of an existing `run_id` is a silent no-op.** `trainer.is_resume: true` means a
run directory that already holds a step-N checkpoint resumes at step N; with
`max_train_steps: N` the loop body never executes, the job exits 0, and nothing in the
log says so. Pass a fresh `--run-id` per attempt, or `-- --trainer.is_resume false`.

Hold **samples**, not steps: `8 GPUs x 4 x 30000 = 0.96M`, the same budget as the ECSD
arms. The joint batch doubles activations per step, so if batch 4 does not fit, halve it
**and** double `max_train_steps` (8 x 2 x 60000) — otherwise the new arm is compared
against the old one on half the data.

Before any Level-1/Level-2 data work, the state index has to be proven, not assumed:

```bash
export LIBERO_HOME=... MUJOCO_GL=egl
export PYTHONPATH="$LIBERO_HOME" LIBERO_CONFIG_PATH="$LIBERO_HOME/libero"

python tools/verify_libero_state_alignment.py \
    --hdf5-root    "$LIBERO_HOME/libero/libero/datasets" \
    --lerobot-root "$DATA_ROOT/libero_goal_no_noops_1.0.0_lerobot" \
    --task "put the cream cheese in the bowl" --episodes 5 --frames 10
```

`--offsets` must be passed as `--offsets=-2..2` (a leading `-` reads as a flag). It exits
0 only when the mapping is *pinned down*, 2 when the window carries no discriminating
power (not a pass), 1 when it contradicts, 3 when an input is missing.

Before the first real run, check that these three lines are present in the log:

```
[PI05Intent] consistency term restricted to the first 7 of 32 action channels
[PI05Intent] paired_flow_sd: weight = ..., joint_batch = True, ...
perturb_effective_rate: 1.0000   perturb_language_rate: <not 0 if language is enabled>
```

## 10. Result: the term changes the path, not the policy

Two 30k-step arms, `--sd-weight 1.0` and `--sd-weight 0`, same init and same data order
(`fm_clean` correlates **+0.977** per step across the two runs, so the comparison is paired
rather than independent), same sample budget, 6h28m each at 0.774 s/step, run in parallel.

The calibration reproduced on three independent measurements: `distill_grad_ratio` median
0.1482 (calibration run), 0.1467 (w=1.0) and 0.1470 (w=0), so `--sd-weight 1.0` is a 14.7%
share of the FM gradient against a 15% target.

Training, last third (steps 20000-30000), paired per-step difference ± standard error:

| | w=1.0 | w=0 | diff | t |
|---|---|---|---|---|
| `flow_gap` | 0.00014 | 0.00048 | **-69.6%** | **-2.25** |
| `fm_clean` | 0.00351 | 0.00309 | +13.6% | +1.66 |
| `fm_pert` | 0.00356 | 0.00311 | +14.4% | +1.63 |
| `clean_better` | 0.465 | 0.545 | -0.079 | -2.19 |

The term did what it is defined to do: residual disagreement between the two views fell
from 15.4% of the perturbed branch's loss to 3.9%. The price was a ~14% worse FM fit on
*both* branches (t ≈ 1.6, neither significant on its own), because the SD gradient enters
the shared trunk and drags the clean branch toward the perturbed one.

`clean_better` approaching 0.5 is a *consequence* of success, not a warning: once the
branches agree their errors are exchangeable, so the fraction must tend to one half. The
informative comparison is gap against loss, not the fraction on its own.

Closed loop, LIBERO, 50 trials x 40 tasks = 2000 episodes per arm:

| suite | w=1.0 | w=0 |
|---|---|---|
| libero_spatial | 492/500 = 98.40% | 491/500 = 98.20% |
| libero_object | 497/500 = 99.40% | 500/500 = 100.00% |
| libero_goal | 493/500 = 98.60% | 493/500 = 98.60% |
| libero_10 | 469/500 = 93.80% | 467/500 = 93.40% |
| **all** | **1951/2000 = 97.55%** | **1951/2000 = 97.55%** |

Identical to the episode. That is what §3 predicts: the consistency term has the same fixed
point as paired FM, so it cannot change what the policy fits, and on the distribution the
policy was trained on there is nothing left to change.

Evaluation noise was measured, not assumed: the same checkpoint evaluated twice during the
incident in §10.1 gave 1951/2000 and 1950/1999, so run-to-run spread on this protocol is
about one episode in two thousand.

Both arms also sit 0.65% below the 30k ECSD baseline (98.20%). At 2000 episodes the binomial
sd is 0.31%, so that gap is ~2 sigma: suggestive, not settled — and it is not attributable
to the consistency term, because the *control* arm carries it too. Paired FM without SD is
not an improvement over ECSD in-distribution either.

**What this run does not settle** is whether either arm is more robust. LIBERO sits at
98-99% per suite and has no headroom to show a difference. The arm was built for
distribution shift; LIBERO-plus is the measurement that can separate them. Until it is run
the honest summary is: the mechanism was verified, the optimisation claim holds, and the
behavioural claim is untested.

### 10.1 Two evaluations on one host silently score the same model twice

Recorded because the failure yields a *plausible number* rather than a crash. Both arms were
evaluated in the same minute on one host, so both wanted `127.0.0.1:6694-6697`. The first
arm's servers won the race. The second arm's four servers died with `bind: address already
in use` while its clients connected to whatever was listening — and the readiness probe
could not tell the difference, because it tested the *port* before testing our own process,
and a foreign listener satisfies it instantly while our own server is still loading its
checkpoint and therefore still alive.

The result read as a clean 97.55% against 97.55%. What exposed it was the request count:
every surviving server had served 1.98-2.05x the traffic of a single-arm evaluation, and the
dead arm's four servers had served zero. `ride_vla/serve.py` prints `socket.gethostname()`
before binding, which is what showed both processes on one host.

A guard that refuses to start when a port is already taken was written and then reverted at
the operator's request, so this trap is live: **give each evaluation its own `--base-port`,
and check that every server's request count is ~1x a single-arm run before believing a
comparison.** A collision that crashes is a nuisance; one that produces a number is worse
than either.

## 11. What this does not claim

* It does **not** claim to be the first dual-view flow-velocity consistency method
  (cross-view action consistency work predates it). The claim under test is narrower:
  online perturbation construction + valid action labels + physical-state expansion,
  integrated in one training pass.
* It does **not** claim an in-distribution gain, and there is none to claim: 97.55% against
  97.55% over 2000 episodes each (§10). A null on LIBERO is the expected outcome for an
  objective whose fixed point is unchanged, not a failed run.
* It does **not** claim the ECSD null results were caused by the EMA teacher. The 45%
  identity-pair rate (§6) is at least as good an explanation, and it is testable: this
  arm with a reviewed bank is the first run in which the language axis is live at all.

## 12. Level 1 is wired, and the simulator says why it used to produce nothing

§8 listed physical-state expansion as "needs a state index". That was wrong about the
blocker: `robot_init` needs no HDF5 at all — LIBERO ships 50 initial states per task in
`init_files/<suite>/<task>.pruned_init` (79-dim, exactly `sim.get_state().flatten()`), and
the reference end-effector path comes from the LeRobot dataset's `observation.state`. What
was actually missing was three defects in the rollout code, none of which announces
itself:

1. **The gripper convention was inverted.** The dataset stores `{0 closed, 1 open}`; the
   OSC controller takes `{-1 open, +1 close}`. `track()` passed the dataset value straight
   through, so the fingers were commanded closed at frame 0 and no grasp could ever happen.
   Measured in the simulator: `cmd=-1` → `robot0_gripper_qpos` 0.0392 (open), `cmd=+1` →
   0.0009 (closed); and replaying a demonstration with `1-2g` succeeds while `2g-1` and
   pass-through both fail. The conversion now lives in `dataset_space.py`
   (`dataset_gripper_to_sim`) and `reference_trajectory()` applies it, so
   `ReferenceTrajectory.gripper` is documented as **simulator** space.
2. **The tracking loop was under-gained.** A demonstration moves ~1.9 cm per step; a
   purely proportional loop with gain 1 trails it by **2.95 cm mean** and misses a 4 cm
   object, while gain 2.0 leaves **1.70 cm** and succeeds. `pos_gain` is now a parameter
   with that measurement recorded next to it.
3. **Init states were paired with demonstrations at random.** Which of the 50 shipped
   states did *this* demonstration start from is answerable by forward kinematics, and the
   answer is decisive: the matched state is **0.6 cm** from the reference start and a
   verbatim replay from it succeeds, while the same replay from an arbitrary draw does not.
   `pair_init_states_with_references()` now does that at load time, once per task.

With those three, measured through the real pipeline
(`tools/check_level1_yield.py`, `--variants 4 --layout-variants 2`, 128 px):

```
suite         task                                            robot_init   object_layout  pairs
libero_goal   put the cream cheese in the bowl                4/4 = 100%        0/2 = 0%  1
```

`object_layout` producing nothing is not a wiring bug. Moving an object by 3-5 cm and
translating the whole reference path fails (measured both for a global translation and for
a "only the post-grasp segment" translation), because the *approach* segment is
object-centric: it has to move with the object, and the segments have to be joined by a
connecting trajectory. That is MimicGen's construction, not one formula, and it is the next
piece of work (§8.3). The phase split itself is free: the gripper channel of the recorded
actions gives it exactly (`close@49, release@93` on the episode used above).

### 12.0 Yield is a property of the task type, not of the wiring

Three tasks per suite, three `robot_init` variants each, one matched pair, 96 px
(`--data-mix openpi_libero_all --tasks-per-suite 3 --variants 3`):

| suite | task | yield |
|---|---|---|
| libero_object | orange juice -> basket | 3/3 |
| libero_object | ketchup -> basket | 3/3 |
| libero_object | cream cheese -> basket | 3/3 |
| libero_goal | put the bowl on the plate | 3/3 |
| libero_goal | put the wine bottle on the rack | 3/3 |
| libero_goal | open the top drawer and put the bowl inside | **0/3** |
| libero_spatial | black bowl in the top drawer | 3/3 |
| libero_spatial | black bowl on the ramekin | 1/3 |
| libero_spatial | black bowl next to the cookie box | 0/3 (2/4 with two pairs) |
| libero_10 | three long multi-object tasks | **0/9** |

The split is by task type: single-object tabletop pick-and-place tracks the demonstration
and succeeds; pushing/pulling an articulated drawer and the long two-object LIBERO-10
compositions do not. Two consequences for the config, both of which the metric surface is
there to enforce:

* `share` must be set from a measured table for the tasks actually in the mix, not from the
  spec's 10%/10% starting point.
* a task with 0% yield does not fail — it silently leaves its slots filled with recorded
  data. `generated_sample_share` is the number that reveals it.

### 12.1 What enters the batch, and in which space

`OnlineStateSampler.substitute()` replaces at most `share` of a batch with episodes the
task's own predicate accepted, *before* the observation perturbation runs — physical state
first, then the observation pair, which is the order the method requires. The sample is
built by `example_from_demo()`, which maps both tensors into the loader's space:

* action: 6 OSC channels through `q99` (`2*(x-q01)/(q99-q01)-1`, clip ±2.2), gripper through
  the convention map then `binary`;
* state: the same, with the last channel (the negative finger) going through `(x > 0.5)`.

The statistics come from `dataset_statistics.json`, which every run directory already
contains. A run that enables the share without them is refused at startup rather than
training against an unnormalised chunk — the loader normalizes recorded samples and never a
dict handed straight to `forward()`.

Enable it with:

```yaml
framework:
  physical_state:
    share: 0.2                 # fraction of each batch
    mix: {robot_init: 1.0, object_layout: 0.0}
    statistics: <run_root_dir>/<run_id>/dataset_statistics.json   # or null to infer
```

then watch, next to the loss:

| metric | what it means |
|---|---|
| `generated_sample_share` | realised fraction of offered slots, not the configured one |
| `generated_demo_success_rate` | successful rollouts / attempted rollouts, per process |
| `generated_requested_share` | what was configured, so the two can be compared |
| `[state] ... by_source` in the pool stats | per-source yield, i.e. whether `robot_init` or `object_layout` is the one producing |

Before a share is chosen, measure the yield per task:

```bash
export LIBERO_HOME=... MUJOCO_GL=egl
export PYTHONPATH="$LIBERO_HOME:$(pwd)"

python tools/check_level1_yield.py --data-mix openpi_libero_all --tasks-per-suite 2 \
    --variants 4 --layout-variants 2
```

Exit 0 requires at least one task to produce a successful episode; a pool that cannot
produce is a configuration error, not a slow start.

### 12.2 Level 2 on generated episodes: camera, light, scene material

A recorded frame has no MuJoCo state, so it cannot be re-rendered — that is the one thing
that genuinely needed the HDF5. A *generated* episode does carry its states, so the whole
Level-2 family can be applied to it with no download at all:
`scene_renderer.LiberoSceneRenderer` applies a perturbation to `sim.model`, re-renders every
recorded state of a finished episode, and restores the model exactly (`restore()` is checked
to be bit-identical, or every later rollout in the process would be perturbed silently).

Measured with `tools/check_level2_render.py` at 224 px (MAE on 0-255, agentview /
wrist camera):

| category | knob | mild | moderate |
|---|---|---|---|
| camera | `cam_pos`, `cam_quat` (1-6 cm, 0.005-0.03 rad) | 7.8-15.5 / 33-38 | 15.6 / 50 |
| lighting | `light_diffuse`, `light_pos` | 8.2-11.3 / 6.9-9.8 | 23.5 / 22.1 |
| background | `mat_rgba` + drop `mat_texid` on non-task geoms | 19-32 / 14-24 | 51 / 39 |

and one extra render per frame costs **2.1 ms** against a 0.77 s step. Three design points
came out of the measurement, and each is a test:

* **A magnitude floor, not a range.** A multiplicative intensity drawn from `[0.85, 1.15]`
  lands near 1 often enough to produce MAE 1.9 — a second forward that trains nothing. The
  samplers now use deviations with a floor (`0.78-0.88` dim, `0.65-0.80` gain).
* **Brightening is off by default.** LIBERO's table is already near-saturated: 1.6-1.7x
  measured 2.8-4.4 MAE against 23.5 for the same draw dimming.
* **A textured material ignores its colour.** LIBERO's table carries `table_texture`, so an
  rgba-only change measured 0.4 MAE; dropping the texture takes it to 34.5. Hence
  `flatten_texture_prob: 1.0`, and hence `background` and `texture` are one category here —
  LIBERO-plus' own taxonomy merges them into a single "Background Textures" track.
* **The task's own objects are excluded by geoms**, not by a magnitude cap: the environment
  lists them (`env.env.objects`), so "protect the task-relevant region" is structural. On
  `put the cream cheese in the bowl` that protects 78 of 239 geoms.

The pair reaches training as `_paired_image` on the sample, and `_perturb_examples` uses it
in preference to a PIL draw, counting it through `PairedPerturbationSampler.note_prepaired`
so `perturb_effective_rate` does not silently ignore a growing share of the batch. Verified
end to end: a generated episode, its camera twin (MAE 12.3), and the resulting sample
(`state` in dataset space, `action` = normalized chunk with the gripper flipping 1 -> 0 at
the grasp).

### 12.3 Still not implemented

* **Per-phase object-layout retarget** (§8.3). Until it exists, `object_layout` keeps
  `share: 0.0`.
* **Camera / lighting / background on *recorded* frames**, which is the only remaining
  HDF5-dependent piece: it needs the LeRobot-frame -> original-state index (§8.1-8.2) and the
  per-task HDF5 download. The generated-episode path above covers the same perturbation
  family on the physical-state share, which is why it was built first.
* **Data-layer migration** (§8.5): `_perturb_examples` still runs inside `forward()`.

## 13. Launching the physical-state arm

The flags live in `scripts/cluster_train_pi05_pfsd.sh`; `share: 0.0` is the default and
leaves the previously-trained arms exactly as they were.

| flag | default | what it does |
|---|---|---|
| `--state-share F` | `0.0` | fraction of each batch replaced by a generated episode |
| `--state-mix SPEC` | `robot_init:1.0,object_layout:0.0` | split of that share; `object_layout` stays 0 until §12.3 |
| `--state-tasks N` | `2` | tasks per suite to generate from (`0` = every task in the mixture) |
| `--state-max-tasks N` | `8` | hard cap on simulator threads *per rank* |
| `--state-resolution N` | `224` | render size of the generated frames |
| `--state-statistics P` | run dir's own if present | `dataset_statistics.json` used to normalize generated actions |
| `--state-render SPEC` | `camera,lighting,background` | Level-2 re-render categories on generated episodes, or `none` |
| `--state-variants N` | `2` | independent re-renders carried per accepted episode (~440 ms and ~29 MiB each) |
| `--state-yield-check` | off | run `tools/check_level1_yield.py` first and abort if no task yields |

They are rendered into hydra overrides in `train_pi05_ecsd.sh` and echoed into the job log,
so the arm that ran is readable from the log and from the copied config:

```
physical_state: --framework.physical_state.statistics <...> --framework.physical_state.share 0.2 \
  --framework.physical_state.tasks_per_suite 2 --framework.physical_state.max_tasks 8 \
  --framework.physical_state.resolution 224 --framework.physical_state.mix.robot_init 1.0 \
  --framework.physical_state.mix.object_layout 0.0 \
  --framework.physical_state.render.category_probs.camera 1.0 \
  --framework.physical_state.render.category_probs.lighting 1.0 \
  --framework.physical_state.render.category_probs.background 1.0
```

```bash
# pilot: does the share actually fill?  (aborts if no task yields an episode)
bash scripts/cluster_train_pi05_pfsd.sh run --sd-weight 1.0 --run-id pfsd_state_s0.2 \
    --state-share 0.2 --state-tasks 2 --state-yield-check \
    --state-statistics "$RUN_ROOT_DIR/pfsd_w1.0/dataset_statistics.json" \
    --gpus 1 --batch 2 --max-steps 500

# full arm, same init/data/objective as pfsd_w1.0 plus the physical-state share
bash scripts/cluster_train_pi05_pfsd.sh run --sd-weight 1.0 --run-id pfsd_state_w1.0 \
    --state-share 0.2 --state-tasks 2 \
    --state-statistics "$RUN_ROOT_DIR/pfsd_w1.0/dataset_statistics.json"
```

Three things this setup makes explicit, each of which has already cost a run somewhere in
this project:

* **`--state-statistics` is required for a fresh run.** The trainer writes
  `dataset_statistics.json` into the run directory, so a run that has not started cannot have
  one; without it the generated actions would be normalized by nothing. The launcher refuses
  instead of guessing.
* **EGL is per rank, and so is the environment.** `train_pi05_ecsd.sh` exports `MUJOCO_GL=egl`,
  the vendor-json directory and `LIBERO_HOME` on `PYTHONPATH` when the share is on, and
  `PI05Intent` sets `MUJOCO_EGL_DEVICE_ID=$LOCAL_RANK` before the first context is created
  (MuJoCo reads it once). Eight ranks on device 0 would serialise eight simulators onto one
  renderer.
* **The sample budget changes meaning.** `8 x 4 x 30000 = 0.96M` samples is unchanged, but at
  `share: 0.2` only 0.77M of them are recorded LIBERO frames and 0.19M are generated. Those
  are *new* episodes, which is the point of the arm — but a comparison against `pfsd_w1.0`
  has to say so rather than claim "same data, different objective".

Watch, in the first hundred steps:

```
[state] physical_state: 8 task(s) per rank -> 8 simulator(s), share=0.20
[state] libero_goal/put the cream cheese in the bowl: 50 init states, 2 references,
        2 matched pairs (median |delta eef| = 0.6 cm)
generated_sample_share: 0.19   <- must approach --state-share, not 0
generated_demo_success_rate:   <- per process; 0.5 on this task
perturb_effective_rate: 1.0000
```

`generated_sample_share` well below the configured share means the pool is starving: fewer
tasks, a smaller `--state-share`, or a different task set (see the yield table in §12.0).

### 12.4 The first physical-state attempt: the data path worked, the step time did not

The first attempt (run id `pfsd_state_w1.0`, since deleted and the id reused) ran from 00:29 to
12:00 with `--state-share 0.2 --state-tasks 2` and was stopped at epoch 0.35 (~3k of 30000
steps). Everything the wiring is supposed to do, it did:

| metric | value | reading |
|---|---|---|
| `generated_sample_share` | 0.25 | the share was filled (0.2 quantizes to 1 of 4 slots) |
| `generated_demo_success_rate` | 0.67 | 8 tasks averaged, better than the 0.5 measured on one |
| `perturb_effective_rate` | 1.0 | every pair differs from its clean branch |
| `perturb_language_rate` | 1.0 | the language axis is live, unlike the 30k ECSD runs |
| `fm_clean` / `fm_perturbed` | 0.00239 / 0.00238 | the two branches are graded, not collapsed |
| `flow_gap` / `clean_is_better_frac` | 4.0e-05 / 0.50 | at the bf16 floor already, at 3k steps |
| `timing/model` | **8.48 s** | against **0.745 s** for the same arm without the share |

The step time is the reason it was discarded: 11x slower means 30000 steps is ~70 h instead of
6.5. The cause was in the pool's consumer, not in the objective: `sample()` popped an episode
off a queue and the caller used one frame of it, so every generated sample paid for a complete
rollout (1-2 s of simulator work, on the same CPUs as the training step, 8 threads per rank).

`OnlineDemoPool` now keeps accepted episodes resident and resamples them (§12.5). With
`capacity: 12` and 8 tasks that is up to 96 episodes per rank, ~9600 distinct start frames,
against ~30000 generated draws over the run — every frame is seen about three times, which is
the reuse §2.5 describes. What that buys and what it costs:

* **Unchanged**: the objective, the labels (actions actually executed, state/action from the
  same instant), the pair invariant (one physical state, one action chunk, two observations),
  the 80% recorded share, the optimizer, the step count.
* **Changed**: samples inside the generated share are correlated (same episode, different
  frames). The Level-2 variety that would otherwise drop with it is restored by
  `render.variants`: each accepted episode carries N independent camera/light/background
  re-renders and the sampler draws one per sample, so `capacity x variants x tasks` distinct
  perturbations per rank (12 x 2 x 8 = 192 by default) instead of one per episode.
  Measured cost of a variant: **440 ms per 100-frame episode** (both cameras at 224 px) and
  **28.7 MiB** of host RAM — paid once per accepted episode, in the producer thread.

### 12.5 The producer is throttled, so the simulators idle between refreshes

A pool that keeps replacing its resident set runs the simulator at full speed for the whole
arm, which is the CPU contention the first attempt measured. Two changes bound it:

* the hand-off queue is 4 deep, not `capacity` deep, so a satisfied pool blocks its producer
  instead of holding twice the resident set in memory and rolling out anyway;
* turnover is driven by the consumer: one resident episode is replaced every
  `refresh_every` training steps (default 500, i.e. 60 fresh episodes per task over a 30k
  arm, ~2 minutes of simulator time in total).

Both are pinned by tests: a full pool stops producing, and `refresh_one()` replaces exactly
one resident episode when a new one is waiting.

## 14. Producing the episodes offline instead of inside the training step

Both physical-state attempts paid for the coupling, and the second one still does: an
in-process producer means 8 MuJoCo environments, 8 Python threads and ~8.1 GiB of resident
images per rank, running next to the step that is trying to train. None of that has to be
true at the same time as training.

```
tools/generate_episodes.py   ->   one .npz per accepted episode   ->   framework.physical_state.cache
(EGL, rollouts, re-renders)      (proprio, actions, both cameras,        (arrays only: no EGL,
                                  each variant, manifest)                 no threads, no rollout)
```

```bash
# once, on any box with EGL -- this one, a workstation, a spare pod
export LIBERO_HOME=... MUJOCO_GL=egl PYTHONPATH="$LIBERO_HOME:$(pwd)"
python tools/generate_episodes.py --out "$RUN_ROOT_DIR/state_cache_v1" \
    --data-mix openpi_libero_all --tasks-per-suite 2 --episodes 12 \
    --variants 2 --resolution 224

# then train, with no simulator in the training process at all
bash scripts/cluster_train_pi05_pfsd.sh run --sd-weight 1.0 --run-id pfsd_state_cached \
    --state-share 0.2 --state-cache "$RUN_ROOT_DIR/state_cache_v1" \
    --state-statistics "$RUN_ROOT_DIR/pfsd_w1.0/dataset_statistics.json"
```

Measured on 2x A6000:

| | online pool | offline cache |
|---|---|---|
per substituted sample | one rollout, ~1-2 s of simulator work | **1.26 ms** (batch 4, share 0.25) |
process setup | 8 threads + 8 MuJoCo envs | **45 ms** to open |
resident memory per rank | ~8.1 GiB | ~1 GiB (16 episodes, LRU) |
training pod needs | EGL, robosuite, LIBERO, `MUJOCO_EGL_DEVICE_ID` per rank | nothing |
episode on disk | — | 22 MB at 128 px, ~60 MB at 224 px with 2 variants |
yield | implicit, never printed | the generator prints it per task and writes a manifest |

What does *not* change: the sampler contract. Same share accounting, same random frame from
an accepted episode, same variant draw per sample, same conversion into the loader's space
(`dataset_space.py`). The pair invariant is unchanged — one physical state, one action chunk,
two observations — because the generator stores the state and the command that produced it
together. What changes is *when* the rollouts happen, and that the set becomes fixed: a cache
is a dataset, so regenerating it is how you refresh it (`--overwrite`), and its manifest says
exactly what went in.

The yield table in §12.0 is what the generator turns from a measurement into a decision: a
task that produces nothing simply has no files, instead of a pool that keeps rolling out for
the whole arm. `give_up_after` (§12.5) remains for the online path.

## 15. Results: three arms, 10030 closed-loop episodes each

All three arms were trained from the same `pi0.5` start, same optimizer, same 30k steps,
and evaluated on the same 2000 LIBERO episodes and the same 10030 LIBERO-plus instances
(48 shards, one trial per instance, the LIBERO-plus convention).

> **Revised.** The Robot-Initial-States column below was measured by a client that erased the
> benchmark's perturbation (§16.2), so the LIBERO-plus totals in this section were inflated by
> ~3.4 points and the column itself was measuring a base scene. `pfsd_w0` and `pfsd_w1.0` have
> been re-measured on that track with the fixed client (§16.5); their totals here are the
> corrected ones. `pfsd_state_cached` has *not* been re-measured, so its total is left as it was
> and is marked accordingly — do not compare it with the other two.

| arm | objective | data | step | LIBERO | LIBERO-plus |
|---|---|---|---|---|---|
`pfsd_w0` | paired FM, **λ = 0** | recorded + online observation perturb | 0.774 s | 1950/2000 = 97.50% | 8491/10030 = **84.66%** |
`pfsd_w1.0` | paired FM + action-flow SD, λ = 1.0 | same | 0.754 s | 1951/2000 = 97.55% | 8494/10030 = **84.69%** |
`pfsd_state_cached` | paired FM + action-flow SD, λ = 1.0 | + 84 generated Robot-Init episodes (7 tasks, 20% of samples) | **0.48 s** | 1952/2000 = 97.60% | 8807/10030 = 87.81% *(Robot-Init column void, not re-measured)* |

Per track (successes / instances, Δ against `pfsd_w0`, two-proportion z-test):

| track | w0 | w1.0 | Δ | cached | Δ | p |
|---|---|---|---|---|---|---|
Camera Viewpoints | 1147/1599 = 71.7% | 1148/1599 = 71.8% | +0.1 | 1174/1599 = 73.4% | **+1.7** | 0.29 |
Robot Initial States | 972/1550 = 62.7% | 959/1550 = 61.9% | −0.8 | 1264/1550 = 81.5% *(void)* | — | 0.63 |
Objects Layout | 1333/1525 = 87.4% | 1338/1525 = 87.7% | +0.3 | 1338/1525 = 87.7% | +0.3 | 0.78 |
Light Conditions | 1120/1142 = 98.1% | 1129/1142 = 98.9% | +0.8 | 1121/1142 = 98.2% | +0.1 | 0.88 |
Language Instructions | 1360/1537 = 88.5% | 1364/1537 = 88.7% | +0.3 | 1359/1537 = 88.4% | −0.1 | 0.96 |
Background Textures | 1059/1076 = 98.4% | 1062/1076 = 98.7% | +0.3 | 1063/1076 = 98.8% | +0.4 | 0.46 |
Sensor Noise | 1500/1601 = 93.7% | 1494/1601 = 93.3% | −0.4 | 1488/1601 = 92.9% | −0.7 | 0.40 |
**All** | 84.66% | 84.69% | **+0.03** (p = 0.95) | 87.81% *(void)* | — | |

LIBERO, paired by `(suite, task, episode)`. The same 2000 keys exist in every arm, so this is
an exact McNemar:

| pair | both pass | both fail | A only | B only | p |
|---|---|---|---|---|---|
w1.0 vs state_cached | 1925 | 22 | 26 | 27 | **1.000** |

### 15.1 What this says

**The self-distillation weight does not change the policy.** w1.0 vs w0 is +0.31 pt over
10030 instances (p = 0.50), and every track moves by less than 1 pt except Robot Init
(+1.0) and Light (+0.8), both inside noise. This is the question §3.5 said the experiment had
to answer, and the answer is that the term — which costs a second forward per step — buys
nothing measurable in closed loop.

**The physical-state arm is exactly neutral, and on its own axis it is slightly worse.**
+0.01 pt overall (p = 0.98); Robot Init, the only axis it was given data for, moves
**−1.5 pt** (p = 0.28) while Camera moves +1.7 (p = 0.29). Object Layout moves +0.3 —
consistent with `mix.object_layout: 0.0` in this cache, i.e. the arm did what it was told and
that axis had no new data.

**Standard LIBERO cannot distinguish these arms at all** (McNemar p = 1.000, 27 vs 26
discordant episodes). That is expected: the perturbations change the marginals, not the
standard-task optimum. It also means the "LIBERO 97.5%" column carries no signal about
robustness and should never be quoted as evidence for it.

### 15.2 Why the generated data did not help, and what to check before training again

Three explanations, cheapest first. None of them requires another 4-hour arm to test:

1. **The labels may be off-distribution.** Generated episodes are retargeted replays: the
   recorded action is what the OSC controller commanded while tracking a reference derived
   from a demonstration, from a perturbed start. That is a valid action for the state, but it
   is *controller tracking* data, not demonstration data — likely higher jerk, different
   gripper dwell, larger corrections. Compare `|Δa|`, per-step jerk and gripper duty cycle
   between the cache and the recorded dataset (`episode_cache` + `dataset_space` are enough;
   no GPU). If the distributions differ, 20% of every batch is teaching a different motion
   style, which would explain Robot Init going backwards.
2. **Coverage is 7 of 40 tasks at 20% of the batch.** 84 episodes over ~10k frames, drawn at
   share 0.25 for 30k steps ⇒ each frame is reused ~3 times per rank. That is a very narrow
   slice of task space carrying a fifth of the gradient. Covering all tasks with fewer
   episodes each is the obvious alternative, and the cache makes it a 20-minute generation
   job rather than a training decision.
3. **The perturbation may be the wrong size.** `robot_init_scale: 0.15` rad is the same
   magnitude for every joint, while the Robot-Init track's own variation is larger and
   structured. Measure the track's actual initial-state spread (liberoplus init files, no
   simulator needed) and aim the generator's deviation at it instead of guessing.

The measurement resolution also needs raising before any of this is decidable: one trial per
instance gives ±2-5 pt per track, which is larger than every effect observed here. The Robot
Init track at 3 seeds (1550 × 3) would resolve ~±1 pt, and it is the only track where the
method has a specific claim.

## 16. The v2 arm, the corrected Robot-Init track, and a protocol caveat that swamps both

### 16.1 The arm

`pfsd_state_v2` is `pfsd_w1.0`'s objective (λ = 1.0) with the regenerated cache: 193 episodes
over 33 of 40 tasks (against 84 episodes over 7), generated at `pos_gain 1.0` so the labels sit
within 6% of the demonstrations' jerk instead of 26% above it, two Level-2 variants each. Same
start, same optimizer, same 30k steps, 0.47 s/step, `generated_sample_share` 0.25 throughout.

| arm | data | LIBERO | paired vs `pfsd_w1.0` |
|---|---|---|---|
`pfsd_w0` | recorded + observation perturb | 1950/2000 = 97.50% | — |
`pfsd_w1.0` | same, λ = 1.0 | 1951/2000 = 97.55% | — |
`pfsd_state_cached` | + 84 episodes / 7 tasks, gain 2.0 | 1952/2000 = 97.60% | 26 vs 27, p = 1.000 |
`pfsd_state_v2` | + 193 episodes / 33 tasks, gain 1.0 | **1955/2000 = 97.75%** | 25 vs 29, **p = 0.683** |

Standard LIBERO still cannot separate four arms that differ in objective *and* in a quarter of
their training data. That is the same conclusion as §15.1 and it stays a design prediction, not
a result: this suite has no room left to show anything.

### 16.2 The Robot-Init track was measuring a base scene, and fixing that moves it 21 points

`patches/starVLA-local-changes.patch` now keeps the robot's qpos from `env.reset()` on tasks
whose bddl ends in `_initstate_N`. Re-measured on all 1550 Robot-Init instances per arm, with
everything else identical:

| arm | old client (perturbation erased) | fixed client |
|---|---|---|
`pfsd_w0` | 1287/1550 = 83.0% | **972/1550 = 62.7%** |
`pfsd_w1.0` | 1302/1550 = 84.0% | **959/1550 = 61.9%** |

Two readings, both needed:

* **The old column was an artefact.** LIBERO-plus realises the track with 1000 registered
  `OnTheGroundPandaN` robot classes, each carrying its own `init_qpos` (max |Δq| per joint:
  median 0.201 rad, p90 0.344, max 0.472). The env wrapper maps `..._initstate_N` to that
  variant, but the init-file lookup strips `_initstate_N`, so `set_init_state(base_init[t])`
  wrote the standard pose over it and every instance of a task became the same base episode.
  Measured displacement of the start end-effector once the variant survives: 2.0-9.1 cm.
* **λ still does nothing** on the axis it was supposed to help: −0.8 pt, p = 0.63.

### 16.3 The evaluation protocol, stated once

LIBERO-plus's own README says the evaluation is "almost identical to LIBERO" and that the only
required change is `num_trials_per_task` 50 -> 1. So the protocol is LIBERO's, and the client here
matches `examples/simBenchmarks/LIBERO/eval_files/eval_libero.py` line for line except where the
benchmark's mechanics force a difference (below). Every reported number uses these settings:

| parameter | value | source |
|---|---|---|
trials per instance | 1 | LIBERO-plus README |
initial wait steps | 10, holding `[0,0,0,0,0,0,-1]` | LIBERO client |
max steps | 220 spatial/object, 300 goal, 520 libero_10, 400 libero_90 | LIBERO client |
seed | 7 (`np.random.seed` + `env.seed`) | LIBERO client |
action execution | the model's own chunk (8 actions) open-loop, then re-query | shared `ModelClient` |
preprocessing | `obs[::-1, ::-1]` 180° rotation, resize 224 | LIBERO client |
action normalization | un-normalized server-side with the training transform (`unnorm_key franka`) | this repo |
success | `env.step` -> `done` | LIBERO client |

One deviation, forced by the benchmark: `_set_init_state`. LIBERO-plus realises its Robot-Initial-
States track with 1000 registered `OnTheGroundPandaN` classes carrying their own `init_qpos`, and
its env wrapper maps `..._initstate_N` to that variant. Because the init-file lookup then strips
`_initstate_N`, the stock `env.set_init_state(initial_states[t])` writes the standard pose over the
variant and the track degrades into the base scene — which is exactly what our earlier table
measured (83-84% instead of 62%). The client therefore applies the benchmark's init state to
everything *except* the robot joints, which keep what `env.reset()` produced. Other tracks are
untouched (verified: identical state on a base-class task).

Two knobs exist and both default to the official behaviour: `--categories` (default: all seven
tracks) and `--action-chunk-size` (default 0 = the model's chunk). The chunk length is worth
stating because it is not free: on the 21 Robot-Init instances of `libero_object` 240-269 the same
checkpoint scores 16/21 = 76.2% with the model's chunk and 10/21 = 47.6% replanning every step.
Numbers from different chunk lengths are not comparable, which is also what LIBERO-plus's own issue
thread shows for pi0 (13.1% vs 17.3% on the Camera track at intervals 10 vs 5).

Run-to-run spread on that 21-instance slice is one instance (15 vs 16 of 21) because flow sampling
is not seeded per episode; the 1550-instance track is the smallest unit that means anything.

What may and may not be claimed with these numbers:

* **Internal comparisons are valid** — same client, same chunk, same success check for every arm,
  so w0 vs w1.0 vs the physical-state arms mean what §15 and §16.2 say.
* **Absolute numbers are ours, not the leaderboard's.** Published Robot-Init values run 3.5%
  (OpenVLA) to 46.2% (UniVLA) with pi0 at 6.0%; our 62% sits above all of them, on a π0.5
  fine-tune, and we cannot reproduce their harness byte for byte (chunk length, and whether their
  instance generation perturbs the robot the same way). Quote the relative result — 84% -> 62%
  from the start pose alone — and label the absolute one as "this protocol".

### 16.4 What the perturbation measurements say about the next cache

The generator perturbs arm joints uniformly with `robot_init_scale 0.15`: max |Δq| 0.15 rad, L2
median 0.227. The benchmark's variants are larger — median max |Δq| 0.201, p90 0.344 — so v2's
generated half of the batch covers the *mild* half of the track it is meant to prepare for. A v3
cache should use `--robot-init-scale 0.25`, and nothing else needs to change: coverage (33/40
tasks), label fidelity (jerk within 6% of the demonstrations) and the offline pipeline are
already where they should be.

### 16.5 v2 on all 10030 instances, and what three nulls add up to

`pfsd_state_v2` ran the full LIBERO-plus with the fixed client, so this is the first table in the
document where every column is measured the same way as its comparison. `w0` and `w1.0` are the
merged figures from §16.2 (their six unaffected tracks from the original run, the Robot-Init track
re-measured). Same 10030 instances per arm, one trial each, chunk of 8.

| track | w0 | w1.0 | v2 | v2 − w1.0 | p |
|---|---|---|---|---|---|
Camera Viewpoints | 1147/1599 = 71.73% | 1148/1599 = 71.79% | **1192/1599 = 74.55%** | **+2.75** | 0.079 |
Robot Initial States | 972/1550 = 62.71% | 959/1550 = 61.87% | 915/1550 = **59.03%** | **−2.84** | 0.106 |
Objects Layout | 1333/1525 = 87.41% | 1338/1525 = 87.74% | 1325/1525 = 86.89% | −0.85 | 0.48 |
Light Conditions | 1120/1142 = 98.07% | 1129/1142 = 98.86% | 1129/1142 = 98.86% | 0.00 | 1.00 |
Language Instructions | 1360/1537 = 88.48% | 1364/1537 = 88.74% | 1360/1537 = 88.48% | −0.26 | 0.82 |
Background Textures | 1059/1076 = 98.42% | 1062/1076 = 98.70% | 1059/1076 = 98.42% | −0.28 | 0.59 |
Sensor Noise | 1500/1601 = 93.69% | 1494/1601 = 93.32% | 1486/1601 = 92.82% | −0.50 | 0.58 |
**All** | 8491/10030 = 84.66% | 8494/10030 = 84.69% | **8466/10030 = 84.41%** | **−0.28** | 0.58 |

Fixing the Robot-Init column cost 3.4 points of the headline (88.11% -> 84.69% for w1.0) and in
doing so removed most of the anomaly: the previous table sat 8.5 points above the best published
LIBERO-plus total (OpenVLA-OFT+ at 79.6%), the corrected one sits 5 points above it, which is
plausible for a π0.5 fine-tune with a stated protocol rather than evidence of a broken harness.

Three things this table settles:

1. **The physical-state leg is null, and now on the axis it was built for.** v2 adds 193
   generated episodes over 33 of 40 tasks, with labels within 6% of the demonstrations' jerk
   (§16.1), and scores **−2.84 pt** on Robot-Init (p = 0.106) and −0.28 pt overall (p = 0.58).
   With the earlier arm (7 tasks, gain 2.0) at +0.01 pt overall, and the `cached` arm's
   Robot-Init column also pointing down, that is three attempts in the same direction: the
   generated data as currently produced does not teach the policy to recover from a displaced
   start. The likely reasons are unchanged from §15.2 and now measurable: 5x replay of a 33-task
   slice, and a perturbation (0.15 rad) milder than the benchmark's median variant (0.201 rad,
   §16.4), i.e. the training distribution covers the easy end of the test distribution.
2. **The distillation weight remains worthless.** w1.0 vs w0 on the corrected totals: +0.03 pt,
   p = 0.95. Four measurements (standard LIBERO p = 1.000, plus total p = 0.95, Robot-Init
   p = 0.63, and the earlier partial table) all say the second forward changes nothing.
3. **The only trace of a gain is on Camera Viewpoints**, where the two arms that trained with
   paired camera re-renders sit above the arms that did not: v2 +2.75 pt (p = 0.079) and `cached`
   +1.7 pt (p = 0.29) against their respective λ-matched baselines, same direction twice. That is
   the one hypothesis in this document with a signal behind it, and it matches the published
   Cross-View Action Consistency result — but two borderline comparisons are not a result, and the
   honest next step is a repeat with the camera track as the pre-registered endpoint, not another
   nine-hour full run.
