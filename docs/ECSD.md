# ECSD

Same-state observation pairs + clean EMA teacher + **A**ction-**E**xpert **F**unctional
**D**istillation, for pi0.5 on LIBERO / LIBERO-plus.

The hypothesis: a VLA's visual representation has to change when the camera, the light or the
background changes, but its *action decision* at the same physical state must not. So the two
things worth keeping equal across a pair are not the representations and not the predicted
actions -- they are what the teacher's own action expert decides after reading them. Demonstration
flow-matching stays the main loss; the distillation term is an addition, not a replacement.

Everything below is a frozen scope decision, a measured fact from a previous run, an
evaluation protocol, or a gate that must pass before compute is spent.

---

## 1. The objective: action-expert functional distillation (AEFD)

One physical state, two observations: clean `o_c` and perturbed `o_p`. The student sees the
perturbed one, the teacher the clean one, both at the same flow state `x_t` and time `t`.

```
student     z_S = E_S(o_p)              v_S     = D_S(z_S, x_t, t)     against u_t          (L_FM)
teacher     z_T = E_T(o_c)              v_T     = D_T(z_T, x_t, t)     no gradient, a target
cross       (teacher expert, student prefix)  v_cross = D_T(z_S, x_t, t)

L_AEFD = | v_cross - sg(v_T) |^2
L      = L_FM + weight * L_AEFD
```

`E` is the visual-language stack, `D` the action expert. The teacher's action expert is frozen,
but the gradient of `L_AEFD` flows back through it into the student's visual-language stack.

### 1.1 Why this and not the two obvious alternatives

**Hidden-state MSE** forces `z_S` toward `z_T`. Under a camera move that is the wrong requirement:
the representation *should* differ, and the loss spends its gradient suppressing a difference that
carries no error.

**Action consistency** (`|v_S - v_T|^2`) cannot separate two causes of the same number: a visual
condition that changed, and an action decoder that has not caught up. It also cannot be applied
before the student's decoder is worth comparing.

AEFD uses the teacher's existing decision function as the definition of which representation
differences matter. If two prefixes differ but the teacher's expert decodes the same action, the
term is zero and nothing is forced. If the perturbation changes the teacher's decision, the term
pushes exactly the conditioning that caused it. No new network, no sampled teacher actions, no
teacher-action filter.

### 1.2 The interface on pi0.5 is per layer, not a single vector

pi0.5 does not have a VLM followed by a DiT that can be cut in half. Its two towers run *jointly*,
layer `l` of the action expert attending over layer `l` of the visual-language stream and over its
own suffix tokens (prefix-LM: prefix tokens cannot see the suffix). So `z_S` is the stack of the
student's prefix hidden states at every layer, and the cross decode feeds the *teacher's* per-layer
norm, key and value projections with the *student's* layer-`l` states. Positions, padding and the
flow conditioning are the ones the student's own pass used.

Two facts make that exact rather than approximate, and both are asserted by
`tests/test_cross_expert.py` and measured on the 3.6b checkpoint by `tools/check_cross_expert.py`:

| claim | measured |
|---|---|
| the kept-prefix layer loop equals openpi's joint pass | bitwise equal (max abs 0.0) |
| that per-layer prefix cache equals openpi's own prefix cache | bitwise equal (max abs 0.0) |
| a cached decode equals the joint decode | no: bf16 accumulation order, max abs 6.3e-2 at mean abs 1.36 |

Because of the third row both sides of `L_AEFD` -- `v_T` and `v_cross` -- are computed through the
same cached decode. A difference loss must not contain a difference of its own plumbing; that is
what the 6.3e-2 would otherwise be.

---

## 1.3 Frozen scope

**In scope**

- Observation-only perturbation pairs on a shared physical state.
- Clean EMA teacher (EMA weights, clean observation).
- AEFD: the teacher's action expert decoding the student's prefix stack.
- Demonstration flow-matching as the main loss.

**Out of scope**

- Hidden-state / attention MSE between student and teacher.
- Sampling teacher actions on the training path (that was the previous objective, §3.5).
- Flow-trajectory contraction.
- RL.
- New physical-state generation.
- Language paraphrases.

---

## 2. Perturbation taxonomy

Share of perturbed samples.

| category | share | mechanism |
|---|---|---|
| camera | 50% | MuJoCo same-state re-render |
| lighting | 12% | MuJoCo same-state re-render |
| background | 10% | MuJoCo same-state re-render |
| sensor | 12% | image-domain op on the recorded frame |
| appearance | 6% | image-domain op on the recorded frame |
| combined | 5% | one re-render category + one image-domain op |

Camera is primary. camera / lighting / background are MuJoCo same-state re-renders;
sensor / appearance are image-domain operations on the recorded frame.

No language category: the verified paraphrase bank has 0 usable entries.

The table sums to 95%: the missing 5% is the language share this codebase does not
implement. `ecsd/data/pairs.py` renormalises the declared shares over the implemented
categories and reports the declared sum, so the log states what was drawn rather than
implying the table was drawn verbatim.

A worker without a simulator (`renderer=False`) redistributes the re-render mass onto the
image categories and reports `redistributed_mass`. It is never absorbed silently: a run
whose camera mass quietly became sensor noise looks like it trained camera robustness and
did not.

---

## 3. Measured facts

Previous runs, starVLA stack.

### 3.1 Same-state re-render fidelity and cost

MAE change of the frame under a same-state re-render at 224 px (mild settings). The 256²
numbers measured next to the renderer code are in `ecsd/data/render.py`; these are the 224²
ones the training pipeline renders.

| perturbation | MAE |
|---|---|
| camera (mild) | 7.8–15.5 |
| lighting (mild) | 8.2–11.3 |
| background (mild) | 19–32 |

One extra render at 224 px costs 2.1 ms (2.5 ms for both cameras at 256²), against a
0.77 s training step.

### 3.2 Renderer symmetry is mandatory

A re-render at the ORIGINAL camera pose differs from the recorded LeRobot frame by
MAE 3.34–4.22, i.e. 30–50% of a mild camera perturbation. Both branches of a pair must
therefore go through the same renderer.

### 3.3 State alignment

`frame t <-> states[t]` with offset 0 is verified on one task (5/5 frames; residual
2.57–2.90 is the video re-encode). The other three suites and the wrist camera are
unverified.

### 3.4 Frame orientation

LeRobot frames are the 180-degree-rotated renders. Any re-render must go through the same
`[::-1, ::-1]` + resize-with-pad preprocessing, or the pair carries a spurious rotation
difference.

### 3.5 Prior result: velocity-field distillation (the objective AEFD replaces)

Three arms at the training budget of §4.1, on the LIBERO-plus protocol set of §6:

| arm | LIBERO-plus | standard LIBERO |
|---|---|---|
| perturbed-SFT control | 84.66% | 97.50% |
| clean -> perturbed velocity-field distillation | 84.69% (p = 0.95) | 97.55% |
| + generated physical-state data | 84.41% | 97.75% |

Standard LIBERO: paired McNemar p = 1.000, 27 vs 26 discordant episodes. None of the three
arms separates from the control.

That arm distilled *sampled teacher actions*: the teacher ran a 10-step Euler sampler per row, an
acceptance filter kept 43% of the chunks, and the student regressed its velocity toward the kept
ones. AEFD asks the same teacher a cheaper and narrower question -- what does your action expert
decode from this representation -- and the control in this table is still the arm AEFD has to beat.

### 3.6 The only positive signal in the record

The two arms trained with paired camera re-renders sit above their baselines on the Camera
Viewpoints track: +2.75 pt, p = 0.079; +1.7 pt, p = 0.29. Same direction twice, neither
significant.

---

## 4. Performance budget

The code is written against this section.

### 4.1 Training

| item | value |
|---|---|
| target | 8 x A100-80G |
| steps | 30k |
| global batch | 32 (8 GPUs x 4) |
| precision | bf16 |
| state before activations | 43.2 GB: 7.2 weights + 7.2 grads + 14.4 AdamW + 14.4 float32 EMA shadow |
| prefix tokens per row | 784 (3 camera slots x 256 + 16 prompt, mask trimming off in training) |
| action-expert tokens per row | 8 |

One AEFD step is **one student joint pass with gradient + one teacher prefix pass without**, plus
two 8-token action-expert decodes. There is no action sampling on the training path: no Euler loop,
no noise seeds, no acceptance filter, and no host round trip in the step (the filter's `.cpu()` is
gone with it).

Measured, `tools/check_cross_expert.py`, one RTX A6000 48GB, B=4, horizon 8, the 3.6b checkpoint,
gradient checkpointing on:

| | s |
|---|---|
| student joint pass, forward + backward | 1.29 |
| teacher prefix pass + decode, `inference_mode` | 0.23 |
| peak allocated, one step | 22.1 GB |

So the distillation costs **+18%** over a plain paired-FM step here, against the ~9
trunk-equivalents of the K=8 sampled-chunk arm (§3.5) it replaces.

8xA100-80G is an estimate, not a measurement: the A6000 has 0.5x the bf16 throughput (155 against
312 TFLOPS dense) and 0.38x the memory bandwidth (768 against 2039 GB/s), so ~1.0-1.3 s/step
with the optimiser, the clip, the EMA update and the all-reduce on top -- ~9-11 h for 30k. The
first hundred steps replace that number.

| s/step, frozen teacher + joint batch (previous trainer) | 0.53 |
| s/step, paired-FM arms (previous trainer) | 0.774 |
| hardware, previous rows | 8xH800 |

### 4.2 Where the distillation's cost is

The teacher's pass is a prefix pass: the trunk on the clean view, no Euler loop. Its decode and the
cross decode are 8 suffix tokens through the action expert each, so together they are ~2/10 of what
one sampled chunk used to cost and the trunk dominates. What remains is unavoidable: the teacher
sees a different observation from the student, so the two prefixes cannot share a forward, and a
`no_grad` half of a graph cannot be fused into the other half.

The one place the step still touches the host is the metric line, which is `log_every` steps and
not per step.

### 4.3 Data path

Offline npz/JPEG cache costs 1.26 ms/sample, against 1–2 s for an in-process MuJoCo
rollout. The training process must never own a simulator.

### 4.4 Where the GPU is, and is not, the answer

Rendering is already on the GPU: `MUJOCO_GL=egl` runs `mjr_render` through OpenGL on the card,
so the 2.1 ms/frame is rasterise + readback, not software rendering.

MuJoCo Warp is not used, for four measured reasons: it needs `mujoco-core>=4.0` against
LIBERO's 2.3.7; its renderer is a ray tracer with its own materials and lighting, so the
*identity* re-render would no longer reproduce the recorded frame — and that reproduction
(MAE 3.34-4.22) is what makes a pair meaningful; a published LIBERO-on-Warp port reports a BC
policy at 42.5% against 50% on CPU, i.e. a 7.5-point fidelity tax; and physics is not the
bottleneck (1.26 ms/sample from the cache against a 530 ms step).

GPU JPEG decoding is available (`torchvision.io.decode_jpeg(..., device="cuda")` works per
image on torchvision 0.22.1+cu126) but its **fused batched** form aborts the process on this
build, and it would not pay anyway: the loader is 0.24% of the step. The cache therefore
stores frames already at 224 and already rotated, so the loader is `np.load ->
torch.from_numpy -> .cuda()` and openpi's own `preprocess_observation` does the normalisation
on the GPU. No CPU resize and no CPU decode in the training loop.

The GPU levers that do pay are the compile/bf16/DDP settings in §4.5, the fused mixed-dtype EMA
update (§4.1's 116.8 ms against 164.3 ms), and the fact that the step never leaves the card: no
sampler on the training path means no per-step host round trip.

### 4.5 The evaluation stack is frozen, and why

`robosuite==1.4.0` and `mujoco==2.3.7` are pinned by LIBERO-plus's own requirements, and the numbers
this project compares against -- the published table and our own 84.66% baseline -- were produced on
them. `ecsd/eval/libero_env.py` checks the pair at every `make_env` and refuses to run otherwise.

The pin is not conservatism. robosuite 1.4.0's `MujocoEnv.step` runs `sim.forward()` **inside** the
25-substep loop (`environments/base.py:388-392`); 1.5 removes that by default via
`lite_physics=True`, and its own release notes call it a simulation-speed improvement. Removing a
forward per substep changes the physics trajectory, and therefore the score. 1.5.2 additionally
requires `mujoco>=3.3,<3.10`, whose solver numerics differ from 2.3.7's.

That is also why the redundant `mj_forward` in §4.4's profile stays: it is 9.1 ms of a 27 ms step,
it is the single biggest line item, and "fixing" it is a version bump that moves every number in the
table. Speed here comes from processes -- same arithmetic, more cores -- not from the stack.

### 4.5 GPU simulation: available, fast, and not admissible for a reported number

The simulator loop *can* run on the card. What exists, as of 2026:

| thing | what it is | status |
|---|---|---|
| MuJoCo Warp (MJWarp) | MuJoCo rewritten in NVIDIA Warp, MJX API, batch physics + a ray-traced batch renderer | maintained by DeepMind + NVIDIA |
| `mujoco.mjx` with `impl="warp"` | the official MJX entry point; batch rendering is documented there | current |
| Madrona-MJX | the previous batch renderer used by MuJoCo Playground | deprecated in favour of MJWarp |
| `poad42/libero_mjx` | all 130 LIBERO tasks already ported to MJWarp, CPU and GPU eval paths | third party |

The LIBERO-specific number is the interesting one: **17,137 env-steps/s at 2,048 worlds on one
16 GB consumer card, against 38 env-steps/s for CPU robosuite** -- 450x. At that rate the 10030
LIBERO-plus instances (~2.5M env steps) are minutes of physics, not the ~19 CPU-hours measured
here.

Two things stop it from replacing this harness, and both are stated by the maintainers rather than
inferred. The renderer is **lower fidelity by design** -- "our goal when we originally built the
renderer was to create a high throughput but lower fidelity renderer ... you can train vision-based
policies fast and iterate quickly" -- so the pixels a policy sees are not the pixels MuJoCo's
rasteriser produces, and this project's whole pair construction is calibrated against that
rasteriser (a re-render at the *original* camera already differs from the recorded frame by MAE
3.34-4.22). And the port's own report is a measured fidelity tax: a BC transformer scores **42.5% on
Warp against 50% on CPU**, and "without the renderer fixes it scores 0%".

So the rule is not "no GPU simulation", it is **which number is being reported**:

* headline LIBERO-plus numbers, and anything compared against the published table or against this
  project's own 84.66% baseline -- CPU harness, MuJoCo 2.3.7, the rasteriser. Not negotiable;
* internal sweeps where every arm runs in the *same* harness (ablation grids, seed studies, teacher
  audits at scale) -- a GPU harness is admissible, because the comparison is internal and the
  fidelity offset cancels. It needs its own validation first: re-score one checkpoint in both
  harnesses and report the gap, the way the port above did.

The cheap lever for the CPU harness remains process parallelism (one environment per core); the
profile in §4.4 is why: 53% of a step is MuJoCo on the CPU, 15% is pixel readback, 30% is
robosuite's own Python, and none of it is replaced by making the physics kernel faster.

### 4.5 Traps already paid for

| trap | consequence | rule |
|---|---|---|
| trimming the unused third camera slot during training | dynamo guards fail, every step recompiles at 43–93 s/step | keep the trim OFF during training |
| `torch.compile` re-tuning | wasted setup time | compile once, `max-autotune` is not worth it |
| optimizer / DDP wiring | throughput loss | fused AdamW + DDP `static_graph` |
| silent loader stalls | unattributable slowdown | log `data_s` / `compute_s` / `wall_s` per step |

---

### 4.8 Track coverage: every cell executed

`--per-track 4` on all four suites is 28 units and 112 instances, four in each of the 28
(suite, track) cells. `pi05_libero_finetuned_quantiles_v044`:

| suite | rate | background | camera | language | light | layout | robot-init | sensor |
|---|---|---|---|---|---|---|---|---|
| libero_spatial | 28/28 100% | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| libero_object | 26/28 92.9% | 4/4 | 4/4 | 3/4 | 4/4 | 4/4 | 3/4 | 4/4 |
| libero_goal | 21/28 75.0% | 4/4 | 4/4 | 3/4 | 4/4 | 0/4 | 2/4 | 4/4 |
| libero_10 | 14/28 50.0% | 2/4 | 0/4 | 2/4 | 4/4 | 2/4 | 4/4 | 0/4 |
| **all** | **89/112 79.5%** | 87.5% | 75.0% | 75.0% | 100% | 62.5% | 81.2% | 75.0% |

What it verifies is coverage, not precision: every cell has four samples, so a per-cell number is
+-25 points. The value is that every camera, robot-init, language, lighting, layout, background and
sensor path runs, including the Robot-Initial-States branch that had never executed at all, and that
the aggregate lands where a finetuned pi0.5 should (~84% published).

Cost on this box, 2xA6000 x 4 envs: 108 instances in 26 minutes, i.e. 14.4 s per instance effective.
The full 10030 is therefore ~40 hours here and belongs on the 8xA100 target instead.

Two silent failures showed up while producing this table, both in the harness rather than the model:

* `suite_registry()` built *every* benchmark suite to swallow a print, and this LIBERO-plus has no
  `libero_100` (it is `libero_10`), so every worker died before the first episode. Narrowed to the
  suite asked for.
* One unit was lost to an EGL teardown and the retry that was meant to fill it exited 0 having
  claimed nothing: the dead worker's claim was still inside the one-hour lease, so it looked busy to
  every peer. Claims now record host and pid; a dead pid is stale at once.

### 4.7 Watching and resuming a long run

`aggregate` refuses a gap on purpose -- a suite that lost a range would report a rate over whatever
finished -- so a four-hour run needs a separate way to say where it is:

    python -m ecsd.eval.libero_plus --out runs/eval --progress      # units done, never raises
    python -m ecsd.eval.libero_plus --out runs/eval --report-only   # the real numbers, gap = error

The full benchmark is 10030 instances (spatial 2402, object 2518, goal 2591, 10 2519) over seven
tracks, cut into 1005 units of 50. Units are claimed with `O_EXCL` and expire by age, so a killed run
is resumed by repeating the same command; a finished unit is never recomputed.

### 4.6 The client is verified against a trained checkpoint

`pi05_libero_finetuned_quantiles_v044` scores **20/20 (100%)** on twenty `libero_goal` instances of
the Background-Textures track, which is the first end-to-end number this harness has produced.

Getting there found four defects, all silent:

* `wand.api` has to be imported before torch. LIBERO's `env_wrapper` imports it unconditionally for
  a segmentation renderer this client never uses, and after torch loads its own libstdc++/CUDA
  libraries that `dlopen` fails -- wand then reports "MagickWand shared library not found" and lists
  every path it tried, none of which is the problem.
* The instruction comes from the base bddl while the instance *name* keeps its `_view_..._initstate_N`
  suffix, which LIBERO-plus's wrapper parses and strips itself.
* The start state has to come from the benchmark registry (`get_task_init_states(task_id)[0]`, one
  trial per instance). Without it every episode starts from a default reset pose: 0/2 where ~98% was
  expected.
* **No gripper remap.** The openpi LIBERO dataset is already in the controller's `OSC_POSE` space --
  its gripper quantiles are -1.0/0.919, not the 0/1 of a `{0=closed, 1=open}` dataset. Flipping it
  mapped a closed command to ~+3, which the controller clamps to +1 and so still closes: the sign
  survived the clamp and hid the error while destroying every magnitude in between. This was the
  difference between 0/4 and 20/20.

## 5. Repository layout and status

| path | contents |
|---|---|
| `ecsd/data/space.py` | q99 + gripper convention |
| `ecsd/data/index.py` | LeRobot-frame <-> MuJoCo-state index |
| `ecsd/data/render.py` | same-state re-render |
| `ecsd/data/cameras.py` | camera ranges |
| `ecsd/data/pairs.py` | perturbation taxonomy |
| `ecsd/data/cache.py` | offline episode cache |
| `ecsd/eval/workqueue.py` | unit cutting, atomic claims, resume, aggregation |
| `ecsd/eval/libero_env.py` | LIBERO episode, identical to openpi's client |
| `ecsd/eval/libero_plus.py` | one command, one worker per card, no shards |
| `tools/verify_state_alignment.py` | frame / state alignment check |
| `tools/check_render.py` | same-state re-render check |
| `tools/check_egl.py` | EGL availability check |
| `tools/check_cross_expert.py` | cross-decode equivalence + the step's cost, on the 3.6b checkpoint |
| `ecsd/flow.py` | the joint layer loop, the prefix cache, the cross decode |
| `ecsd/model.py` | the model, its inputs, the sampler evaluation uses |
| `ecsd/train.py` | the objective, the EMA teacher, DDP, gradient-share calibration |
| `ecsd/filters.py`, `ecsd/audit.py` | Gate B: the teacher conditional-distribution audit (§8) |
| `tests/` | numpy tests, and GPU tests where the arithmetic is the card's |

One venv: `third_party/openpi/.venv`, from the pinned submodule's lock. `scripts/setup.sh`
creates it and refuses to run on a dirty submodule; a slow github is handled with a git url
rewrite (`GITHUB_MIRROR`), never by editing a tracked file inside the checkout.

**Not written:** a standalone policy server. Evaluation loads the checkpoint in-process, one model
per card (§7); a server was measured to buy nothing there.

---

### 6.1 The input contract: the state is prompt tokens, not a tensor

pi0.5 has no `state_proj`: `pi0_pytorch.py:107` builds it only when `not pi05`, and `embed_suffix`
reads `state` only in that branch. The only path for proprioception is the discretised
`Task: ..., State: <32 slots>;\nAction:` block that `PaligemmaTokenizer` writes into the prompt, so
`discrete_state_input` must be **on** on both sides -- the model config and the tokenizer.

openpi's own `pi05_libero` entry sets it to `False`, which makes the policy proprio-blind: zeroing
the state leaves the predicted chunk bit-for-bit identical. Measured on the released checkpoint
(`pi05_libero_v044`) over the 112-instance coverage protocol of §7:

| prompt holds the state | success | Robot-Initial-States | Camera Viewpoints |
| off (openpi's entry) | 80.4% | 81.2% | 68.8% |
| **on** | **84.8%** | 81.2% | 81.2% |

84.8% is the published band for this checkpoint (85.7%, of which Camera 75.4 and Robot 77.5 are the
two axes a proprio-blind policy loses most on). Every checkpoint this repository trains or evaluates
now records `input_contract.discrete_state` in `aefd.json`; a checkpoint trained with the flag off
must be evaluated with `--no-discrete-state`, or the eval feeds a prompt format the weights never
saw.

## 6. Interfaces between the pieces

A batch is a plain dict of numpy arrays, first dimension B. Nothing downstream re-derives it,
re-checks it or repairs it.

| key | shape / type | space |
|---|---|---|
| `images_clean` | (B, 2, 3, 224, 224) uint8 | identity render of the sample's own state |
| `images_perturbed` | (B, 2, 3, 224, 224) uint8 | the same state under the drawn perturbation |
| `state` | (B, 8) float32 | dataset space, the one `pi05_libero` was trained on |
| `actions` | (B, 8, 7) float32 | q99-normalised, gripper binary |
| `prompt` | list[str], len B | the task instruction |
| `meta` | list[dict], len B | suite, task, episode, frame, category, severity |

Camera order is `agentview`, `robot0_eye_in_hand`. Both branches are rotated 180 degrees and
resized-with-pad to 224 exactly as the evaluation client does it; a pair that skips that on one
side carries a spurious 180-degree difference.

Teacher sampling returns `(B, K, 8, 7)` in the same normalised space, from **one** forward over
a batch of `B*K`, never K sequential calls. The acceptance filter returns `(B, K)` bool. Neither is
on the training path any more -- they are Gate B's tool (§8).

The trainer's own two interfaces, both reached through this batch dict:

| call | returns |
|---|---|
| `ecsd.model.VelocityNet(student)` | `v_S`, the `depth + 1` prefix states, the prefix pad masks |
| `ecsd.flow.cross_velocity(teacher, states, pad, x_t, t)` | `D_T(z_S, x_t, t)` |

Both models read one flow state per row, drawn the same way openpi's own forward draws it
(`sample_noise` / `sample_time`), so the three decodes of a row are the same function evaluated at
the same point.

**No fallbacks.** A contract that can be broken is broken at its producer. If a sample could
arrive without a paired view, the cache builder is wrong and fails; the trainer does not branch
on it, log a fallback, or degrade to the clean branch. The one place a rate is still reported is
`perturb_effective_rate`, because a silently ineffective perturbation is a property of the data,
not an error in the consumer.

## 7. Evaluation protocol (LIBERO-plus)

| item | value |
|---|---|
| trials per instance | 1 |
| instances | 10030 (spatial 2402 / object 2518 / goal 2591 / libero_10 2519) |
| tracks | 7 |
| `num_steps_wait` | 10 |
| seed | 7 |
| `unnorm_key` | franka |
| preprocessing | 180-degree rotation, resize 224 |
| execution | model chunk of 8 executed open-loop |

One required deviation: the Robot-Initial-States track uses 1000 `OnTheGroundPandaN`
classes with their own `init_qpos`, so the init-file lookup must keep the robot qpos from
`env.reset()`. The stock client erases the perturbation and inflates that track by
~21 points.

One command, no shard arithmetic:

```bash
python -m ecsd.eval.libero_plus --ckpt "$CKPT" --libero-plus "$LIBERO_PLUS" \
    --gpus 8 --out runs/eval
```

Each worker owns one card, one model copy and its own simulators, and calls the policy in-process:
there is no policy server, no port, no batching window and no IPC on the request path. That is not
a simplification for its own sake. Per-GPU throughput is set by the MuJoCo+EGL env step, and with
six clients per GPU the server's mean batch stayed at 1.0 -- requests arrive ~500 ms apart and a
15 ms window never collects two. A server buys batching that does not happen and pays a
serialisation hop per query.

Work is cut into units of ~10 instances and claimed from a shared queue
(`ecsd/eval/workqueue.py`, atomic `O_EXCL` claims, no coordinator, claims expire by age). The
previous protocol gave each GPU one contiguous range, and because a failing episode runs to the
suite's step cap the cost per task spans two orders of magnitude: a 10030-instance run was held
open by one 210-task range at 161 s/task (9h25m) while the median worker finished in 2 h. With
units, the tail is one unit of the slowest task (~27 min) and the unit size is the only knob.

---

## 8. Gates

Execution order: **A, then C, then D.** Gate B (§8.1) is no longer on the path: it audited
sampled teacher chunks, and AEFD samples none. It stays in the record because its finding is what
makes AEFD reasonable at all -- the teacher's conditional action distribution has real temporal
structure (jerk gain 10.56 against 19.63 for matched-magnitude noise, p = 5e-05), so its action
expert is a decision function worth querying, which is the premise of the cross decode.

### Gate A — paired-data audit

- State identity: both branches share one physical state.
- Action labels unchanged across the pair.
- Visibility of the task-relevant region under the perturbation.
- 180-degree consistency.
- Effective perturbation rate (realized, not nominal).
- Unseen camera range held out.

### Gate C — implementation + short run

- Teacher has no grad: every parameter of the EMA copy has `requires_grad=False`, and a backward
  through both terms leaves `parameter.grad is None` on all of them.
- EMA update correct.
- The cross decode is *openpi's* decode: the kept-prefix loop and the per-layer prefix cache both
  match openpi bitwise on the 3.6b checkpoint (`tools/check_cross_expert.py`), and the cached
  and joint decodes differ only by bf16 accumulation order (max abs 6.3e-2 at mean abs 1.36) --
  which is why both sides of `L_AEFD` use the cached one.
- AEFD produces gradient: some prefix state of the student receives it, and the teacher gets none.
- `L_AEFD` is exactly zero when the two decodes agree, and invariant to a shift applied to both.
- Action normalization identical between student and teacher.
- Gradient-share calibration (`--calibrate-grad-share`): AEFD and FM enter the same parameters, so
  the weight is set from measured gradient norms, not from loss magnitudes.

### Gate D — full comparison runs

Only after A and C pass.

---

## 8.1 Gate B, measured (the previous objective's audit)

`pi05_libero_finetuned_quantiles_v044` as the teacher, 64 states drawn from the dataset it was
trained on, 8 noise seeds each, horizon 8, 10 Euler steps. Final report:
`runs/gate_b_v044_chunkcal.json`.

| | teacher | `a* + eps` control | iid reference |
|---|---|---|---|
| accepted by the filter | 43.0% | 99.8% | |
| diversity before -> after | 0.222 -> 0.137 | 0.191 -> 0.190 | |
| states with >= 2 accepted | 32/64 | 63/64 | |
| **jerk gain** | **10.56** | **19.63** | 20.0 |

Paired over 32 states: mean(control - teacher) = +17.6, one-sided sign-flip permutation
**p = 5e-05**, which is the resolution of 20000 permutations -- every pair went the same way.
**Continue.**

The statistic is the one that survives magnitude matching: the control is iid Gaussian with the
teacher's own across-seed sigma (~0.025 per channel), so by construction it has the same spread and
cannot be separated by level variance or diversity. What it cannot have is temporal coherence, and
that is where the teacher is far from iid -- its across-seed variation is *smoother* than independent
noise of the same size (10.6 against 20), which is what a conditional action distribution with real
structure looks like.

### The calibration was measuring a different random variable

`check_demo_compat` decides a chunk by its **worst** step, but the threshold was read off the
distribution of *single* step distances at the 0.95 quantile. Those are different random variables: a
0.95 per-step bound applied to a max over 8 steps admits roughly `rate**8` of chunks, so a
0.95-quantile threshold accepted only 16.8% of the teacher's chunks. With the population measured the
way the check is applied -- `max` over 8-step windows, then the 0.95 quantile -- the threshold is
0.520 instead of 0.339, acceptance is 43%, paired states 32 instead of 13, and the p-value improves by
an order of magnitude. The teacher's numbers (jerk gain 10.56, diversity 0.222) do not move: only how
much of them survives the filter does.

### Why the gripper left the range check

With the gripper range-checked *every* out-of-range rejection was the gripper (233 of 512 teacher
samples; the six continuous channels 0 of 512). Its demonstration sits on the controller's own bound,
so the teacher's excursions land one step past it, and `OSC_POSE` clips them to +-1 -- the same
checkpoint scores 20/20 through that clip. The gripper keeps the phase check, which is the check whose
semantics it has.

### Two silent defects the audit had

* `DatasetSpace` was written for a `{0=closed, 1=open}` gripper and flipped it, so a legal closed
  command un-normalised to +3 and *every* teacher sample failed the range check at rate 0.0. Gate B's
  stop rule then fires with zero paired states -- a false negative manufactured by the audit tool.
* The control perturbed all seven channels. The demonstration's gripper sits on the bound, so matched
  noise there is out of range by construction: the control was rejected 100%, nothing was paired, and
  the test was unpowered.

### Yield, and what it cost the old budget

43.0% of teacher samples passed, applied to 25% of rows at eta = 0.2, so the teacher's real share of
the gradient was **2.2%**, not the 5% that eta alone suggests -- against a 4x step (§4.1). That
mismatch is one of the reasons the objective changed: AEFD puts the teacher in every row's
gradient, at +18% of a paired step.

## 9. Stop condition

The previous objective's stop condition (teacher samples indistinguishable from demonstration plus
matched-magnitude noise) no longer applies: nothing is sampled.

What replaces it is two checks before any comparison run is launched, and both are cheap:

1. **The cross decode is exact.** `tools/check_cross_expert.py` must report
   `loop_vs_openpi_bitwise` and `cache_vs_openpi_cache_bitwise` as true on the checkpoint being
trained, and it must report a non-zero gradient on the student's prefix states and zero on the
teacher's parameters. If either fails, the term would be measuring a plumbing difference and the
run does not start.
2. **The gradient share is calibrated.** `--calibrate-grad-share N` over the first N batches must
   give a finite `aefd_per_demo`; the weight is then set from that ratio, not from the loss values.

The scientific stop condition stays what §3.5 measured: the arm is compared against the
paired-FM control at the same budget, on the §7 protocol. AEFD has to separate from that control;
the previous distillation arm did not (84.69% against 84.66%, p = 0.95).
