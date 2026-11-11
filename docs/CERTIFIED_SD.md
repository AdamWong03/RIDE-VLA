# Certified self-distillation

Status: **implemented, unit-tested, and the data path exercised in real LIBERO with a stand-in
policy. Not yet run with a real teacher, not yet trained, no result exists.**

Config: `configs/libero_pi05_certified_sd.yaml` · Code: `ride_vla/frameworks/pi05_intent.py`
(`train_variant: certified_sd`), `ride_vla/data/{sim_adapter,teacher_rollout,camera_families}.py`,
`CertifiedStateSampler` in `episode_cache.py` · Tests: `RIDE_VLA/tests/test_certified_sd.py`

## 1. The idea

A teacher only adds something when it knows what the labels do not. On a recorded frame it
does not: the demonstration's action is already there. At a start no demonstration ever visited
there is no label at all, so that is where the teacher is needed.

1. The frozen teacher attempts perturbed starts under the **standard camera**.
2. The task's own predicate decides which episodes count. Only those become data.
3. Each stored state is re-rendered under other cameras, lights and backgrounds. Same state,
   same action, different picture: an exact pair, with no assumption about equivalence.
4. The student learns those states from its own view, alongside the recorded demonstrations.

## 2. Generating data

| layer | what varies | where |
|---|---|---|
| start | per-joint offset `U(-σ, σ)`, σ ∈ {0.05 … 0.25}, starts that collide are discarded | `LiberoAdapter.perturb_robot` |
| layout | every free object moved horizontally by 0.5r–r, r ∈ {0.03, 0.06, 0.10} m (≤ 0.05 for `libero_spatial`); layouts where an object does not stay put are discarded | `LiberoAdapter.perturb_objects` |
| sampler | prior scale τ: `noise = τ·N(0, I)`, raised only after a whole τ wins nothing | `attempt_instance`, `PI05Intent.predict_action` |
| coverage | one bucket per task and magnitude, with a quota and an attempt cap | `BucketPlanner` |

Each start is tried K times per τ (default 3), so every stored episode knows `wins/K`.

The rollout follows the evaluation client: chunks of 8 executed open loop, 10 settle steps, the
same image rotation and resize. Camera moves use the benchmark's three families at narrower
ranges, so what lies beyond them measures extrapolation, and they never move the wrist camera.

## 3. Training

Each batch: 4 demonstrations + 4 rollout frames per device. One flow draw `(ε, t)` is shared.

```
demonstration ──────────────┐
                            ├─► student θ ─► v_S ─► MSE to target ─► gradient to θ only
rollout frame, student view ┘

rollout frame, standard view ─► frozen teacher ─► v_T (no gradient)
```

| rollout sample | target on the 7 real action channels |
|---|---|
| τ = 1, K of K succeeded, teacher id matches this run | `v_T` |
| anything else | `u = ε − a_successful` |

`v_T` is the teacher's *average* behaviour, failures included. Where every unmodified repeat
succeeded, the successful actions come from that same distribution and `v_T` is a lower-variance
target for the same thing. Where some failed, `v_T` would point back at what selection discarded,
so the sample keeps the action that worked. Padded channels always keep the flow label, so one
MSE covers everything and no weight sits between the terms.

The student view is the standard one 40% of the time, because the Robot-Init track is tested
under the standard camera. Of the rest, 70% are re-renders and 30% go through the PIL sampler
(sensor noise, appearance, verified paraphrases).

The teacher is frozen for the whole run. It has to remain the checkpoint whose rollouts were
certified, so `update_ema` is a no-op on this path.

## 4. Running it

```bash
# once: make the *trained* teacher servable. It must be a checkpoint that can do the task --
# the pipeline certifies its completions, so a checkpoint that cannot complete rollouts
# certifies nothing. The release conversion (`$PI05_CKPT`) is a training initialisation, not a
# policy: measured 0/10 on LIBERO-spatial, against 10/10 for a 30k fine-tune from it.
python tools/prepare_teacher_run.py --checkpoint $RUN_ROOT_DIR/pfsd_w0/checkpoints/steps_30000_pytorch_model.pt \
    --template-run $RUN_ROOT_DIR/pfsd_w0 --out $RUN_ROOT_DIR/teacher_gen1

# measure what the teacher can do (writes no episodes)
bash scripts/generate_certified_cache.sh --ckpt $TEACHER --teacher-id gen1 --out $C/probe \
    --probe --repeats 5 --taus 1.0,1.5 --quota 20
python tools/summarize_teacher_probe.py --out $C/probe

# generate, then train both arms
bash scripts/generate_certified_cache.sh --ckpt $TEACHER --teacher-id gen1 --out $C/gen1
bash scripts/train_pi05_certified.sh --arm teacher --cache $C/gen1 --teacher-id gen1 \
    --statistics $STATS --run-id csd_gen1_teacher
bash scripts/train_pi05_certified.sh --arm label --cache $C/gen1 --teacher-id gen1 \
    --statistics $STATS --run-id csd_gen1_label
```

Before the real run, `--smoke` (added to either training command) does 20 steps on one card with
a frozen backbone. It is the first time the real model goes through this branch.

Give concurrent evaluations distinct `--base-port`s (`docs/PAIRED_FLOW_SD.md` §10.1).

Watch in the first hundred steps: `trust_frac`, `teacher_label_gap`, `clean_view_frac` near 0.4,
and `[csd] ||d rollout|| / ||d demo||` (the gradient share of the two halves).

**Next generation:** serve the student as the teacher, generate into a new directory with a new
`--teacher-id`, then train with `--pretrained <student> --teacher-id gen2 --cache <dir>`. The
cache reader is recursive, so a parent directory holding both generations accumulates them;
earlier generations have no matching teacher and keep their labels.

**Another environment:** implement `SimAdapter`. Nothing downstream knows about LIBERO.

## 5. Three defects in the previous generator

Found while validating this path. All affect `tools/generate_episodes.py`, and therefore the
`pfsd_state_cached` and `pfsd_state_v2` arms. The old code is left as it was, so those runs stay
reproducible.

1. **The frames are not rotated.** Training frames and the evaluation client are both rotated
   180 degrees; `LiberoRolloutWorker` stores `obs[key]` as rendered.
2. **The re-renders are likely unperturbed.** LIBERO's environments use `hard_reset=True`, so
   `env.reset()` builds a new `sim.model`. The renderer is built once per task, before the
   rollouts reset the environment, and edits a model nothing renders from. Measured: a 15 cm
   camera move changes the frame by MAE 0.0 with a renderer built before the reset, and 18.0 with
   one built after. `tools/check_level2_render.py` builds it after the reset, which is why it
   reported healthy numbers.

3. **State surgery is off by one.** `sim.get_state().flatten()` is `[time, qpos, qvel]`, and
   `robot_init_variants` indexes it with bare `qposadr`. Measured: the time field is changed, only
   joints 1–6 move, joint 7 does not, and the "zero velocity" step writes into the last `qpos`
   entry and the wrong velocities. `object_layout_variants` shifts the wrong coordinates the same
   way, which likely contributed to `object_layout` producing nothing.

To confirm (2) on an existing cache, compare an episode's `img_*` with its `var*_img_*`: mean
absolute differences near 0–4 on camera variants mean the variant is the unperturbed scene.

## 6. What is not established

* No real teacher has run through this; the integration test used a stand-in policy.
* The training branch has only run on a closed-form toy model, never on real pi0.5 weights.
* Both are now answered by [the 2026-11-10 record](experiments/2026-11-10-libero-plus-certified-sd.md)
  (real teacher, real pi0.5 weights, 4619 certified episodes, both arms trained and evaluated).
* Whether selection has leverage depends on how many starts are "sometimes" successful. The
  probe measures that.
* The failure stages in the probe are coarse (gripper command and object motion).
* Whether `teacher` beats `label` was the open question this arm existed to measure. It does
  not: 84.56% against 87.34% pooled LIBERO-plus, McNemar p < 0.001
  ([record](experiments/2026-11-10-libero-plus-certified-sd.md)). `v_T` is the teacher's mean
  velocity, and a mean over several grasp modes is a trajectory through none of them; the
  successful chunk is one mode. **Use `label`.** The certified data itself is worth +2.68
  points over the paired-FM control from the same base weights.
* Per-instance camera and joint magnitudes on the LIBERO-plus side still have to be extracted
  to report results by extrapolation bin.
* The layout shifts are a stand-in for LIBERO-plus's Objects Layout track, whose exact sampling
  was not reproduced. Moved objects are checked for stability and task success, not for whether
  the instruction still describes them as well as before.
