# GRFD: Goal-Referenced Flow Distillation (implementation candidate)

**Scope:** a new research architecture for RIDE-VLA, completely separate from the
previous 50k ECSD checkpoint. This commit provides executable model code,
data-hook, configuration, train/eval entrypoints, and synthetic correctness tests.
**There are no trained GRFD weights and no measured GRFD LIBERO results.**

## Why change the ECSD target

The 50k ECSD checkpoint (GitHub `docs/experiments/2026-10-23-libero-ecsd-steps50000.md`)
achieves 96.75% standard LIBERO and 77.76% over three completed LIBERO-Plus
suites. Camera (59.3%) and robot start (45.9%) dominate failures. Directly
matching action-expert intermediate activations cannot distinguish:

- same physical state under a different camera: action should stay the same;
- same task with a different robot state: the correct control *changes*.

GRFD replaces the evidence-cosine target with a physical **future EEF pose**
representation and a **state-relative action conditioning** path. Crucially,
this 8-step demonstration endpoint is a *local waypoint*, NOT a semantic object
goal or a guarantee of robustness at arbitrary starts.

## Architecture / targets

Let `q_t=[p_t, r_t]` be current world-frame EEF position and axis-angle
orientation. Let `q_{t+H}` be the demonstration state at horizon H=8. Let
`M=concat(action-query tokens, 96 visual tokens)` from Qwen3-VL.

1. `g = GoalHead(M)` learns `q_{t+H}` by positional Huber + SO(3) geodesic loss.
2. `delta = [p_g-p_t, log(R_g R_t^T)]` is computed analytically in meters/radians.
3. `Memory' = concat(M, GoalMotionToken(q_t, delta))` conditions the **original**
   GR00T DiT action head. The target `q_{t+H}` is NEVER passed into this path.
4. An EMA teacher sees clean RGB; the student sees paired photo/sensor noise and
   bounded scene image affine augmentation. Both receive the same CURRENT EEF
   and shared noisy action/flow time. The action losses are student FM, supervised
   student goal, stop-grad teacher velocity matching, and stop-grad goal matching.
5. The action expert retains the original 7D normalized delta action objective.
   The predicted goals are in **unnormalized robot/world coordinates**, never
   computed from the normalized action labels.

Training:

```
L = L_flow + 2.0 L_goal
    + warmup(0.2 L_goal_clean_student + 0.25 L_velocity_clean_student)
```

Inference: student only, RGB+language+**current** EEF state. The predicted goal
is recomputed each policy inference call; no oracle trajectories, future state,
external camera calibration, or pre-execution staging controller is used.

## Verified dataset contract

The pinned StarVLA `Libero4in1DataConfig` uses `state.x/y/z/roll/pitch/yaw/pad/gripper`
and **by default returns 16 PAST state indices**. We configure state indices
`[0,...,H]` BEFORE dataset construction in `ride_vla.grfd_train`. `include_state`
is true. The first six dimensions are EEF world pose. The last two positions
are ignored; notably, dataset's pad/gripper layout differs from the evaluation
client's two gripper qpos values. No guessing about gripper normalization.

On the existing StarVLA transform for `libero_franka`, actions are normalized,
but these state values are not. A strict runtime shape and finite-value check
aborts training if the future-state layout is wrong. The target is read from the
LeRobot *demonstration* and never from benchmark rollouts. End-of-episode future
states may be padded by the dataloader and constitute a repeated endpoint.

**Two-camera inference:** upstream LIBERO and LIBERO-Plus clients already
compute 8D EEF state but omit it from their outbound `example_dict`. The opt-in
`libero-grfd-pass-state.patch` passes it when `RIDE_GRFD_PASS_STATE=1`. This
**does not change normal ECSD evaluation**, whose old action head has no state.

## Training / evaluation

```
git submodule update --init --recursive
bash scripts/train_grfd.sh smoke        # 1 GPU, 20 steps (MUST run before full)
bash scripts/train_grfd.sh              # 8 GPUs, 50k steps

# set CKPT=/.../LIBERO_grfd/checkpoints/steps_50000_pytorch_model.pt in .env
bash scripts/eval_libero_grfd.sh standard
bash scripts/eval_libero_grfd.sh plus libero_spatial
```

The smoke command is included, but **has not been run in this analysis**; full
training requires the StarVLA CUDA/BF16 stack and local data. `pytest` on CPU
checks SO(3), tensor shapes, teacher frozen/EMA, flow loss backprop, and input
validation, not rollout success or convergence.

## Limits / literature boundaries

- Bounded PIL scene-affine transforms are **not physical camera translation**.
  They may help perturbation invariance but are not true multi-view supervision.
  Real 3D-view training requires paired RGB rendered from the **same underlying
  MuJoCo state** with distinct camera poses and confirmed dataset-frame
  alignment. `augment_view_pair(explicit_pair=...)` accepts such verified images;
  the current StarVLA dataloader does **not** produce this additional field.
- Demonstration-horizon endpoints do not by themselves provide successful
  demonstrations from perturbed robot starts. Generalization to large joint
  offsets is therefore a hypothesis, not a promised effect. No artificial
  poses with unchanged images are inserted as training examples.
- Cross-view flow consistency [Huang et al. 2026], geometry-aware VLA tokens
  [G3VLA 2026], symmetry-aware action heads [SAVLA 2026] and learned initial
  robot staging [Kravchenko 2026] are closely related. GRFD should not claim
  these techniques individually as novel. Its specific combination of a
  supervised DEMO-HORIZON world-frame EEF reference + analytic relative-pose
  token + EMA clean-to-perturbed flow distillation is an implementation
  hypothesis requiring experimental evidence for a publishable contribution.

## Before accepting a model run

Train should fail fast if input state shape isn't exactly `[B,9,8]`; eval
should fail fast if no current EEF state is provided. Verify state has the same
world frame and axis-angle convention between dataset and simulator, especially
any preprocessing 180-degree image rotation. Track loss, future pose error,
velocity distillation, and effective perturbation histogram. At inference, no
future state may be loaded. The pretrained action decoder's output
unnormalization remains on the upstream policy server.

This is an engineered **candidate** (not a validated performance solution).
