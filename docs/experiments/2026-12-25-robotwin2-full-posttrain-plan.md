# RoboTwin 2.0 Full-50-Task Robustness Post-Training Plan (DirectVel)

- **Date**: 2026-12-25
- **Branch**: `aefd`
- **Upstream Anchor**: LIBERO dual-camera post-training Stage 1 & Stage 2 results (`1cdef6fe`, `decision = clean_view`; 3-seed EMA LIBERO-Plus `G2 88.837±0.030%` vs `G1 87.760±0.152%` [`+1.077 pp`, 95% CI `+0.523..+1.640`] vs `G3 86.348±0.206%` [`+2.489 pp`, 95% CI `+1.769..+3.261`], Standard LIBERO `G2 97.300%` vs `G0 97.000%`).
- **Objective**: Validate whether the exact same two-stage robustness post-training recipe—initializing from a converged clean-domain policy `G0` and distilling the frozen clean-view teacher velocity field (`DirectVel`) onto visually perturbed paired observations—generalizes from single-arm MuJoCo (LIBERO) to **full 50-task bimanual SAPIEN manipulation (RoboTwin 2.0, Aloha-AgileX, 14-DoF, 3 cameras)**.

---

## 1. Scientific Questions & Core Hypotheses

1. **Cross-Embodiment & Multi-View Generalization (`G2` vs `G1`)**: On full 50-task bimanual RoboTwin 2.0, does `DirectVel` (frozen clean-view teacher `G0`) significantly outperform `FM-only` (`G1`) on `demo_randomized` while maintaining or improving `demo_clean`?
2. **Clean-View Privileged Signal vs. Weight-Anchoring Regularization (`G2` vs `G3`)**: Does feeding the same frozen teacher the perturbed views (`G3: Same-view`) again fail on visual/viewpoint perturbations compared to `G2`, confirming that the gain comes from clean-view privileged supervision rather than generic anchoring to `G0`?
3. **Compute-Matched Control (`G2` vs `G1b`)**: When `FM-only` is given matched wall-clock training budget (`G1b`), does `G2` still lead on both `demo_randomized` and `demo_clean` without suffering clean-domain forgetting?

---

## 2. Benchmark & Environment Specification

- **Simulator & Platform**: RoboTwin 2.0 (SAPIEN engine), `aloha_agilex` bimanual embodiment (14-DoF joint-space / end-effector contract matching the chosen `G0` checkpoint).
- **Cameras (All 3 Active)**: `head_camera` (torso overhead), `left_camera` (left wrist), `right_camera` (right wrist). Match native resolution and preprocessing to `G0` without dropping wrist views.
- **Task Scope**: Full **50 RoboTwin 2.0 tasks** from `task_config/_eval_step_limit.yml`.
  - **Upstream Bug Audit (`open_laptop`)**: Upstream RoboTwin 2.0 has a known evaluation bug in `open_laptop` (`check_success()` referencing `self.arm_tag`, which is only initialized inside scripted expert `play_once()`). Before launching evaluation, audit the pinned RoboTwin commit in our environment: if `open_laptop` is patched upstream or cleanly fixable without changing task physics, evaluate all 50 tasks; otherwise, log the exact audit finding and report both the 49-task valid mean and the 50-task official mean explicitly.
- **Evaluation Protocol (Official Clean-to-Randomized)**:
  - Evaluate every checkpoint on both **`demo_clean`** (in-domain / anti-forgetting) and **`demo_randomized`** (strong domain randomization robustness).
  - **Instructions**: `instruction_type = unseen` (official protocol).
  - **Episodes & Seeds**: **100 episodes per task per setting** (5,000 `demo_clean` + 5,000 `demo_randomized` = 10,000 episodes per checkpoint), using the exact same fixed candidate seed list across all arms (`G0`, `G1`, `G1b`, `G2`, `G3`).
  - **Deterministic Instruction Logging**: Because RoboTwin samples episode instruction text with unseeded randomness in some upstream scripts, freeze and log the exact `(task, seed, instruction)` manifest once and reuse it identically across every arm so paired McNemar / dual-level bootstrap tests are strictly 1-to-1.

---

## 3. Starting Policy `G0` (Teacher Quality Prerequisite)

Our LIBERO diagnosis established that `DirectVel` requires a **converged, qualified clean-domain teacher** (low clean-view velocity error).

- **Option 1 (Preferred if compatible)**: Initialize `G0` from an existing clean-domain `pi0.5` RoboTwin 2.0 checkpoint (e.g., `motus-robotics/pi0.5_robotwin2` or an equivalent verified clean-50 SFT checkpoint) **only if** its action contract, camera layout, and normalization match our RoboTwin 2.0 eval environment and its `demo_clean` success rate is strong.
- **Option 2 (Clean SFT from Base)**: If no public clean-50 checkpoint matches our exact `pi0.5` PyTorch contract cleanly, first train `G0` via standard Flow Matching SFT on all 50 tasks' `demo_clean` demonstrations (50 clean episodes/task = 2,500 episodes, matching the standard RoboTwin 2.0 clean-50 protocol) until `demo_clean` converges.
- **Mandatory Teacher Check Before Post-Training**:
  - Record `init_sha256`, `norm_sha256`, `G0` `demo_clean` and `demo_randomized` baselines, and teacher clean-view vs. perturbed-view velocity MSE on a held-out paired validation split.
  - Proceed to Stage 1 only after verifying `G0` has a clear clean-view advantage over perturbed views (`vel_err(clean) << vel_err(perturbed)`).

---

## 4. Paired Data Construction (`pairs_robotwin2`) — Strict Physical Consistency

Every paired sample `(x_clean, x_pert, state, action, lang)` MUST come from the **exact same physical state and action trajectory**, avoiding the fixture/mismatch bugs previously audited on LIBERO `pairs_v1`.

### 4.1 Allowed Perturbation Axes for Paired Re-Rendering
Use the 50-task clean demonstrations (e.g., 50 episodes/task = 2,500 trajectories, or more if available) and generate matched `(x_clean, x_pert)` views per trajectory via SAPIEN re-rendering + online image perturbation:

1. **Background & Tabletop Textures**: Sample from RoboTwin 2.0's official texture library.
2. **Lighting Variation**: Randomize light color temperature, source type, intensity, and position within RoboTwin 2.0's `demo_randomized` bounds.
3. **Camera Viewpoint Jitter**: Apply physically plausible extrinsic perturbations to `head_camera` (position/rotation jitter) while keeping the robot kinematics and action labels identical.
4. **Sensor & Photometric Augmentations**: Apply online sensor noise, blur, brightness/contrast/color jitter (`online_aug_prob = 0.6`, matching LIBERO).
5. **Collision-Free Scene Clutter (Strict Forward-Then-Clean Rule)**:
   - **DO NOT** insert random clutter objects post-hoc onto an existing `demo_clean` trajectory (causes collisions or visually invalid contacts).
   - If clutter pairs are included, generate them by running the scripted expert in a cluttered scene (with RoboTwin's collision-aware distractor placement) to obtain a verified valid trajectory, and then **hide the distractors on that exact same replayed state sequence** to render `x_clean`.

### 4.2 Excluded Axis (Do Not Visually Pair)
- **Tabletop Height**: Changing table height changes the robot's required end-effector/joint kinematics and action labels. **Never** pair a shifted-height trajectory with a nominal-height clean image. Keep `tabletop_height` randomization strictly inside `demo_randomized` evaluation as an unseen spatial OOD stress test.

### 4.3 Mandatory Cache Audit Before Training
Before any training run, write `manifest.json` with `manifest_sha256` and pass automated checks verifying:
- 100% frame-count and action-array equality between `x_clean` and `x_pert` (`max_abs_diff(action_clean, action_pert) == 0`).
- Zero NaN/Inf values, valid unit quaternions (if EE pose), and intact JPEG/video decoding across all 50 tasks.
- Visual spot-check grid (clean vs. perturbed `head_camera`, `left_camera`, `right_camera`) saved in the results directory.

---

## 5. Experimental Matrix & Training Recipe

Keep the recipe strictly parallel to the verified LIBERO post-training setup:

| Arm | Init | Teacher | Teacher Input | Student Input | Objective | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **G0** | `pi05_robotwin2` clean | — | — | — | Eval only | Clean baseline & frozen teacher |
| **G1** | `G0` | None | — | `clean_fm_prob=0.3` clean + `0.7` pert | `L_FM` | Pure FM post-training baseline |
| **G1b** | `G0` | None | — | Same as G1 | `L_FM` (compute-matched steps) | Wall-clock compute-matched FM control |
| **G2** | `G0` | Frozen `G0` | `x_clean` | Same as G1 | `L_FM + λ · L_DirectVel(x_pert → G0(x_clean))` | **Main method (clean-view teacher)** |
| **G3** | `G0` | Frozen `G0` | `x_pert` | Same as G1 | `L_FM + λ · L_DirectVel(x_pert → G0(x_pert))` | **Same-view ablation (anchoring control)** |

### Hyperparameters & Calibration
- **Shared Optimizer & Schedule**: `batch = 64` (8×A100), cosine LR with warmup (`warmup = 500`, `peak_lr = 1e-5 → end_lr = 1e-6`), `ema_decay = 0.999`, export and evaluate **both `final_ema` (primary) and `final` (Student)**.
- **Step Budget**: Choose `T` (e.g., `10k` or `15k` updates, tuned once on `G1`/`G2` training loss curves given the 50-task dataset size — ~2,500+ episodes vs. LIBERO's 1,488) and lock `T` before Stage 1 evaluation. Set `G1b` step count to match `G2`'s exact wall-clock training time.
- **Single-Calibration Rule**: Calibrate `λ` **once** on `G2` (seed 42) so the distillation term contributes `grad_share = 0.5` at initialization, then reuse that exact `λ` identically for `G3` and all Stage 2 seeds (43, 44).

---

## 6. Staged Execution Plan

### Stage 0: Environment & Rendering Verification
- Verify RoboTwin 2.0 SAPIEN/Vulkan rendering speed and stability. Note: RoboTwin 2.0 documentation warns against running SAPIEN data collection/eval directly on A/H/V-series GPUs if Vulkan rendering degrades; benchmark 1 task × 10 episodes first. If needed, run training on the 8×A100 cluster and host the SAPIEN simulator behind a `server/client` bridge on a Vulkan-capable rendering node.
- Finalize `G0` checkpoint, audit `open_laptop`, build and audit `pairs_robotwin2`.

### Stage 1: Primary Decision Matrix (Seed 42)
- Train and evaluate **`G0`**, **`G1`**, **`G2`**, **`G3`** on seed 42 (both `final_ema` and `final`), across all 50 tasks (`demo_clean` + `demo_randomized`, 100 episodes/task).
- Compute paired per-episode and dual-level bootstrap (20,000 draws) 95% CIs for:
  - `G2 − G1` on `demo_randomized` and `demo_clean`
  - `G2 − G3` on `demo_randomized` and `demo_clean`
  - `G2 − G0` on `demo_randomized` and `demo_clean`
- **Pre-Registered Decision Criteria (EMA Primary, Seed 42)**:
  - `decision = clean_view`: `G2 − G1 > 0` (95% CI excludes 0) AND `G2 − G3 > 0` (95% CI excludes 0) on `demo_randomized`, AND `G2` does not degrade `demo_clean` relative to `G1` (`G2 − G1 >= 0` or CI covers `>= 0` with `G2` preserving `G0`).
  - `decision = anchoring`: `G2 − G1 > 0` (CI excludes 0) but `G2 ≈ G3`.
  - `decision = null`: `G2` fails to beat `G1` on `demo_randomized`.

### Stage 2: Compute-Matched & Multi-Seed Verification
- Triggered upon Stage 1 passing (`clean_view` or `anchoring`):
  1. Run **`G1b`** (seed 42, wall-clock matched to `G2`).
  2. Run **seeds 43 and 44** for `G1`, `G2`, `G3` using the exact same `λ`, `pairs_robotwin2` cache, and eval seed/instruction manifest.
  3. Report 3-seed mean ± std and 20,000-draw dual-level bootstrap 95% CIs for both `final_ema` and `final`.

---

## 7. Required Artifacts & Logging Contract

Store all outputs under `docs/experiments/2026-12-25-robotwin2-full-posttrain-results/` mirroring the LIBERO layout:
- `results.md`: Summary tables (3-seed EMA & Student, `G1b` compute-matched, per-task breakdown across all 50 tasks, failure-mode notes, exact commit & SHA-256 provenance).
- `gate.json`: Machine-readable Stage 1 decision record (`passed`, `decision`, `init_sha256`, `manifest_sha256`, `norm_sha256`, `lambda`).
- `final_ema_seeds.json` & `final_seeds.json`: Aggregated 3-seed means, stds, and 20,000-draw dual-level bootstrap CIs.
- `s{42,43,44}_{final_ema,final}_units.csv`: Per-episode binary outcomes keyed by `(task, setting, eval_seed, arm)` for reproducible McNemar and bootstrap recomputation.
