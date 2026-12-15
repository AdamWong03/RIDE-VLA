# ECSD data, training and evaluation contract

The implementation is the direct-from-Base, perturbed-only three-arm comparison in
[`ecsd/train.py`](../ecsd/train.py). Every arm starts from the released `pi05_base_jax2pt`
checkpoint and trains the VLM and action expert on the same perturbed student stream:

```
v_S = pi0.5_base_theta(o_perturbed, l_student, x_t, t)
v_T = EMA_theta(o_ref, l_student, x_t, t)          stop-gradient

L = mean_32((v_S - u_t)^2) + lambda(u) * mean_7((v_S - v_T)^2)
```

| Arm | Student view | Reference view EMA |
|---|---|---|
| `augfm` | offline perturbed frame + online augmentation + paraphrase | none (matched FM control) |
| `ecsd` | same | both camera slots replaced by the same-frame nominal render; tokens, masks, state and flow coordinates are the student's |
| `same_view` | same | the exact student observation (no second augmentation or tokenisation draw) |

The reference is a full-model FP32 exponential moving average of the student (`decay=0.999`,
updated once after every optimizer step). The FM loss supervises all 32 action channels; the SD
loss supervises the seven real LIBERO control channels over the full 10-step horizon. `lambda` is
0 for updates 1..2000, ramps linearly to 0.07 over updates 2001..4000, and stays 0.07 through
update 30000. There is no clean Student FM row, no official-stream warmup and no gradient-share
calibration.

## Data and perturbations

`ecsd/data/render_cache.py` builds offline same-state pairs across six categories in
`ecsd/data/pairs.py` (`camera`, `lighting`, `background`, `sensor`, `appearance`, `combined`).
Camera variants use LIBERO-plus-aligned orbit, distance and in-place rotation moves
(`ecsd/data/cameras.py`) with the wrist camera kept fixed; lighting and background shifts are
bidirectional; pure `sensor` and `appearance` variants reuse the clean rendered frames; `combined`
re-renders first and then applies the image-domain op. No new physical-state trajectories are
introduced.

Training options add:

* **GPU online photometric and sensor augmentation** (`ecsd.model.augment_perturbed_images`, on
  normalized `[-1, 1]` tensors, per row): brightness U[0.7, 1.3], contrast U[0.6, 1.4],
  gamma U[0.8, 1.25], saturation U[0.5, 1.5] (forced to 1 when the canonical prompt names a
  colour), medium Gaussian noise sigma U[0, 0.02] on `agentview` for 0.3 of augmented rows, clamped.
  The contract probability is 0.6.
* **Verified instruction paraphrases** (`data/paraphrases_libero_v1.json`, probability 0.5): rewrites
  that preserve objects, colours, spatial relations, direction and action order, disjoint from
  LIBERO-Plus test instructions. The same sampled instruction tokens are used by the student and
  the reference in both SD arms.

`ecsd/data/pairset.py` keeps every frame of every episode by repeating the last action past episode
end, matching LeRobot. The cache contract (`pairs_v2`) is aligned per suite/episode/frame.

## Training contract

| Setting | Value |
|---|---|
| Initialisation | released `pi05_base_jax2pt` |
| Trainable parameters | VLM and action expert (no expert freeze) |
| Updates / effective batch | 30,000 × 256 (`--batch 64 --accum 4`, 8 ranks × 8 rows), 7.68M rows |
| Peak / minimum LR | 5e-5 / 3e-5, cosine decay |
| LR warmup | 1,000 optimizer updates |
| Optimizer | FP32 master-weight AdamW, beta (0.9, 0.95), wd 1e-10, clip 1.0, ZeRO-1 sharded |
| Evaluation / teacher EMA | full-model FP32, decay 0.999, one update per optimizer step, saved as `final_ema` |
| Action horizon / flow steps / replan | 10 / 10 / 5 |
| State prompt | off (`discrete_state=False`, following OpenPI's `pi05_libero`) |
| Activation checkpointing | off by default (`--grad-checkpoint` opts in for memory-constrained runs) |
| Attention | fused SDPA kernel by default; `eager` remains bit-exact with openpi's training forward |
| Norm stats | LIBERO quantile `norm_stats.json` read once for both dataset labels and checkpoint assets |

Training pads prompts to a static 48 tokens (the verified bank's maximum is 32; evaluation still
uses the recorded 200-token contract). Padding tokens are masked, so this removes ~21% of the VLM
sequence without changing model outputs; a prompt longer than the training limit is refused rather
than silently truncated. The trainer freezes parameters the action-expert flow pass never reaches
(last VLM layer output projection/MLP, last norm and expert `lm_head`) and skips computing the
discarded last VLM layer outputs, so DDP runs with `find_unused_parameters=False`.
Those parameters had no gradient before, so this changes neither weights nor precision. Activation
checkpointing is off by default and can be enabled with `--grad-checkpoint`.

At the SD activation (update 2001) and full weight (update 4000) the trainer logs
`rng_fingerprints` per rank, actual `sd_weight`, reference forward counts, and a
training-distribution diagnostic on an independent fixed effective batch: Student/teacher
seven-channel velocity MSE on nominal and perturbed views, and raw/weighted SD-vs-FM gradient
norms, ratio and cosine reduced across ranks before clipping. Random draws for this diagnostic
are restored from a snapshot, so the next training step sees the unchanged stream.

## Input and output contract

| Batch field | Shape | Meaning |
|---|---|---|
| `images_clean`, `images_perturbed` | B,2,3,224,224 | uint8, rotated 180 degrees and resize-padded |
| `state` | B,8 | raw end-effector position, axis-angle and two finger positions |
| `actions` | B,H,7 | all seven channels q99-normalised, including signed gripper |
| `prompt` | B strings | canonical task instruction |
| `prompt_perturbed` | B strings | canonical or drawn paraphrase used by the student |

Training normalises raw state once in `Inputs` (quantile) and pads action labels to 32 without
renormalising. Evaluation uses the same `Inputs` operation and prompt format. Checkpoints are
OpenPI-compatible directories (`model.safetensors`, `assets/physical-intelligence/libero/norm_stats.json`,
`aefd.json`); `aefd.json` records the arm, view, schedule, camera slots replaced, resolved
initialisation identity, trainability and input contract. Evaluation reads `discrete_state`,
`action_horizon` and `max_token_len` from it.

## Evaluation protocol

The client is OpenPI's LIBERO client with LIBERO-plus's one protocol change: one trial per instance
instead of fifty per task. Full counts are Spatial 2402, Object 2518, Goal 2591 and Long 2519.
Rendering is 256 pixels, policy input 224 pixels, one seed (7) for every environment, 10 settle
steps, and the benchmark's per-suite step budget (220/280/300/520). Euler steps and executed
actions are explicit settings: `--flow-steps 10 --replan-steps 5` executes five actions from each
ten-action chunk.

A run writes `protocol.json` with checkpoint identity, statistics digest, model input settings,
suite selection, execution settings and `"egl_context_guard": true` (runtime per-call EGL
`make_current()` wrapper in `ecsd/eval/libero_env.py`), plus `env.seed(7)` before every reset. It
refuses to reuse a results queue from a mismatched protocol. `--per-track 4` is coverage only
(112 instances).

Every knob matches the reference loop, openpi's `examples/libero/main.py`: `np.random` seeded once
per shard process, the recorded init-state row applied verbatim, `env.seed = 7` for every
environment, `replan_steps = 5`, `num_steps_wait = 10`, `obs[::-1, ::-1]` plus resize-with-pad to
224, no gripper remap, one trial per instance, and the per-suite step budget. The prompt is the
benchmark's own `task.language`; the step budget is the per-suite table, not one large budget.

## Verification

`python -m ecsd.launch <arm> --dry-run` prints the resolved torchrun command and paths.
`python -m pytest tests -q` covers CPU and visible-GPU arithmetic, observation view reuse, RNG
isolation, EMA ordering, SD schedule values, launcher/config contract and checkpoint export.
