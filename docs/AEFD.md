# AEFD data, training and evaluation contract

The current **AEFD** implementation is [the direct-from-Base trainer](../aefd/train.py).
The [December 15 decision](experiments/2026-12-15-base-perturbed-only-training-decision.md)
calls this recipe ECSD in its original revision. Its main run now uses the arm name
`aefd`. Earlier AEFD runs with frozen components and the 10k clean-data warmup
experiment are historical recipes. This version has neither a frozen action expert
nor a separate clean-data phase. Every run starts at `pi05_base_jax2pt` and trains
the VLM and action expert using the same perturbed student stream.

```
v_S = pi0.5_base_theta(o_perturbed, l_student, x_t, t)
v_T = EMA_theta(o_ref, l_student, x_t, t)          stop-gradient

L = mean_32((v_S - u_t)^2) + lambda(u) * mean_7((v_S - v_T)^2)
```

| Arm | Student view | Reference view EMA |
|---|---|---|
| **`aefd` (default)** | offline perturbed frame + online augmentation + paraphrase | both cameras replaced by same-frame nominal images, retaining the student's tokens, masks, state and flow coordinates |
| `augfm` | same | no teacher forward, isolating the effect of distillation |
| `same_view` | same | the exact augmented student observation, isolating the effect of the nominal images |

The reference is a full-model FP32 exponential moving average of the student (`decay=0.999`,
updated once after every optimizer step). The FM loss supervises all 32 action channels; the SD
loss supervises the seven real LIBERO control channels over the full 10-step horizon. For the two distillation runs, `lambda` is
0 for updates 1..2000, ramps linearly to 0.07 over updates 2001..4000, and stays 0.07 through
update 30000. For `augfm` it stays zero. There is no clean Student FM row, no official-stream warmup and no gradient-share
calibration.

## Data and perturbations

`aefd/data/render_cache.py` builds offline same-state pairs across six categories in
`aefd/data/pairs.py` (`camera`, `lighting`, `background`, `sensor`, `appearance`, `combined`).
Camera variants use LIBERO-plus-aligned orbit, distance and in-place rotation moves
(`aefd/data/cameras.py`) with the wrist camera kept fixed; lighting and background shifts are
bidirectional; pure `sensor` and `appearance` variants reuse the clean rendered frames; `combined`
re-renders first and then applies the image-domain op. No new physical-state trajectories are
introduced.

Training options add:

* **GPU online photometric and sensor augmentation** (`aefd.model.augment_perturbed_images`, on
  normalized `[-1, 1]` tensors, per row): brightness U[0.7, 1.3], contrast U[0.6, 1.4],
  gamma U[0.8, 1.25], saturation U[0.5, 1.5] (forced to 1 when the canonical prompt names a
  colour), medium Gaussian noise sigma U[0, 0.02] on `agentview` for 0.3 of augmented rows, clamped.
  The contract probability is 0.6.
* **Verified instruction paraphrases** (`data/paraphrases_libero_v1.json`, probability 0.5): rewrites
  that preserve objects, colours, spatial relations, direction and action order, disjoint from
  LIBERO-Plus test instructions. The same sampled instruction tokens are used by the student and
  the reference in both SD arms.

`aefd/data/pairset.py` keeps every frame of every episode by repeating the last action past episode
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
| `images_perturbed` | B,2,3,224,224 | uint8, rotated 180 degrees and resize-padded |
| `images_clean` | B,2,3,224,224 | same layout, read only for the AEFD teacher in the training loader |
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
`make_current()` wrapper in `aefd/eval/libero_env.py`), plus `env.seed(7)` before every reset. It
refuses to reuse a results queue from a mismatched protocol. `--per-track 4` is coverage only
(112 instances).

Every knob matches the reference loop, openpi's `examples/libero/main.py`: `np.random` seeded once
per shard process, the recorded init-state row applied verbatim, `env.seed = 7` for every
environment, `replan_steps = 5`, `num_steps_wait = 10`, `obs[::-1, ::-1]` plus resize-with-pad to
224, no gripper remap, one trial per instance, and the per-suite step budget. The prompt is the
benchmark's own `task.language`; the step budget is the per-suite table, not one large budget.

## Performance options

The training loader stacks arrays as CPU tensors for DataLoader pinning. Worker
batches retain the original C-order layout across processes. A zero-worker loader
retains the NumPy strides. Workers read JPEG streams through a read-only mapping of
each resident uncompressed NPZ archive. Keep the episode files immutable while
workers are reading them. The cache byte budget still counts the full streams.
Random reads validate array headers and lengths. Use `read_episode(path)`
outside the loader to read complete streams with ZIP checksum validation.
AEFD decodes both views throughout the run. The ablations skip the nominal image
arrays and still validate the cache headers. Both paths rotate directly in Pillow
and send uint8 pixels to the device for conversion to float32.

The loader copies CPU-mapped checkpoint weights into the model's device buffers.
AEFD and Same View create an independent frozen copy of Base for the teacher
before the student starts updating. Neither arm needs a second checkpoint read.
Only trainable parameters need FP32 EMA buffers. The seven unused, frozen
tensors remain constant and are exported directly from the student. During
sharded updates, a single contiguous tensor such as the token embedding
can be broadcast directly. The optimizer releases each multi-tensor buffer
before allocating the next.

- Set `AEFD_TIMING=1` to record CUDA event durations in `sampled_step_by_rank`
  on the last update of each log window. Compare slow ranks and warm windows.
  The CPU wait `next_host_ms` can overlap work in `stream_ms`. Do not add the two.
  The policy server and shards report `server_timing` and `shard_timing` under this
  setting, grouped by actual request size and work unit respectively.
- `fused_ema: true` is the training default. After distillation starts, one Triton
  pass per active tensor updates the FP32 average and writes the BF16 teacher.
  Use CUDA hardware with BF16 support, Triton, contiguous BF16 weights and a
  separate frozen teacher. For other CUDA setups, select `--no-fused-ema`.
  CPU models, the initial FM period and `augfm` use ordinary EMA updates.
  The checkpoint records `fused_reference_enabled`.
- Fresh ten-step evaluations use CUDA Graphs for batch sizes 1 through 16.
  Choose a different set with `--graph-batches 4 8` or turn them off with
  `--no-graphs`. Other step counts run normally without graphs.
  Graphs are captured on first use. Both paths use the same FP32 timestep
  recurrence. All other sizes run normally, without padding or splitting a
  batch. Graphs include vision, language and denoising. Each server replays
  serially and copies the result before reusing a shared graph memory pool.
  Each additional shape still requires a first capture and private inputs.
- The default `--fast-sim` caches one pristine MuJoCo model per shard within a
  work unit. A hard reset still constructs the scene and uses a private copy
  only when the XML matches. Each task keeps its own simulator. All physics
  steps, success checks and budgets remain unchanged.
- During settling and between queries, the simulator skips unused RGB frames
  for standard LIBERO and all five LIBERO-plus sensor transforms. Discarded
  frames still consume the motion angle, fog map or glass shifts after the
  physics step, in the same order as LIBERO-plus. The last settling step
  and each replanning boundary render both cameras. Glass blur uses batched
  NumPy draws and an ordered Numba loop. Use `--no-fast-sim` to run the
  original simulator path, including the original sensor implementations.
- The cluster launcher defaults each simulator shard to one OpenBLAS, MKL,
  OpenMP and NumExpr thread. Explicit environment settings take precedence.

Each evaluation phase inherits its existing `protocol.json` settings on resume.
Queues created before these flags keep graphs disabled and render every control step.
Use a fresh output directory to change modes. Asynchronous sharding can change
batch composition and noise assignment, so also replay fixed queries when comparing
actions. See the [December 16 measurements](experiments/2026-12-16-aefd-performance.md).

## Verification

`python -m aefd.launch --dry-run` prints the resolved torchrun command and paths.
`python -m pytest tests -q` covers CPU and visible-GPU arithmetic, observation view reuse, RNG
isolation, EMA ordering, SD schedule values, launcher/config contract and checkpoint export.
