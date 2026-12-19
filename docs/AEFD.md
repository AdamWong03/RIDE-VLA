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

## Paired-protocol arms (December 18 design)

The [December 18 design](experiments/2026-12-18-demonstration-guided-mutual-self-distillation.md)
adds five arms. All supervision uses the online model. The EMA is only for deployment.

| Arm | Supervised views | Auxiliary term |
|---|---|---|
| `clean_fm` | clean | none |
| `pert_fm` | perturbed | none |
| `paired_fm` | both (averaged) | none |
| `paired_mse` | both | `λ D7(c, p)`, both branches differentiated |
| `paired_msd` | both | `λ [2 w D7(c, sg(p)) + 2 (1−w) D7(p, sg(c))]` |

`D7` averages squared differences over recorded time steps and the seven real action channels
of each sample. Repetition of the last action at the end of a demonstration is retained for
the existing 32-channel FM loss. The auxiliary losses, projection and diagnostic errors
exclude those repeated steps. Each action chunk receives one detached weight
`w = sg(clip(<u − c, d> / <d, d>, 0, 1))`, with `d = p − c` and FP32 inner products.
Empty masks and gaps at or below `1e-12` contribute zero to mutual distillation.

C, D and E share the action chunk, Gaussian noise and flow time across views. They use one
batched forward of size `2B` with gradients on both sides. D and E share the 2k-start,
2k-ramp schedule up to `λ = 0.07`. For active E pairs the auxiliary value is `2 D7(c, p)`.
The weight controls the split of the two gradients, so keep both stop-gradient terms.

The wrist camera is zeroed and masked in training and
evaluation (`input_contract.wrist_mask`), online photometric augmentation is off
(`online_aug_prob = 0`), each demonstration keeps one fixed perturbed variant and one fixed
paraphrase (`fixed_pairing`), and the clean branch receives the canonical prompt while the
perturbed branch receives the paraphrase.

For the five arms, `--batch` counts source frames per global microbatch. With
`--batch 64 --accum 4`, an update covers 256 frames. The two-view arms supervise 512 views
and the single-view controls supervise 256. Reduce `--batch` and raise `--accum` together
to keep the same number of frames per update if memory is tight.

### Building and selecting the paired cache

With `DATA_ROOT` and `LIBERO_HOME` set, run `GPUS=1 bash scripts/build_paired.sh` to build
`$DATA_ROOT/pairs_fixed_v2`. Set `PAIRS_OUT` to use a separate destination.
`SPLIT_SEED` (default 0) and `DEV_FRACTION` (default 0.1) split demonstrations within each
task before sampling plans. Each task report records retries, rejected plans and unmatched
demonstrations. A resumed build checks its seeds, split, image settings and paraphrase bank.
Use a new output directory when changing them.

- The builder reads only the pending LeRobot v2 episodes' state, action and indexing columns.
  It checks all six OSC commands and the gripper at every step. The local LeRobot conversion
  uses `1 − 2 × gripper` to recover the signed HDF5 command. Labels use the original HDF5 actions.
- Both views use the demonstration's MuJoCo XML and simulator state. Mesh and texture paths
  are resolved against the local task assets by type, name and filename. A different static
  XML fingerprint triggers a fresh model load. Offline renders reuse that model when only
  fixture poses change, restoring and checking those poses for each demonstration. The
  builder verifies the live nominal camera against the XML. It extracts proprioception
  from the same observation as the pixels and checks both readings agree at every step.
- Each trajectory has one joint plan. Camera, lighting, background, appearance and sensor
  effects must each change the first image. The manifests record per-factor image differences,
  live camera poses and target pixel counts. A visible target disappearing triggers a redraw.
  Transparent tabletop goals are exposed only in a separate segmentation pass. Task and robot
  materials are protected. Colour references limit appearance changes to mild operations
  without saturation. The bank supplies the semantic rewrites.
- `train.json` and `dev.json` use disjoint demos and plan seeds. Both record XML fingerprints.
  Development records also include the recorded XML and initial state. Training verifies the
  NPZ list, plans, lengths and paraphrases while indexing the training headers.
  Pass `--data "$PAIRS_FIXED/train"` with `PAIRS_FIXED` set to
  the cache root, or configure `paired_data` in the machine profile. An explicit flag wins.
  A profile pointing at `pairs_v2` without `paired_data` looks for a sibling `pairs_fixed_v2`
  and then `pairs_fixed_v1`. The launcher warns on a dry run when the sibling `train.json`
  is missing. The v1 compatibility path uses per-task train lists, the original state arrays
  and a default scene with restored fixtures. Use v2 for new protocol comparisons.

Workers read only the requested external-camera streams. For two views they stack clean rows
then perturbed rows before pinning. A bounded per-worker index retains validated JPEG byte
ranges after an episode leaves the open-file cache. Keep the training files immutable for the
run. Raw and ZIP-compressed members still use the regular reader. Diagnostics reuse the frame
index with their own sampler and random stream. `--workers` counts loader processes per rank.
Eight GPUs with the default of six start 48 loaders. Each has its own episode cache. Lower this
setting when host RAM is limited or use `--workers 0` to load in the training process.

The paired arms still export a full deployment EMA. Each rank updates its own FP32 parameters
after student synchronization, with the same decay and cadence as the historical arms.
Only checkpoint saves transfer the averaged weights at the model dtype to rank zero.
Student and EMA exports stream a single safetensors file per checkpoint in 32 MiB host
chunks. Use a disk-backed output directory. A tmpfs also charges the complete files to RAM.
`--no-fused-ema` selects separate PyTorch operations. AdamW converts gradients in groups of
up to 512 MiB, handling larger tensors individually.

### Paired training performance

Fixed-pair training enables compact embeddings, packed attention on supported GPUs and
ReduceScatter across ranks by default. Use the same settings across A–E. Changing the
microbatch can change the assignment of random flow times and noise even at a constant
effective batch size. The historical arms keep their original vocabulary, attention and
distributed training paths.

On a single node with eight A100 80 GB GPUs, we tested 16 pairs per rank and two
microbatches per update. The global batch stays at 256 pairs. To use that setting
with the normal 30,000-step schedule, point `PAIRS_FIXED` to the v2 cache root and
choose a fresh, disk-backed `RUN_DIR`.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=4 \
  bash scripts/train.sh paired_msd --data "$PAIRS_FIXED/train" --out "$RUN_DIR" \
  --gpus 8 --batch 128 --accum 2 --workers 6
```

The [eight-GPU measurements](experiments/2026-12-18-paired-performance.md)
use the full v1 training split for the old versus new comparison and a small v2
split for the fixed-microbatch comparison. Both are short runs. The default
`--batch 64 --accum 4` leaves more memory available on smaller devices.
The eight-GPU job with 48 loader processes peaked at 63.4 GiB of host cgroup
memory including file cache. On a host limited to 60 GiB, reduce the loader
count and monitor cgroup usage. At the default save interval the two intermediate
and one final checkpoint pairs take about 46.3 GiB of disk space in total.

- `--compact-vocab` builds a common lookup from all 40 instructions and 155 paraphrases.
  These prompts, including padding, use 161 of 257,152 embedding rows. Every reachable
  row keeps its gradient, FP32 master, moments and deployment EMA. The action head never
  reads logits. With fresh AdamW state and an FP32 decay multiplier of one, the other rows
  stay at Base. Both output checkpoints restore the full input embedding and tied head.
  A token outside the lookup raises an error. `--no-compact-vocab` keeps the dense table.
- `--packed-attention` uses the variable-length FlashAttention kernels in the pinned
  PyTorch 2.7.1 on supported CUDA devices. The base image is valid and the text mask is
  right-padded. The fixed bank fits in 32 columns after checking the 48-token training
  limit. Each valid prefix query sees the valid prefix. Action queries see the valid
  prefix and all actions. Padding forms an independent block. RoPE is applied before
  packing. BF16 summation order can change. `--no-packed-attention` keeps masked SDPA.
- `--paired-sync ddp` uses DDP gradient averaging and per-owner weight broadcasts.
  `--paired-sync all-gather` keeps DDP and groups weights by owner in a single buffer.
  `--paired-sync reduce-scatter` accumulates locally, reduces the gradients to their
  owners, and reconstructs the vector of per-parameter norms for global clipping.
  Both buffer layouts use one in-place AllGather for updated weights. The latter
  requires a static graph with gradients for every trainable tensor. The trainer
  checks that condition on the first update. With accumulation it zeros and reuses the
  gradient buffer. With a single backward pass it releases gradients after the update
  to leave room for the next forward. Reduction order can affect BF16 rounding.

For a short timing run, choose a fresh `RUN_DIR` and point `PAIRS_FIXED` to the paired
cache root. The following benchmark activates the auxiliary loss immediately. It keeps
the optimizer and EMA updates, logs per-rank CUDA events and skips diagnostics and all
student and EMA saves, including final exports. Use the normal schedule for experiments.

```bash
bash scripts/train.sh paired_msd --data "$PAIRS_FIXED/train" --out "$RUN_DIR" \
  --gpus 8 --batch 64 --accum 4 --workers 2 --steps 16 --sd-start 0 --sd-ramp 1 --benchmark
```

### Diagnostics and closed-loop comparison

All five arms record per-window `pairs` and `supervised_views` and their cumulative totals.
`training_forwards_total` and `diagnostic_forwards_total` count batched calls summed over ranks.
`elapsed_wall_s` measures the training loop and `rank_seconds` multiplies it by the rank count.
C, D and E log the unweighted `sd_gap` even in FM-only windows. E also reports active rows,
weight mean and standard deviation, endpoint and interior fractions and interior gap share.

Diagnostics use an independent effective batch and preserve the training RNG. They report
velocity errors, first-five-step sampled-action errors in simulator units and the raw and
weighted gradient ratios and cosine. Under ReduceScatter, the two backward passes use
the same model graph as training, including compilation when enabled. A single-microbatch
run releases the first gradient before the second forward. With accumulation, the
diagnostics reuse zeroed gradient buffers. The cross-rank mean FM gradient is partitioned
for the CPU snapshot. Each rank
computes its partial dot product in FP32 blocks, then sums the scalars across ranks.
Blockwise summation can slightly change rounding in the logged cosine.

`python -m aefd.eval.paired_libero --ckpt <dir> --dev-manifest .../dev.json --out <dir>` runs
paired closed-loop evaluation. It requires a wrist-masked checkpoint. Both environments
start with the same dev initial state, environment seed and keyed policy noise. After the first
decision each side follows its own actions. Both environments reset from the recorded XML
in the v2 development manifest. LIBERO's goal predicates use the site sizes from that model.
The perturbed scene is applied before loading the initial state and settling, so its first
policy image includes the plan. Initial-state checks cover simulator state, fixed bodies
and target sites. The summary reports the paired success rate
`PSR = mean(S_clean · S_perturbed)`, both marginal success rates and the four paired counts.
Image noise uses sensor coordinates and the control-step index. Policy noise uses the
record ID and replan index. To repeat policy noise draws, keep `--seed` fixed and use a
different `--noise-seed` and `--out` for each repetition.

```bash
python -m aefd.eval.compare_paired "$RESULTS_C" "$RESULTS_D" "$RESULTS_E" --out contrast.json
```

Pass additional directories for repeated noise seeds or A and B. Every arm must cover the
same seeds with one checkpoint per arm. The comparison checks the training and evaluation
controls, excludes missing or invalid pairs from every run, and lists the reasons. It reports
E−D and E−C overall and by task, averaging repeated differences within the same initial
physics state before computing the standard error across states.

New runs enable CUDA Graphs for ten-step sampling at batch sizes 1 and 2. The simulator skips
RGB work between decisions and can reuse the two environment wrappers across consecutive
records of the same task. Every record still gets two independent seeded resets.
For v2, each XML reset also clears the Panda gripper's accumulated command before
settling. Robosuite 1.4.0 keeps this command outside the MuJoCo state. Reusing
an environment without clearing it can change both starting poses, even when
they match each other. Use a fresh output directory for all v2 runs that recorded
`scene_setup=demo_xml_before_init_state`. The corrected protocol records
`scene_setup=demo_xml_reset_gripper_before_init_state`.
Use `--no-graphs --no-fast-sim` for the reference execution path. Resuming keeps the saved
execution options. Older results without the scene and noise protocol require a fresh `--out`.
See the [paired performance checks](experiments/2026-12-18-paired-performance.md).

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
| Optimizer | FP32 master-weight AdamW, beta (0.9, 0.95), wd 1e-10, clip 1.0, sharded by parameter owner |
| Evaluation / teacher EMA | full-model FP32, decay 0.999, one update per optimizer step, saved as `final_ema` |
| Action horizon / flow steps / replan | 10 / 10 / 5 |
| State prompt | off (`discrete_state=False`, following OpenPI's `pi05_libero`) |
| Activation checkpointing | off by default (`--grad-checkpoint` opts in for memory-constrained runs) |
| Attention | Packed FlashAttention for supported fixed-pair runs, fused SDPA otherwise |
| Norm stats | LIBERO quantile `norm_stats.json` read once for both dataset labels and checkpoint assets |

The default training prompt limit is 48 tokens. Training checks one extra position so a
prompt exactly at the limit is accepted. Packed paired training can trim common padding
after this check. Evaluation retains the recorded 200-token contract. The trainer rejects
truncation and freezes parameters the action-expert flow pass never reaches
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
batches retain the original C-order layout across processes. The zero-worker loader
also packs two-view batches in C order. Workers read JPEG streams through a read-only mapping of
each resident uncompressed NPZ archive. Keep the episode files immutable while
workers are reading them. The cache byte budget still counts the full streams.
Random reads validate array headers and lengths. Use `read_episode(path)`
outside the loader to read complete streams with ZIP checksum validation.
AEFD decodes both views throughout the run. The ablations skip the nominal image
arrays and still validate the cache headers. Both paths rotate directly in Pillow
and send uint8 pixels to the device for conversion to float32.

The two-view arms batch both branches into one model forward and one backward pass.
They use one host-to-device copy for both image batches. With wrist masking, preprocessing
skips the wrist slot, saving the wrist image encoding and 256 positions in the prefix.
The loader copies CPU-mapped checkpoint weights into the model's device buffers.
AEFD and Same View create an independent frozen copy of Base for the teacher
before the student starts updating. Neither arm needs a second checkpoint read.
Only trainable parameters need FP32 EMA buffers. The seven unused, frozen
tensors remain constant and are exported directly from the student. The DDP
broadcast path can synchronize a single contiguous tensor directly. The
optimizer releases each multi-tensor buffer before allocating the next.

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
