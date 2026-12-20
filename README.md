# RIDE-VLA / AEFD

AEFD (Action-Expert Functional Distillation) trains the pi0.5 VLM and action expert
directly from `pi05_base_jax2pt`. The student sees perturbed observations from the
first update. An exponential moving average (EMA) of the whole model sees nominal
images from the same demonstration frame. Both branches use identical instruction
tokens, state, flow time and noise.
The [training contract](docs/AEFD.md) follows the
[December 15 decision](docs/experiments/2026-12-15-base-perturbed-only-training-decision.md).

```
L = L_FM + λ(u) · L_SD
L_FM = mean_32((v_S − u_t)²)                    every row
L_SD = mean_7((v_S − sg(v_T))²)                 real action channels only
```

`v_T` comes from a frozen forward copy of the FP32 EMA. Its decay is 0.999 with one
update per optimizer step. The ablations share the same student inputs and deployment EMA.

| Run | EMA input for distillation | Question |
|---|---|---|
| **`aefd` (default)** | Both camera images replaced by their nominal counterparts | How well does the cross-view student perform? |
| `augfm` | No teacher forward | What does distillation add to flow matching? |
| `same_view` | The exact augmented student observation | What does the nominal view add to temporal averaging? |

In AEFD and `same_view`, `λ(u)` is zero for updates 1–2,000, ramps linearly to `0.07`
over updates 2,001–4,000, and stays there through update 30,000. The deployment
EMA advances in every run from the first update. In `augfm`, `λ(u)` stays zero.
The historical arms use 30k updates, global microbatch 64 × accumulation 4 at 8 ranks
(effective batch 256, 7.68M rows), LR 5e-5 → 3e-5 with 1k warmup, online augmentation
probability 0.6 and paraphrase probability 0.5.

### Camera pairs v3

The [v3 design](docs/experiments/2026-12-20-paired-v3-plan.md) and
[execution plan](docs/experiments/2026-12-20-paired-v3-execution-plan.md) use all 2,000
demonstrations. The cache holds 338,575 same-state pairs with two external camera
poses. In `pairs_camera_v3_min10`, a perturbed first frame must retain at least
`min(10, clean target pixels)` for each target. The loader still supports legacy
v3 manifests. Each pair shares one instruction, with a 50% chance of a verified
rewrite. Each view gets independent color jitter and a 30% chance of one
of seven mild sensor operations. Training and evaluation mask the wrist.

All three arms share the image and language prefix across two flow samples per view.
The [v3 defaults](aefd/arms.py) use 192 pairs per update (`--batch 64 --accum 3`).
C uses flow matching alone.
D adds symmetric MSE and E uses demonstration-guided mutual distillation. Both
coefficients ramp to 0.10 over the first 500 updates.

Set `DATA_ROOT` to the LIBERO directory containing `hdf5/` and the camera cache.
The training previews use `configs/machine.local.yaml`. Check that the three
manifest digests match and that `min_target_pixels` is 10.

```bash
# Optional read-only check of the existing cache. A fresh build uses VERSION=v3 bash scripts/build_paired.sh.
.venv/bin/python -m aefd.data.paired_cache --version v3 --verify \
    --data-root "$DATA_ROOT" --out "$DATA_ROOT/pairs_camera_v3_min10"
for arm in paired_fm_v3 paired_mse_v3 paired_msd_v3; do
    bash scripts/cluster_train.sh "$arm" --data "$DATA_ROOT/pairs_camera_v3_min10/train" --tag _s42 --dry-run
done
```

Use the 30k `final_ema` checkpoints for standard LIBERO and LIBERO-Plus. The v3
training set includes the old development episodes, so they cannot serve as a held-out test.

### Paired-protocol arms (v2)

Five arms of the [December 18 design](docs/experiments/2026-12-18-demonstration-guided-mutual-self-distillation.md)
use the online model without an EMA teacher. They are `clean_fm` (A), `pert_fm` (B),
`paired_fm` (C), `paired_mse` (D) and `paired_msd` (E). Each keeps the wrist masked and
uses a fixed instruction per demonstration and view.

The [30k EMA results](docs/experiments/2026-12-20-paired-libero/results.md) cover
10,030 LIBERO-Plus instances and 2,000 LIBERO trials for D and E. The
[comparison with the two-camera baselines](docs/experiments/2026-12-20-paired-libero.md)
breaks down the drop by task and tests how camera motion and blur affect the predicted actions.

Paired training uses a compact set of embedding rows, variable-length FlashAttention
on supported GPUs and sharded gradient reduction across ranks. Both student and EMA
exports retain the full vocabulary. For a short speed test with no checkpoint writes,
see the [training benchmark](docs/AEFD.md#paired-training-performance).

On 8 × A100 80 GB, use `--gpus 8 --batch 128 --accum 2` for 16 pairs per GPU and
256 pairs per update. A [42-update comparison](docs/experiments/2026-12-18-paired-performance.md)
with the original paired trainer measured 148.3 to 183.7 pairs/s after warmup.
Keep the microbatch the same across the arms you compare. The default remains
`--batch 64 --accum 4`.

With `DATA_ROOT` and `LIBERO_HOME` configured, `GPUS=1 bash scripts/build_paired.sh` builds
`$DATA_ROOT/pairs_fixed_v2`. Set `paired_data` in the machine profile to its `train/` directory
or pass `--data` explicitly. Use matching `final_ema` checkpoints and a fresh output directory
per arm and policy noise seed.

```bash
PAIRS_FIXED="$DATA_ROOT/pairs_fixed_v2"
python -m aefd.launch paired_msd --data "$PAIRS_FIXED/train" --dry-run
python -m aefd.eval.paired_libero --ckpt "$CHECKPOINT" --dev-manifest "$PAIRS_FIXED/dev.json" --out "$RESULTS"
python -m aefd.eval.compare_paired "$RESULTS_C" "$RESULTS_D" "$RESULTS_E" --out contrast.json
```

For cache compatibility, repeated noise seeds and the common valid evaluation set, see the
[paired protocol](docs/AEFD.md#paired-protocol-arms-december-18-design) and
[performance measurements](docs/experiments/2026-12-18-paired-performance.md).

## Quick start

Configure the machine paths and child environment once in a local YAML profile.

```bash
cp -n configs/machine.example.yaml configs/machine.local.yaml   # edit paths once
source .venv/bin/activate
python -m aefd.launch --dry-run              # inspect the resolved command without launching
python -m aefd.launch --seed 42 --tag _s42   # equivalent to bash scripts/train.sh aefd --seed 42 --tag _s42
```

Select an ablation explicitly with `python -m aefd.launch augfm` or
`python -m aefd.launch same_view`. Each writes to a separate output directory.

Experiment defaults are in `configs/train.yaml`. CLI overrides include `--steps`, `--batch`,
`--accum`, `--workers` per rank, `--gpus`, `--out` and `--no-compile`. Outputs go to `runs/direct_base_<arm><tag>` with
`args.json`, `metrics.jsonl`, student and EMA checkpoints and `aefd.json` metadata.
The loader transfers uint8 pixels in pinned batches. On supported CUDA devices the
active EMA teacher updates in one pass. Use `--no-fused-ema` for separate updates.

## Environment and checks

```bash
bash scripts/setup.sh                     # pinned OpenPI environment
source .venv/bin/activate
python -m pytest tests -q                 # runs CPU and visible-GPU tests
ruff check aefd tests
```

`scripts/setup.sh` creates the root environment `.venv` from `pyproject.toml` and uses the
pinned OpenPI submodule as a path dependency. OpenPI's patched Transformers modules are served
directly from that submodule by `aefd.transformers_patch` at import time, so the installed
Transformers package stays clean and no patch files are copied. Evaluation imports LIBERO in-process.
`scripts/setup.sh` and `scripts/magick_libs.sh` build the isolated libMagickWand path needed by
`wand` without putting a whole environment's `lib/` ahead of torch's C++ runtime.

The [AEFD guide](docs/AEFD.md) covers the data, checkpoint format and evaluation protocol.
Older direct-Base checkpoints under `runs/direct_base_ecsd_*` remain readable in place.
Pass their existing directory to `--ckpt`. The older `runs/aefd` experiment used a different initialization.

## Evaluation

```bash
python -m aefd.eval.cluster all --ckpt runs/direct_base_aefd_s42/final_ema \
  --libero-plus "$LIBERO_PLUS" --libero-home "$LIBERO_HOME" --bench both \
  --out runs/eval_aefd_s42_ema --gpus 8 --shards 8
```

The reference protocol uses one trial per LIBERO-plus instance, per-suite step
budgets, benchmark `task.language`, `env.seed(7)` before every reset, runtime EGL context binding,
`--flow-steps 10 --replan-steps 5`. The input contract (`action_horizon`, `discrete_state`,
`max_token_len`) is read from the checkpoint's `aefd.json`. Each output directory records
`protocol.json` and refuses to resume under a mismatched protocol.

Fresh ten-step evaluations capture CUDA Graphs on demand for batch sizes 1 through 16.
The simulator caches the last compiled scene. It skips unused RGB frames
between decisions and preserves sensor noise draws for all five LIBERO-plus transforms.
Existing queues keep the settings recorded in `protocol.json`. Use `--graph-batches 4 8` to choose specific
sizes or `--no-graphs --no-fast-sim` to disable both optimizations.
See [performance options](docs/AEFD.md#performance-options) and the
[measured results](docs/experiments/2026-12-16-aefd-performance.md).

## Code

| Path | Purpose |
|---|---|
| `aefd/train.py` | AEFD and ablation trainer, schedule, losses, EMA sync, logging |
| `aefd/launch.py` | config-driven CLI that builds and runs the per-rank torchrun command |
| `aefd/ema.py`, `aefd/ema_fused.py` | FP32 EMA of trainable weights and BF16 teacher updates |
| `aefd/optim.py` | FP32 master-weight AdamW with rank sharding, gradient clipping |
| `aefd/checkpoint.py` | OpenPI-compatible student/EMA checkpoint export |
| `aefd/model.py`, `aefd/flow.py` | shared model, input normalisation, augmentation and flow pass |
| `aefd/data/` | matched-view pair cache, verification and loaders; `paired_cache.py` builds the strict paired cache |
| `aefd/eval/` | EGL-guarded evaluation client and resumable work queue; `paired_libero.py` runs the paired PSR evaluation |
| `tools/` | alignment, stream and numerical checks; checkpoint conversion |
| `tests/` | unit, launcher, device and regression tests |
