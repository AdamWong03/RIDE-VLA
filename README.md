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
The default schedule uses 30k updates, global microbatch 64 × accumulation 4 at 8 ranks
(effective batch 256, 7.68M rows), LR 5e-5 → 3e-5 with 1k warmup, online augmentation
probability 0.6 and paraphrase probability 0.5.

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
`--gpus`, `--out` and `--no-compile`. Outputs go to `runs/direct_base_<arm><tag>` with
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
| `aefd/data/` | matched-view pair cache, verification and loaders |
| `aefd/eval/` | EGL-guarded evaluation client and resumable work queue |
| `tools/` | alignment, stream and numerical checks; checkpoint conversion |
| `tests/` | unit, launcher, device and regression tests |
