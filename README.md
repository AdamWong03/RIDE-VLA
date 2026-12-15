# RIDE-VLA / ECSD

Cross-view self-distillation for pi0.5, built on the pinned OpenPI submodule.

The training comparison starts every arm from the released `pi05_base_jax2pt` checkpoint and gives
the student only the perturbed view from the first update. All parameters (VLM and action expert)
train with the native 32-channel flow-matching loss:

```
L = L_FM + λ(u) · L_SD
L_FM = mean_32((v_S − u_t)²)                    every row
L_SD = mean_7((v_S − sg(v_T))²)                 real action channels only
```

`v_T` is the no-grad decode of a full-model FP32 EMA (decay 0.999, updated once per optimizer step)
on one of three matched views:

| Arm | Student view | Teacher view | Purpose |
|---|---|---|---|
| `augfm` | perturbed | none | matched FM control |
| `ecsd` | perturbed | same-frame nominal images in both camera slots, identical tokens/state/flow | nominal-view self-distillation |
| `same_view` | perturbed | the exact student observation | temporal EMA control |

`λ(u)` is zero for updates 1..2,000, ramps linearly to `0.07` over updates 2,001..4,000, and stays
there through update 30,000. The deployment EMA advances in every arm from the first update.
Defaults: 30k updates, global microbatch 64 × accumulation 4 at 8 ranks (effective batch 256,
7.68M rows), LR 5e-5 → 3e-5 with 1k warmup, online augmentation 0.6, paraphrase 0.5.

## Quick start

Machine paths and the child environment live in one YAML profile; no shell environment prefixes are
needed:

```bash
cp configs/machine.example.yaml configs/machine.local.yaml   # edit paths once
source .venv/bin/activate
python -m ecsd.launch ecsd --seed 42 --tag _s42               # or: bash scripts/train.sh ecsd --seed 42 --tag _s42
python -m ecsd.launch ecsd --dry-run                           # print the exact torchrun command
```

Experiment defaults are in `configs/train.yaml`; CLI flags override any field (`--steps`, `--batch`,
`--gpus`, `--out`, `--no-compile`, …). Outputs go to `runs/direct_base_<arm><tag>` with
`args.json`, `metrics.jsonl`, `step_*/final` checkpoints and `aefd.json` metadata.

## Environment and checks

```bash
bash scripts/setup.sh                     # pinned OpenPI environment
source .venv/bin/activate
python -m pytest tests -q                 # runs CPU and visible-GPU tests
ruff check ecsd tests
```

`scripts/setup.sh` creates the single root environment `.venv` from the root `pyproject.toml`; the
pinned OpenPI submodule is a path dependency. OpenPI's patched Transformers modules are served
directly from that submodule by `ecsd.transformers_patch` at import time, so the installed
Transformers package stays clean and no patch files are copied. Evaluation imports LIBERO in-process;
`scripts/setup.sh` and `scripts/magick_libs.sh` build the isolated libMagickWand path needed by
`wand` without putting a whole environment's `lib/` ahead of torch's C++ runtime.

Data, input/output contract and evaluation protocol: [docs/ECSD.md](docs/ECSD.md).

## Evaluation

```bash
python -m ecsd.eval.cluster all --ckpt runs/direct_base_ecsd_s42/final_ema \
  --libero-plus "$LIBERO_PLUS" --libero-home "$LIBERO_HOME" --bench both \
  --out runs/eval_ecsd_s42_ema --gpus 8 --shards 8
```

The protocol matches the reference client: one trial per LIBERO-plus instance, per-suite step
budgets, benchmark `task.language`, `env.seed(7)` before every reset, runtime EGL context binding,
`--flow-steps 10 --replan-steps 5`. The input contract (`action_horizon`, `discrete_state`,
`max_token_len`) is read from the checkpoint's `aefd.json`; each output directory records
`protocol.json` and refuses to resume under a mismatched protocol.

## Code

| Path | Purpose |
|---|---|
| `ecsd/train.py` | direct-from-Base three-arm trainer, schedule, losses, EMA sync, logging |
| `ecsd/launch.py` | config-driven CLI that builds and runs the per-rank torchrun command |
| `ecsd/ema.py` | full-model FP32 EMA shadow and reference copy |
| `ecsd/optim.py` | FP32 master-weight AdamW with rank sharding, gradient clipping |
| `ecsd/checkpoint.py` | OpenPI-compatible student/EMA checkpoint export |
| `ecsd/model.py`, `ecsd/flow.py` | shared model, input normalisation, augmentation and flow pass |
| `ecsd/data/` | matched-view pair cache, verification and loaders |
| `ecsd/eval/` | EGL-guarded evaluation client and resumable work queue |
| `tools/` | alignment, stream and numerical checks; checkpoint conversion |
| `tests/` | unit, launcher, device and regression tests |
