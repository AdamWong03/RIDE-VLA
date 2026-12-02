# RIDE-VLA / AEFD

Action-Expert Functional Distillation for pi0.5, built on the pinned OpenPI submodule.

A mature VLA is `pi0 = D0 ∘ E0`: a vision-language prefix encoder and an action expert that turns
that prefix into an action chunk. A frozen, LIBERO-finetuned `D0` decodes two observations of the
same physical state — the clean one and a perturbed one — and the student encoder `E_theta` is
trained until both decodes agree on the seven robot control channels. `D0` is frozen, so the
gradient of that agreement reaches all 18 VLM layers and the vision tower, and it is also the
expert that is deployed: one expert evaluates and generates, with no second model at inference.

```
L = L_FM + λ · L_AEFD
L_FM   = mean_32((v_S − u_t)²)                      every row, native 32-channel flow matching
L_AEFD = mean_7((P7(v_S) − sg(P7(v_T)))²)           perturbed rows only, λ from a gradient calibration
```

`v_S = D0(E_theta(o_p, l_p), x_t, t)`, `v_T = D0(E0(o_c, l_c), x_t, t)`. FM keeps action
correctness; the distillation teaches the student to drive the deployed action generator under
altered observations. Method, recipe and implementation contract:
[docs/experiments/2026-12-02-aefd-final-method.md](docs/experiments/2026-12-02-aefd-final-method.md).
Data, input/output contract and evaluation protocol: [docs/ECSD.md](docs/ECSD.md).

## Environment and checks

```bash
cp .env.example .env                     # fill machine paths
bash scripts/setup.sh                    # pinned OpenPI environment and local checkpoint
source third_party/openpi/.venv/bin/activate
export PYTHONPATH=.
python -m pytest tests -q
ruff check ecsd tests tools
```

The evaluation path imports LIBERO in-process, which imports `wand`, which needs libMagickWand. Point
`LD_LIBRARY_PATH` at a directory holding libMagickWand and its closure *only* -- `bash
scripts/magick_libs.sh --from <prefix>/lib --out <dir>` builds it, and `scripts/setup.sh` rebuilds it
from `MAGICK_HOME`/`LD_LIBRARY_PATH`. A whole environment's `lib/` also puts its `libstdc++`,
`libgcc_s` and `libgomp` ahead of the ones torch was built against, and a mismatched C++ runtime
aborts inside a kernel with no Python traceback.

The model environment is `third_party/openpi/.venv`; the root `pyproject.toml` records imports and
checks rather than defining a second training environment. OpenPI's pinned Transformers
replacements are installed by setup. Set `WITH_LIBERO=1` for simulator dependencies in this same
environment: evaluation loads the model in-process. The benchmark source and assets must be
available separately via `LIBERO_HOME`/`PYTHONPATH`.

## Data and training (8×A100 defaults)

```bash
# Offline same-state pair cache: all six perturbation categories, LIBERO-plus-aligned camera
# moves, four variants per frame.
MUJOCO_GL=egl python -m ecsd.data.render_cache \
  --lerobot-root "$LEROBOT_SUITE" --hdf5-root "$HDF5_ROOT" \
  --suite "$SUITE" --out "$CACHE/$SUITE"

# Gradient calibration, once per distilling arm: writes runs/calib_<arm>/grad_share.json and exits.
bash scripts/train.sh calibrate aefd
bash scripts/train.sh calibrate direct_vel

# The 2×2 arms. Defaults: 8×A100, global batch 64, 10k steps, lr 1e-5 → 1e-6 over a 500-step
# warmup, 30% clean rows, online augmentation at 0.6, FP32 master-weight sharded AdamW,
# student and EMA checkpoints saved at the end.
bash scripts/train.sh aefd          # frozen expert + shared-expert distillation
bash scripts/train.sh frozen_fm     # frozen expert, FM only
bash scripts/train.sh direct_vel    # trainable expert + frozen-reference output distillation
bash scripts/train.sh full_fm       # trainable expert, FM only
```

Or invoke the trainer directly (one `--norm-stats` drives both the dataset space and the saved
assets):

```bash
torchrun --nproc_per_node 8 -m ecsd.train \
  --init "$ECSD_INIT" --norm-stats "$ECSD_NORM_STATS" \
  --data "$ECSD_PAIRS" --out runs/aefd \
  --aefd-calibration runs/calib_aefd/grad_share.json
```

`--aefd-calibration` and `--aefd-weight` are mutually exclusive and one is required; an FM arm
passes `--aefd-weight 0` and never builds the reference model. A calibration is a measurement of
one configuration's gradients, so the trainer refuses a report measured under a different expert
freeze or clean-row fraction, and it must be rerun when the checkpoint or the cache changes.

## Evaluation

```bash
python -m ecsd.eval.cluster all --ckpt runs/aefd/final_ema --libero-plus "$LIBERO_PLUS" \
  --libero-home "$LIBERO_HOME" --bench both --out runs/eval_aefd_ema --gpus 8 --shards 8
```

The protocol matches the reference client: one trial per LIBERO-plus instance (50 per plain LIBERO
task), per-suite step budget (220/280/300/520), benchmark `task.language`, `env.seed(7)` before
every reset, runtime EGL context binding (`egl_context_guard=true`), `--flow-steps 10
--replan-steps 5`. The input contract (`action_horizon`, `discrete_state`, `max_token_len`) is read
from the checkpoint's `aefd.json`. Each output directory records `protocol.json` and refuses to
resume under a mismatched protocol. `--per-track 4` is a 112-instance coverage check, not a full
benchmark result.

## Code

| Path | Purpose |
|---|---|
| `ecsd/data/render.py`, `cameras.py`, `pairs.py`, `render_cache.py` | offline six-category same-state pair cache builder |
| `ecsd/data/pairset.py` | paired images, raw state, LeRobot-padded normalised action chunks, paraphrase bank |
| `ecsd/model.py` | common model/input path, state normalised once, GPU online photometric/sensor augmentation |
| `ecsd/flow.py` | the joint pass at a given flow state, and the Euler sampler |
| `ecsd/train.py` | FM + seven-channel AEFD against the frozen reference, FP32 master AdamW, evaluation EMA, calibration |
| `ecsd/eval/` | EGL-guarded evaluation client and resumable work queue |
| `tools/` | alignment/render/numerical checks, checkpoint conversion, step-cost benchmark |
| `tests/` | unit and regression tests |
