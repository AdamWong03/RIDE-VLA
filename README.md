# RIDE-VLA / AEFD

Action-Expert Functional Distillation for pi0.5, built on the pinned OpenPI submodule.
A clean EMA teacher and a perturbed student see observations of the same physical state.
The teacher's frozen action expert decodes the student's per-layer prefix; its seven
physical action velocities are matched to the clean teacher's. Native 32-channel flow
matching remains the supervised objective.

[Method and input contract](docs/ECSD.md)

## Status

Previous pre-fix training runs, calibration reports and evaluation outputs have been deleted
(pure-BF16 AdamW stalled updates at `lr=5e-5`, the offline cache only contained 3 of 6
perturbation categories, `PairedDataset` dropped the final `horizon - 1` frames per episode,
and multi-env EGL evaluation lacked per-call context binding). No historical arm-to-baseline
number is kept in the repository; all arms should be rebuilt and re-evaluated with the fixed
offline cache, FP32 master-weight trainer and EGL-guarded evaluator.

## Environment and checks

```bash
cp .env.example .env                      # fill machine paths
bash scripts/setup.sh                    # pinned OpenPI environment and local checkpoint
source third_party/openpi/.venv/bin/activate
export PYTHONPATH=.
python -m pytest tests -k "not cross_expert" -q
ruff check ecsd tests tools
```

The model environment is `third_party/openpi/.venv`; the root `pyproject.toml` records
imports and checks, rather than defining a second training environment. OpenPI's
pinned Transformers replacements are installed by setup. Set `WITH_LIBERO=1` for
simulator dependencies in this same environment: evaluation loads the model in-process.
The benchmark source and assets must be available separately via `LIBERO_HOME`/`PYTHONPATH`.

## Data and training (8xA100 defaults)

```bash
# Build offline same-state pair cache (all 6 categories, LIBERO-plus-aligned camera moves, 4 variants)
MUJOCO_GL=egl python -m ecsd.data.render_cache \
  --lerobot-root "$LEROBOT_SUITE" --hdf5-root "$HDF5_ROOT" \
  --suite "$SUITE" --out "$CACHE/$SUITE"

# Gate C gradient calibration (writes runs/calib/grad_share.json and exits)
bash scripts/train.sh calibrate

# AEFD and paired-FM control arms (defaults: 8xA100, global batch 64, 30k steps, horizon 10,
# FP32 master-weight sharded AdamW, saves both student and EMA checkpoints every 5k & final)
bash scripts/train.sh aefd aefd
bash scripts/train.sh fm   fm
```

Or invoke the trainer directly (single `--norm-stats` drives both dataset space and saved assets):

```bash
torchrun --nproc_per_node 8 -m ecsd.train \
  --init "$ECSD_INIT" --norm-stats "$ECSD_NORM_STATS" \
  --data "$ECSD_PAIRS" --out runs/aefd \
  --aefd-calibration runs/calib/grad_share.json
```

For the paired-FM control, keep the configuration identical and replace
`--aefd-calibration ...` with `--aefd-weight 0`, using a separate output directory.
Calibration is specific to the chosen data/checkpoint and must be rerun when the cache changes.

## Evaluation

```bash
python -m ecsd.eval.cluster all --ckpt runs/aefd/final_ema --libero-plus "$LIBERO_PLUS" \
  --libero-home "$LIBERO_HOME" --bench both --out runs/eval_aefd_ema --gpus 8 --shards 8
```

The protocol matches the reference client: one trial per LIBERO-plus instance (50 per plain
LIBERO task), per-suite step budget (220/280/300/520), benchmark `task.language`,
`env.seed(7)` before every reset, runtime EGL context binding (`egl_context_guard=true`),
`--flow-steps 10 --replan-steps 5`. The input contract (`action_horizon`, `discrete_state`,
`max_token_len`) is read from the checkpoint's `aefd.json`. Each output directory records
`protocol.json` and refuses to resume under a mismatched protocol. `--per-track 4` is a
112-instance coverage check, not a full benchmark result.

## Code

| Path | Purpose |
|---|---|
| `ecsd/data/render.py`, `cameras.py`, `pairs.py`, `render_cache.py` | offline 6-category same-state pair cache builder |
| `ecsd/data/pairset.py` | paired images, raw state, LeRobot-padded normalised action chunks |
| `ecsd/model.py` | common model/input path; state normalised once |
| `ecsd/flow.py` | per-layer prefix capture and teacher cross decode |
| `ecsd/train.py` | FM + 7-channel AEFD, FP32 master AdamW, FP32 EMA saving, calibration |
| `ecsd/eval/` | EGL-guarded evaluation client and resumable work queue |
| `tools/` | alignment/render/numerical checks and checkpoint conversion |
| `tests/` | unit and regression tests |
