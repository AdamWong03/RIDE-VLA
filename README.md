# RIDE-VLA / AEFD

Action-Expert Functional Distillation for pi0.5, built on the pinned OpenPI submodule.
A clean EMA teacher and a perturbed student see observations of the same physical state.
The teacher's frozen action expert decodes the student's per-layer prefix; its seven
physical action velocities are matched to the clean teacher's. Native 32-channel flow
matching remains the supervised objective.

[Method and input contract](docs/ECSD.md) ·
[Pre-AEFD measurements](docs/experiments/prior-work.md) ·
[Separate historical experiments](docs/experiments/prior-work.md)

## Status

The first 30k AEFD/control runs have partial results, but used an incorrect training
state transform and evaluated different subsets. Their evaluation also ran a loop whose
Robot-Initial-States and Objects-Layout handling was wrong, which is what the "reference
gap" in this repository was: on the released pi0.5 checkpoint the same instances read
25.4% and 60.8% there and 84.9% and 80.0% here, and the sweep as a whole moved from 67.3%
to 84.0% case-weighted on `libero_spatial` (2,402 instances) against a published 84.7%.
Those records are deleted rather than corrected in place. The old runs do **not**
establish AEFD's effectiveness, and no arm-to-published comparison is quoted until both
arms are re-measured.

Current code fixes raw-state handling, limits AEFD to seven physical channels and
calibrates the weight for `FM + lambda * AEFD`. No change to the cross-decoding mechanism
is made.

## Environment and checks

```bash
cp .env.example .env                      # fill machine paths
bash scripts/setup.sh                    # pinned OpenPI environment and local checkpoint
source third_party/openpi/.venv/bin/activate
export PYTHONPATH=.
python -m pytest tests -q
ruff check ecsd tests tools
```

The model environment is `third_party/openpi/.venv`; the root `pyproject.toml` records
imports and checks, rather than defining a second training environment. OpenPI's
pinned Transformers replacements are installed by setup. Set `WITH_LIBERO=1` for
simulator dependencies in this same environment: evaluation loads the model in-process.
The benchmark source and assets must be available separately via `LIBERO_HOME`/`PYTHONPATH`.

## Data and training

```bash
python -m ecsd.data.render_cache --help
python tools/check_cross_expert.py --checkpoint "$CKPT" --batch 4

# Calibrate only, then exit. Use the same checkpoint/data/settings as training.
python -m ecsd.train --init "$CKPT" --norm-stats "$STATS" \
  --dataset-stats "$STATS" --data "$CACHE" --out runs/calibration \
  --steps 30000 --batch 4 --calibrate-grad-share 16 --calibrate-target 0.15

# Applied weight is loaded, logged and saved. Choose batch/GPU settings for your hardware.
python -m ecsd.train --init "$CKPT" --norm-stats "$STATS" \
  --dataset-stats "$STATS" --data "$CACHE" --out runs/aefd \
  --steps 30000 --batch 4 --aefd-calibration runs/calibration/grad_share.json
```

For the paired-FM control, keep the configuration identical and replace
`--aefd-calibration ...` with `--aefd-weight 0`, using a separate output directory.
For multiple GPUs use `torchrun --nproc_per_node N -m ecsd.train ...`; `--batch` is global.
Calibration is specific to the chosen data/checkpoint and is not automatically run by training.

## Evaluation

```bash
python -m ecsd.eval.cluster all --ckpt "$CKPT" --libero-plus "$LIBERO_PLUS" \
  --libero-home "$LIBERO_HOME" --bench both --out runs/eval --gpus 8 --shards 8
```

The protocol is the reference client's, with no switches to move it: one trial per
instance, the benchmark's per-suite step budget (220/280/300/520), the benchmark's own
`task.language` prompt, `env.seed = 7` for every environment, `--flow-steps 10
--replan-steps 5`. What a checkpoint cannot inherit is its input contract, so it is read
from the checkpoint's `aefd.json` -- action horizon, `discrete_state` and token length --
and a checkpoint without one is rejected rather than guessed at. Each output directory
records the protocol and refuses to resume under a different one. `--per-track 4` is a
112-instance coverage check, not a full benchmark result.

## Code

| Path | Purpose |
|---|---|
| `ecsd/data/pairset.py` | paired images, raw state, normalised action labels |
| `ecsd/model.py` | common model/input path; state normalised once |
| `ecsd/flow.py` | per-layer prefix capture and teacher cross decode |
| `ecsd/train.py` | FM + seven-channel AEFD, FP32 EMA, gradient calibration |
| `ecsd/eval/` | evaluation and resumable queue |
| `tools/` | alignment/render/numerical checks and conversion utilities |
| `tests/` | regression tests |

Obsolete teacher-sampling/filter code and generated-state substitution code were removed.
Their source remains in Git history at `62618b1`; historical measurements are kept in docs.
