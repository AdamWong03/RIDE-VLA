# RIDE-VLA

> **Branch `opsd` (2026-11-11): current direction.** On-policy self-distillation for pi0.5 on
> openpi: the policy's own grouped LIBERO rollouts, and a same-weights teacher that sees a
> frame of a successful trajectory (privileged reference) supervising the student's own
> flow states, compared against RL on the same interactions. Method, arms and protocol:
> [docs/OPSD.md](docs/OPSD.md); code in `opsd/` and `scripts/opsd/`. Nothing below this note
> is used by it.

**Evidence-Coupled Self-Distillation (ECSD) for robust Vision-Language-Action models.**

> **Status (2026-10-21): research prototype.** CPU unit tests pass, and a 1-GPU 20-step LIBERO smoke run passed (frozen VLM, batch 1): finite loss, EMA step == optimizer step, checkpoint reload with 0 missing keys, and `predict_action` returns finite actions. **8-GPU distributed training and closed-loop LIBERO rollout results are not validated yet.** Do not treat it as an experimentally validated method.

RIDE-VLA is developed on top of [StarVLA](https://github.com/starVLA/starVLA). It keeps Qwen VLM + the GR00T flow-matching action expert, introduces Visual-Action Memory by combining VLM action queries with spatially ordered visual tokens, and applies self-distillation to *the actual action expert's cross-attention responses*. The EMA teacher receives a clean demonstration view; the student receives a task-preserving perturbed view. Both evaluate at identical noisy action and flow time. Only the student is used at inference.

## Core mechanism

```text
Demonstration: RGB views, language, state, action chunk
    |                                  |
    +-> Clean view -> EMA Policy ------+-------> Teacher cross-attention evidence
    |                                  |                    |
    +-> Perturbed view -> Student Policy +--> Student evidence (distilled)
                                          +--> Flow-matching action supervision
```

- Visual-Action Memory: original 32 action-query tokens + a configurable visual-token budget (96 by default).
- No separate Evidence Network: reuse existing cross-attention in GR00T DiT.
- Self-distillation: two late cross-attention responses (configurable), stop-gradient teacher.
- Teacher: complete EMA policy (VLM and action head), frozen, no teacher-side optimizer loss.
- Paired data: sampled photometric/sensor perturbations and **verified** semantic-preserving paraphrases; original state/actions unchanged.
- No claim of automatic task preservation for geometric changes or unverified language substitutions.

## Repository layout

```text
third_party/starVLA/           # git submodule, pinned to upstream 985c223 (2026-10-08)
ride_vla/
    frameworks/intent_vla.py   # IntentVLA framework (ECSD training path)
    frameworks/ecsd_core.py    # memory construction, DiT evidence capture, shared-flow supervision
    frameworks/pi05_intent.py  # the same recipe on pi0.5 (joint-attention evidence locus)
    frameworks/ride_perturbation.py  # task-preserving paired perturbation sampler
    data/teacher_rollout.py    # certified self-distillation: teacher attempts perturbed starts
    data/sim_adapter.py        # what an environment must provide (docs/CERTIFIED_SD.md)
    data/dataset_space.py      # simulator rollout -> the loader's normalized state/action space
    data/trajectory_retargeter.py    # Level-1 states + reference eef paths (no HDF5 needed)
    data/online_demo_generator.py    # MuJoCo rollout worker + bounded success pool
    data/online_state_sampler.py     # mixes generated episodes into a training batch
    data/libero_state_index.py       # LeRobot frame -> original MuJoCo state (camera re-render)
    trainer.py                 # backpropagates total loss, EMA once per optimizer step
    train.py                   # training entrypoint (python -m ride_vla.train)
    serve.py                   # policy server entrypoint for LIBERO evaluation
configs/
    libero_ecsd.yaml           # complete LIBERO training config
    libero_pi05_ecsd.yaml      # the same recipe on pi0.5
    libero_pi05_paired_flow_sd.yaml  # pi0.5, dual-view FM + one-sided action-flow SD
    deepspeed_zero2.yaml       # accelerate + DeepSpeed config
    ds_config.yaml             # DeepSpeed options (copied from the pinned submodule)
scripts/
    train_libero.sh            # 8-GPU training; `smoke` argument for a 1-GPU check
    train_pi05_ecsd.sh         # 8-GPU pi0.5 training; `smoke` argument as well
    eval_libero.sh             # policy server + LIBERO client
tools/
    convert_lerobot_pi05.py    # LeRobot pi0.5 -> StarVLA key layout (813/813 verified)
    check_level1_yield.py      # how many generated episodes a task actually yields
    verify_libero_state_alignment.py  # LeRobot frame <-> original MuJoCo state, with a gate
RIDE_VLA/
    config/                    # merge-only config snippets
    data/                      # paraphrase preparation tool
    tests/                     # CPU unit tests, token-layout check, trainer static check
docs/                          # integration and validation notes
.env.example                   # machine paths template (copy to .env, which is gitignored)
```

The StarVLA code itself is **not** vendored. It is the pinned submodule; our changes live only in `ride_vla/`.

## Environment

Dependencies are declared in `pyproject.toml` (pinned StarVLA submodule as a path dependency, torch 2.6.0+cu126, torchvision 0.21.0, the flash-attn prebuilt wheel, and the rest of `third_party/starVLA/requirements.txt`).

```bash
git submodule update --init --recursive

# uv venv created inside the repo
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e .

# Optional: pytest, or LIBERO/LIBERO-plus eval client deps
uv pip install --python .venv/bin/python -e ".[dev]"
uv pip install --python .venv/bin/python -e ".[libero]"
```

`[tool.uv.sources]` resolves torch/torchvision from the CUDA 12.6 index and installs the pinned StarVLA submodule, so no manual torch/flash-attn steps are needed. Plain `pip` ignores that section; with pip, install `torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126` before `pip install -e .`.

### uv-managed CPython workaround

A uv-managed Python can abort (`SIGABRT`) on basic operations such as `"x" * torch.tensor(2)` because the system `libstdc++` is older than the one it was built against. A small conda env providing a newer libstdc++ (and ffmpeg) fixes it:

```bash
micromamba create -y -p ~/envs/bin -c conda-forge libgcc-ng libstdcxx-ng ffmpeg
export LD_LIBRARY_PATH=~/envs/bin/lib:$LD_LIBRARY_PATH
export PATH=~/envs/bin/bin:$PATH
```

All scripts source `.env` and apply this if `LIBC_ENV` is set. They also export `DS_ACCELERATOR=cuda`, which avoids deepspeed's unrelated MPS-probe abort on the uv interpreter.

Verify:

```bash
.venv/bin/python -c "import torch, flash_attn, starVLA, ride_vla; \
  print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())"
```

## Configuration

Copy `.env.example` to `.env` and fill in the machine paths (`.env` is gitignored). Training hyperparameters live in `configs/libero_ecsd.yaml` and `scripts/train_libero.sh`, not in `.env`.

| Variable | Meaning |
|---|---|
| `RIDEVLA_ENV` | Python environment (default: `<repo>/.venv`) |
| `LIBC_ENV` | conda env with newer libstdc++/ffmpeg |
| `BASE_VLM` | Qwen3-VL-4B-Instruct-Action checkpoint |
| `DATA_ROOT` | LIBERO LeRobot dataset root |
| `RUN_ROOT_DIR` | checkpoint root |
| `PARAPHRASE_BANK` | paraphrase JSON (default: `RIDE_VLA/data/processed_instructions.json`) |
| `WANDB_PROJECT` / `WANDB_ENTITY` | optional logging; W&B runs offline by default (`<run_dir>/wandb`) |
| `CKPT`, `LIBERO_HOME`, `LIBERO_PYTHON` | evaluation only |

Default asset paths are relative to `playground/`, matching the StarVLA convention:

| Item | Default path |
|---|---|
| LIBERO data | `playground/Datasets/LEROBOT_LIBERO_DATA` |
| Qwen3-VL-4B-Instruct-Action | `playground/Pretrained_Models/Qwen3-VL-4B-Instruct-Action` |
| Paraphrase bank | `RIDE_VLA/data/processed_instructions.json` |

The action-token checkpoint contains the `<|action_0|>...<|action_31|>` tokens that IntentVLA appends to the instruction. Rebuild it with:

```bash
python third_party/starVLA/starVLA/model/modules/vlm/tools/add_qwen_special_tokens/add_special_tokens_to_qwen.py \
  --model-id /path/to/Qwen3-VL-4B-Instruct \
  --tokens-file /path/to/langforce_tokens.txt \
  --save-dir playground/Pretrained_Models/Qwen3-VL-4B-Instruct-Action
```

The bundled paraphrase bank is a legacy list-of-strings bank. The sampler intentionally treats it as **unverified**, so language perturbations fall back to the original instruction until you review candidates:

```bash
python RIDE_VLA/data/prepare_verified_paraphrases.py \
  RIDE_VLA/data/processed_instructions.json \
  RIDE_VLA/data/processed_instructions_verified.json
# set "verified": true only for paraphrases you reviewed, then point
# framework.paraphrase_bank at the verified file
```

## Training

```bash
bash scripts/train_libero.sh          # 8 GPUs, ECSD, 50k steps
bash scripts/train_libero.sh smoke    # 1 GPU, 20 steps (validated)
```

The script always runs `train_variant: ecsd`; it freezes the VLM in `smoke` mode and trains it fully otherwise. Checkpoints go to `${RUN_ROOT_DIR}/${RUN_ID}/checkpoints/`, e.g. `steps_50000_pytorch_model.pt`.

| Setting | Value |
|---|---|
| GPUs | 8 |
| per-device batch | 16 |
| grad accumulation | 1 |
| steps | 50000 |
| save / eval / log interval | 10000 / 100 / 100 |
| frozen modules | `ecsd_teacher` (smoke: + `qwen_vl_interface`) |

### pi0.5 (`PI05Intent`)

`ride_vla/frameworks/pi05_intent.py` runs the same recipe on pi0.5. It is a
separate framework rather than a `base_vlm` swap: pi0.5 has no VLM memory /
cross-attending DiT split, so the evidence locus moves to the action-expert states
of the last N shared Gemma layers. See `docs/PI05.md` for the full mapping and the
two upstream issues the port works around.

```bash
# one-time: LeRobot pi0.5 release -> StarVLA key layout
python tools/convert_lerobot_pi05.py --config configs/libero_pi05_ecsd.yaml \
    --checkpoint playground/Pretrained_Models/pi05_libero_base \
    --output openpi_converted_protocol/pi05_libero_starvla/model.safetensors

python RIDE_VLA/tests/check_pi05_intent.py --batch 1   # wiring check
bash scripts/train_pi05_ecsd.sh smoke                  # 1 GPU, 20 steps
NUM_GPUS=2 bash scripts/train_pi05_ecsd.sh             # full run

# k8s pod entry (mounts + venv + library paths); --batch/--steps set the sample budget
bash scripts/cluster_train_pi05.sh --batch 8 --steps 100000 --save-interval 20000
```

## Evaluation

Both benchmarks reuse the same policy server and the same `.venv` (install `.[libero]` once). Set `CKPT`, `LIBERO_HOME` and `LIBERO_PLUS_HOME` in `.env`; `LIBERO_PYTHON` defaults to `.venv/bin/python`.

```bash
bash scripts/eval_libero.sh        # standard LIBERO: libero_10, 50 trials/task
bash scripts/eval_libero_plus.sh   # LIBERO-plus: 4 suites, one per GPU, 1 trial/task

# options (cluster_job.sh prepares a fresh k8s pod and accepts the same flags)
bash scripts/eval_libero_plus.sh --suite libero_goal                       # one suite on GPU0
bash scripts/eval_libero_plus.sh --suite libero_spatial --max-tasks 3     # smoke
bash scripts/eval_libero_plus.sh --suite libero_10 --from 1794 --shard 4  # range split over 4 GPUs
bash scripts/eval_libero_plus.sh --render cpu                             # llvmpipe instead of GPU EGL
```

- Standard LIBERO defaults to `TASK_SUITE_NAME=libero_10`, `NUM_TRIALS_PER_TASK=50`.
- LIBERO-plus runs ~2.5k tasks per suite, one rollout per task, one policy server per GPU. `--shard n` splits the single requested suite into n contiguous task ranges, `--from <id>` starts at that task id, and a shard whose range does not start at 1 writes `logs/<suite>_from<id>.json` so shards never overwrite each other.
- Results and videos go to `${MODEL_ROOT}/results/<libero|libero_plus>/<suite>/<ckpt-folder>/`.
- LIBERO-plus also needs ImageMagick (`wand`); the `bin` conda env provides it and the scripts export its `LD_LIBRARY_PATH`.

Both scripts start `ride_vla.serve` (which registers `IntentVLA`) and then run the corresponding StarVLA client.

## Tests

```bash
python -m pytest -q RIDE_VLA/tests/test_ecsd_core.py RIDE_VLA/tests/test_ride_perturbation.py \
    RIDE_VLA/tests/test_visual_evidence.py
python -m compileall -q ride_vla
python RIDE_VLA/tests/check_ecsd_trainer.py
python RIDE_VLA/tests/check_pi05_visual_evidence.py --batch 1   # visual_attention evidence

# tokenizer assumptions (CPU, needs the -Action checkpoint)
python RIDE_VLA/tests/check_token_layout.py \
  --model /path/to/Qwen3-VL-4B-Instruct-Action
```

The trainer checker is a conservative static check; it does not replace a real forward/backward, optimizer/EMA, checkpoint reload, and inference smoke test.

## Updating StarVLA

```bash
git -C third_party/starVLA fetch origin
git -C third_party/starVLA checkout <new-commit>
git add third_party/starVLA
```

The overlay depends on StarVLA's `baseframework`, framework registry, `GR00T_ActionHeader`, Qwen VLM interfaces and `train_starvla.py`. Re-run the tests and the smoke training after every bump.

## Licensing

StarVLA is MIT-licensed. The submodule retains its own LICENSE and notices. See [NOTICE](NOTICE.md).
