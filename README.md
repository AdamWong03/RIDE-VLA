# RIDE-VLA / AEFD

基于 OpenPI 的同状态观测自蒸馏研究。**当前主线是从 π0.5 Base 出发的全参数 continuous EMA；较早的冻结 Action Expert 配方是历史对照。**

学生在扰动观测和改写指令上学习动作，EMA 教师读取同物理状态的干净观测和原指令。
两者共享流时间与噪声，训练目标为：

```
L = L_FM + λ(step) · L_SD
L_FM = mean_32((v_student − (noise − action))²)
L_SD = mean_7((v_student − stop_gradient(v_teacher))²)
```

前 10k 步使用官方 LIBERO 数据做 FM，后 20k 步使用 `pairs_v2`。
VLM 与 Action Expert 均训练；教师每步用 FP32 EMA 更新。部署只使用一份 EMA 策略。
蒸馏系数在 10k 边界校准，随后用 2k 步拉升；默认保持到训练结束。

截至 2026-12-15，最终 EMA 的 LIBERO-Plus 计数为增强 FM **9077/10030（90.50%）**、
SD **9073/10030（90.46%）**。尚未证明当前 SD 有稳定增益；也不能把区间包含零解释为等效。
这些是已有单训练种子结果，不能用后续代码修复追溯性地升级其证据强度。

- [当前状态、研发候选与执行入口](docs/experiments/2026-12-15-development-status.md)
- [已完成的诊断与计数](docs/experiments/2026-12-15-distillation-diagnosis.md)
- [已固定的配对闭环协议](docs/experiments/2026-12-15-privileged/protocol.md)
- [历史冻结 Expert 方法](docs/experiments/2026-12-02-aefd-final-method.md)
- [数据与输入输出约定](docs/ECSD.md)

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

## 当前训练入口

配置 `ECSD_INIT` 为 `pi05_base_jax2pt`、`ECSD_PAIRS` 为 `pairs_v2`，并设置
`OFFICIAL_DATA`、`ECSD_NORM_STATS` 和 `ECSD_PARAPHRASES`。以下是启动命令示例，不表示已执行新实验。
默认有效 batch 为 256，训练 30k 步，每个输出目录必须是新的。

```bash
bash scripts/train.sh continuous_ema --sd-target-share=0 --seed=42 --tag=_fm_new
bash scripts/train.sh continuous_ema --sd-target-share=0.2 --seed=42 --tag=_sd_new

# 待验证的有限时段候选；默认 SD_STOP_STEP=0 保持原配方。
SD_STOP_STEP=20000 bash scripts/train.sh continuous_ema --sd-target-share=0.2 --seed=42 --tag=_sd_stop20_new
```

新代码隔离参考模型初始化的随机流；历史结果仍保留其随机流不完全配对的局限。
`SD_STOP_STEP=20000` 表示第 20000 次更新仍可含 SD，第 20001 次起关闭 SD 和教师前向；
FM、优化器与评测 EMA 继续。这个配置尚无训练或闭环结果。

## 数据构建与历史 2×2 训练入口

下面的 2×2 配方以成熟 LIBERO checkpoint 为起点，不能当作当前 continuous EMA 主线的启动命令。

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

`--aefd-calibration` and `--aefd-weight` are mutually exclusive and one is required; a historical FM arm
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
| `ecsd/train.py` | FM + seven-channel AEFD against a frozen or EMA reference, FP32 master AdamW, evaluation EMA, calibration |
| `ecsd/eval/` | EGL-guarded evaluation client and resumable work queue |
| `tools/` | alignment/render/numerical checks, checkpoint conversion, step-cost benchmark |
| `tests/` | unit and regression tests |
