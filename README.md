# RIDE-VLA

本分支实现 π0.5-LIBERO 的双相机鲁棒性后训练。核心问题是，在示范、初始化、更新步数和学生输入都一致时，**让冻结教师看干净图，能否比只做流匹配或让教师看同一份扰动图多解决任务**。

| 组别 | 训练目标 | 教师图像 | 更新步数 |
| --- | --- | --- | ---: |
| G0 | 直接评测发布权重 | 无 | 0 |
| G1 | 全参数 FM | 无 | 10,000 |
| G2 | FM + DirectVel | 同一状态的干净主图和腕图 | 10,000 |
| G3 | FM + Same-view | 学生在线增强后的同一份图像张量 | 10,000 |
| G1b | 加长的 FM 算力对照 | 无 | 12,000 |

[实验方案](docs/experiments/2026-12-23-posttrain-directvel-plan.md) · [历史结果与方案评审](docs/experiments/2026-12-23-posttrain-directvel-review.md) · [数据、训练和判定细节](docs/AEFD.md)

## 准备环境

使用 Linux、Python 3.11 和 uv。训练依赖支持 BF16 与 FlashAttention 的 NVIDIA GPU。渲染与闭环评测还需要 NVIDIA EGL、ImageMagick、LIBERO 和 LIBERO-Plus 两份独立检出。

```bash
bash scripts/setup.sh
```

安装脚本使用仓库的 [uv.lock](uv.lock) 固定依赖版本。首次安装会从[配置示例](configs/machine.example.yaml) 复制 `configs/machine.local.yaml`。在本地配置中填写模型、数据、分词器和仿真仓库路径。路径可以是绝对路径，也可以相对本仓库根目录。实验超参固定在 [recipe.py](aefd/recipe.py)。

`init` 指向已转换的 `pi05_libero_jax2pt`，其中包含 `model.safetensors`、`aefd.json` 和发布模型自带的归一化统计量。只有 Orbax 权重时，可以用 `.venv/bin/python -m tools.convert_official_checkpoint --source /path/to/pi05_libero --out /path/to/pi05_libero_jax2pt` 转换。

## 数据与自检

已有已审计的 `pairs_posttrain/manifest.json` 时可直接使用。首次构建从原始 HDF5 和 LeRobot 数据读取，`--smoke` 单独输出每套任务的一条示范，正式训练拒绝使用小样本缓存。

```bash
bash scripts/build_pairs.sh --smoke --gpus 1 --workers 2
bash scripts/build_pairs.sh --gpus 2 --workers 5
```

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m aefd.smoke --cuda
.venv/bin/python -m tools.check_policy
bash scripts/train.sh calibrate --dry-run
.venv/bin/python -m aefd.eval.matrix G0 --dry-run
```

`aefd.smoke` 不带 `--cuda` 时只用 CPU 和模拟数据。`tools.check_policy` 在一张 GPU 上用真实图片、发布权重和梯度检查三个训练目标。`--dry-run` 只检查并打印计划。

## 首轮实验

正式配置使用单机 8 卡、全局 batch 64、seed 42。卡数不足时可运行自检和预演，正式训练与评测会在拉起进程前退出。标定只运行一次。G1 可独立训练，G2 和 G3 共用同一份 `calibration.json`。

```bash
set -e
bash scripts/train.sh calibrate
for arm in G1 G2 G3; do
    bash scripts/train.sh "$arm"
done
```

在支持 EGL 的评测节点执行以下命令。G0 只评一次。每个训练组都评测 Student 和 EMA 两份权重，每份覆盖 LIBERO-Plus 的 10,030 例和标准 LIBERO 的 2,000 例。

```bash
set -e
for arm in G0 G1 G2 G3; do
    .venv/bin/python -m aefd.eval.matrix "$arm"
done
.venv/bin/python -m aefd.eval.report
```

默认输出根目录为 `runs/posttrain`。查看 `report/gate.json` 的判定、`report/s42/{final_ema,final}/summary.json` 的成功数和区间，以及同目录的 `units.csv`。若评测中断，重跑同一条评测命令会复用已完成的分块。训练不会覆盖已有运行目录。

**首轮通过后**再做 G1b 和种子 43、44 的验证。完整命令和结果解读见[实验说明](docs/AEFD.md#第二阶段)。
