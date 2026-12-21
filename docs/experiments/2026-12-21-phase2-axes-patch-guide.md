# Phase 2A / 2B 单因子 4 轴配对接线说明

本文件记录 `feat/paired-v3-axes` 模块合入 `aefd` 后的接线方式和启动参数。所有新行为默认关闭，既有 `paired_fm_v3` / `paired_mse_v3` / `paired_msd_v3` 的数据、RNG、损失与日志保持不变。

## 模块与入口

- `aefd/data/axes_v3.py`：4 轴概率校验/采样（`camera 0.45 / sensor 0.20 / photometric 0.15 / language 0.20`）、单侧 `photometric` 强抖动、单因子配对构造、按 `pair_axis` 聚合权重的 `AxisStatsTracker` 和配置解析。
- `aefd/data/pairset.py`：`PairedDataset(axis_probs=..., photometric_params=...)` 的单因子采样路径；只有 `camera` 轴读取缓存中的扰动图，`sensor` 只在扰动侧施加一次 `sensor_v3`，`photometric` 只在扰动侧施加光度扰动，`language` 两路共用同一张干净图并分别使用原文/核准改写。
- `aefd/model.py` / `aefd/objective.py`：`paired_camera_observation(..., color_jitter=..., dual_prompt=...)` 和 `paired_step_v3(..., perturbed_fm_weight=...)`；4 轴模式关闭旧的两路统一颜色增强与独立传感器增强，以保证单因子隔离。
- `aefd/diagnostics.py`：诊断批次同步使用轴模式的观测构造与 `perturbed_fm_weight` 的 FM 梯度。
- `aefd/train.py` / `aefd/launch.py`：新增启动参数，按窗口汇总各轴计数和 E 权重统计，并写入 `training.json` 的 `axes` 配置。

## 启动参数

```bash
# Phase 2A：4 轴单因子池，10k 完整 cosine
bash scripts/cluster_train.sh paired_mse_v3 \
  --config runs/paired_perf_20261218_q6l6ue/production/paired_a100.yaml \
  --data /nfs/ofs-llm-ssd/user/shengrenren_i/data/libero/libero/pairs_camera_v3_min10/train \
  --gpus 8 --batch 64 --accum 3 --seed 42 --steps 10000 --pair-axes --tag _axes10k_s42

# Phase 2B：在 2A 基础上取消扰动路 GT FM 损失
bash scripts/cluster_train.sh paired_msd_v3 \
  --config runs/paired_perf_20261218_q6l6ue/production/paired_a100.yaml \
  --data /nfs/ofs-llm-ssd/user/shengrenren_i/data/libero/libero/pairs_camera_v3_min10/train \
  --gpus 8 --batch 64 --accum 3 --seed 42 --steps 10000 --pair-axes \
  --perturbed-fm-weight 0.0 --tag _axes_nopertfm10k_s42
```

可选覆盖：

- `--axis-probs '{"camera":0.45,"sensor":0.20,"photometric":0.15,"language":0.20}'`
- `--photometric-params '{"brightness":[0.5,1.5],"contrast":[0.45,1.55],"saturation":[0.35,1.65],"gamma":[0.7,1.4]}'`
- `--perturbed-fm-weight 0.0`（Phase 2B；默认 `1.0` 保持旧的两路 50/50 FM）
- 任意轴参数都会自动启用 `--pair-axes`，并把 `--sensor-aug-prob` 归零以维持单因子隔离。

`language` 轴的改写来自既有核准改写库；轴上不依赖 `--paraphrase-prob`。`photometric` 的默认范围来自模块初始值，正式启动 Phase 2 前仍应按 LIBERO-Plus Light 的强度/分布校准并把最终配置记录在 `training.json`。

## 日志与验证

- `metrics.jsonl` 新增按轴字段：
  - `axis_<axis>_count`、`axis_<axis>_active`
  - `axis_<axis>_gap_mean`
  - `axis_<axis>_sd_weight_mean` / `axis_<axis>_sd_weight_std`
  - `axis_<axis>_sd_alpha_mean` / `axis_<axis>_sd_alpha_std`
  - `axis_<axis>_sd_direction_agree_rate`
- `training.json` 记录 `axes` 配置，包含轴概率、光度参数和 `perturbed_fm_weight`。
- 性能约束：
  - `AxisSampler` 在 dataset 初始化时预计算 CDF，采样路径只做一次 `random()` + `bisect_right`；
  - 非 `camera` 轴不解码缓存中的扰动图；`language` 轴两路共享一次预处理；
  - 光度扰动在 DataLoader worker 内用 OpenCV 的 256 项 LUT 与单次 3×3 色彩矩阵变换完成（224×224 实测约 0.9 ms/张，替代逐样本 NumPy 浮点链；`torch.compile` 无法编译 PIL/NumPy 单样本路径），轴模式关闭 GPU 统一颜色增强；
  - 轴权重统计按日志窗口在 CPU 汇总，随既有 `stats` 做一次小向量 `all_reduce`，不在每个 microbatch 上同步 GPU 标量；每个窗口的五个统计向量打包后只做一次 GPU→CPU 拷贝；关闭 `--pair-axes` 时不产生额外开销；
  - 清空的腕图与 padding 槽共用一个零张量和空 mask，减少每 microbatch 的 zero-fill 分配。
- 回归覆盖：`tests/test_axes_v3.py`（模块与统计）、`tests/test_camera_v3.py`（单因子数据集、双 prompt、`perturbed_fm_weight=0` 梯度隔离）、`tests/test_train_direct.py` / `tests/test_train_launcher.py`（CLI 与 dry-run）。
