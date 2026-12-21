# Phase 2A / 2B 接线说明（分支 `feat/paired-v3-axes`）

本分支新增了零侵入、可独立单测的 4 轴单因子配对模块，不修改 `aefd` 分支上正在运行 Phase 1 E（`106594776`）的默认行为：

- `aefd/data/axes_v3.py`：4 轴概率校验/采样（`camera 0.45 / sensor 0.20 / photometric 0.15 / language 0.20`）、单侧 `photometric` 强抖动、单因子配对构造（`build_single_factor_pair`）、以及按 `pair_axis` 统计 `sd_weight_mean/std`、`sd_alpha_mean/std`、`sd_direction_agree_rate` 的 `AxisStatsTracker`。
- `tests/test_axes_v3.py`：上述逻辑的完整单元测试。

等 Phase 1（`106594776`）的 30k 结果落盘后，按门控只需在已有 4 个文件里接入约 40–60 行代码即可启动 Phase 2A 或 2B：

## 1. `aefd/data/pairset.py`
在 `PairedDataset.__init__` 增加可选参数 `axis_probs: Mapping[str, float] | None = None` 与 `photometric_params: Mapping[str, tuple[float, float]] | None = None`。当 `axis_probs` 非空时：
- `reseed` 中增加 `self.axis_rng = np.random.default_rng([self.seed, 3])` 和 `self.text_rng = np.random.default_rng([self.seed, 4])`；
- `__getitem__` 中调用：
  ```python
  axis = sample_axis(self.axis_rng, self.axis_probs)
  pair = build_single_factor_pair(
      axis,
      clean_image=episode.images["agentview_image"].frame(frame),
      camera_perturbed_image=variant["images"]["agentview_image"].frame(frame),
      canonical_prompt=episode.task,
      rewrites=None if self.paraphrases is None else self.paraphrases.get(episode.task),
      pixel_rng=self.sensor_rngs["perturbed"],
      text_rng=self.text_rng,
      photometric_params=self.photometric_params,
  )
  ```
- 将 `pair.clean_image` / `pair.perturbed_image` 经过 `preprocess_frame(..., self.image_size).transpose(2, 0, 1)` 写入 `images_clean` / `images_perturbed`；
- `"prompt": pair.prompt_clean`、`"prompt_perturbed": pair.prompt_perturbed`，并在 `"meta"` 中合并 `pair.meta_fields()`。

## 2. `aefd/model.py`（`paired_camera_observation`）
支持可选 `color_jitter=False` 和 `dual_prompt=False`：
- 在 4 轴单因子模式下传入 `color_jitter=False`（关闭原 v3 对全部 `2B` 行的统一颜色增强）；
- 当 `dual_prompt=True`（或样本中存在 `prompt_perturbed != prompt`）时，不再 `tokens.repeat(2, 1)`，而是对 `[*batch["prompt"], *batch["prompt_perturbed"]]` 编码一次（保持与历史 `_paired_prompt` 相同的打包宽度）。

## 3. `aefd/objective.py`（仅 Phase 2B 需要）
在 `paired_step_v3` 函数签名增加 `perturbed_fm_weight: float = 1.0`（默认 `1.0` 完全兼容既有 C/D/E）：
```python
if perturbed_fm_weight == 1.0:
    fm_row = 0.5 * (clean_row + perturbed_row)
else:
    denom = 1.0 + float(perturbed_fm_weight)
    fm_row = (clean_row + float(perturbed_fm_weight) * perturbed_row) / denom
```
Phase 2B 传入 `perturbed_fm_weight=0.0` 时，严格等价于 `fm_row = clean_row`（扰动路无 GT FM 梯度，但仍共享示范 `u_t` 计算 E 的方向权重）。

## 4. `aefd/train.py`
- 在训练循环初始化 `axis_tracker = AxisStatsTracker()`；
- 每个 microbatch 结束后（或在日志窗口上）将 `meta["pair_axis"]` 与 detached 的 `weight_row`、`alpha_row`、`active_row`、`gap_row`、`direction_agree_row` 传入 `axis_tracker.update(...)`；
- 写 `metrics.jsonl` 时 `row.update(axis_tracker.summarize())` 并 `axis_tracker.reset()`；
- 写 `training.json` 时记录 `axes_config(...)`。
