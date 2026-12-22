# RIDE-VLA Phase 2A 四轴双侧 FM 10k 评测结果

2026-12-22，北京时间 · [实验方案](../2026-12-22-phase2a-10k.md) · [逐单元计数](units.csv)

本文件在每组 arm 的全量评测完成后增量更新并 push；数据清单仍为 `pairs_camera_v3_min10`（manifest SHA `fe5f6b6b...`）。三组均从 π0.5 Base 出发、固定 seed 42、10k 步，评测使用各组 10k `final_ema`，LIBERO-Plus 10,030 实例与标准 LIBERO 2,000 实例。

当前已完成并推送：**C、E**；D 仍在训练/评测队列中，完成后每次自动追加列并 push。

> 注意：Phase 2A 改了数据混合、扰动和优化目标，只能在同一批 C/D/E 内比较；Phase 1 的 30k 全套设置和其中途 10k checkpoint 不替代本轮基线。

## 实验组

| 组别 | 方法 | 训练任务 | 评测任务 | 输出目录 | 状态 |
|---|---|---:|---:|---|---|
| C | `paired_fm_v3` | 106653532 | 106658762 | `runs/eval_paired_fm_v3_phase2a_10k_s42` | 已评测（2026-12-22T20:57:39） |
| E | `paired_msd_v3` | 106658498 | 106667520 | `runs/eval_paired_msd_v3_phase2a_10k_s42` | 已评测（2026-12-23T00:15:09） |
| D | `paired_mse_v3` | 106667608 | — | `runs/eval_paired_mse_v3_phase2a_10k_s42` | 训练中/待评测 |

## 总体成功率

| 口径 | C10k | E10k |
|---|---:|---:|
| LIBERO-Plus 七类等权 | 79.46% | 79.60% |
| LIBERO-Plus 按实例 | 78.83% (7,907/10,030) | 79.06% (7,930/10,030) |
| Plus · Camera Viewpoints | 78.74% (1,259/1,599) | 79.49% (1,271/1,599) |
| Plus · Sensor Noise | 63.84% (1,022/1,601) | 65.21% (1,044/1,601) |
| LIBERO 按实例 | 96.50% (1,930/2,000) | 95.65% (1,913/2,000) |

## LIBERO-Plus 各类扰动（10k）

| 分项 | C10k | E10k |
|---|---:|---:|
| Background Textures | 87.17% (938/1,076) | 86.52% (931/1,076) |
| Camera Viewpoints | 78.74% (1,259/1,599) | 79.49% (1,271/1,599) |
| Language Instructions | 83.99% (1,291/1,537) | 84.45% (1,298/1,537) |
| Light Conditions | 83.63% (955/1,142) | 82.75% (945/1,142) |
| Objects Layout | 82.95% (1,265/1,525) | 81.05% (1,236/1,525) |
| Robot Initial States | 75.94% (1,177/1,550) | 77.74% (1,205/1,550) |
| Sensor Noise | 63.84% (1,022/1,601) | 65.21% (1,044/1,601) |

## LIBERO-Plus 各任务集（10k）

| 任务集 | C10k | E10k |
|---|---:|---:|
| libero_10 | 71.89% (1,811/2,519) | 70.58% (1,778/2,519) |
| libero_goal | 77.11% (1,998/2,591) | 77.77% (2,015/2,591) |
| libero_object | 80.42% (2,025/2,518) | 82.45% (2,076/2,518) |
| libero_spatial | 86.30% (2,073/2,402) | 85.80% (2,061/2,402) |

## 标准 LIBERO 各任务集（10k）

| 任务集 | C10k | E10k |
|---|---:|---:|
| libero_10 | 92.40% (462/500) | 90.60% (453/500) |
| libero_goal | 97.20% (486/500) | 97.20% (486/500) |
| libero_object | 98.00% (490/500) | 97.60% (488/500) |
| libero_spatial | 98.40% (492/500) | 97.20% (486/500) |

## 配对对比（百分点，95% bootstrap CI）

非七类口径按实例单位重采样；七类等权按实例重采样后逐类算成功率再七类平均；每口径固定种子 42、20,000 次。

| 口径 | E−C（95% CI） |
|---|---:|
| LIBERO-Plus 按实例 | +0.23 [-0.75, +1.22] |
| LIBERO-Plus 七类等权 | +0.14 [-0.86, +1.14] |
| Plus · Background Textures | -0.65 [-3.50, +2.21] |
| Plus · Camera Viewpoints | +0.75 [-2.17, +3.65] |
| Plus · Language Instructions | +0.46 [-2.13, +3.09] |
| Plus · Light Conditions | -0.88 [-4.14, +2.27] |
| Plus · Objects Layout | -1.90 [-3.44, -0.33] |
| Plus · Robot Initial States | +1.81 [-0.77, +4.42] |
| Plus · Sensor Noise | +1.37 [-1.06, +3.82] |
| Plus suite · libero_10 | -1.31 [-3.81, +1.23] |
| Plus suite · libero_goal | +0.66 [-1.01, +2.34] |
| Plus suite · libero_object | +2.03 [+0.24, +3.82] |
| Plus suite · libero_spatial | -0.50 [-2.28, +1.25] |
| LIBERO 按实例 | -0.85 [-1.90, +0.15] |
| LIBERO suite · libero_10 | -1.80 [-4.60, +1.00] |
| LIBERO suite · libero_goal | +0.00 [-1.80, +1.80] |
| LIBERO suite · libero_object | -0.40 [-2.00, +1.20] |
| LIBERO suite · libero_spatial | -1.20 [-2.80, +0.20] |

## 计数口径

- [units.csv](units.csv) 逐实例记录 `benchmark/suite/start/category/total` 与各已完成组成功数，列为 C10k、E10k。
- 评测命令：`scripts/cluster_eval.sh <ckpt>/final_ema runs/<eval_out> --gpus 8 --shards 10 --bench both --envs-per-shard 4 --unit 10`；协议与 Phase 1 相同。
- 每个 eval 作业完成后由 `sh/watcher_phase2a_eval.py` 调用 `sh/publish_phase2a_results.py` 重新生成本文件、units.csv 并 commit/push。
