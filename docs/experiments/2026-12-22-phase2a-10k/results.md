# RIDE-VLA Phase 2A 四轴双侧 FM 10k 评测结果

2026-12-22，北京时间 · [实验方案](../2026-12-22-phase2a-10k.md) · [逐单元计数](units.csv)

本文件在每组 arm 的全量评测完成后增量更新并 push；数据清单仍为 `pairs_camera_v3_min10`（manifest SHA `fe5f6b6b...`）。三组均从 π0.5 Base 出发、固定 seed 42、10k 步，评测使用各组 10k `final_ema`，LIBERO-Plus 10,030 实例与标准 LIBERO 2,000 实例。

当前已完成并推送：**C**；E、D 仍在训练/评测队列中，完成后每次自动追加列并 push。

> 注意：Phase 2A 改了数据混合、扰动和优化目标，只能在同一批 C/D/E 内比较；Phase 1 的 30k 全套设置和其中途 10k checkpoint 不替代本轮基线。

## 实验组

| 组别 | 方法 | 训练任务 | 评测任务 | 输出目录 | 状态 |
|---|---|---:|---:|---|---|
| C | `paired_fm_v3` | 106653532 | 106658762 | `runs/eval_paired_fm_v3_phase2a_10k_s42` | 已评测（2026-12-22T20:57:39） |
| E | `paired_msd_v3` | 106658498 | — | `runs/eval_paired_msd_v3_phase2a_10k_s42` | 训练中/待评测 |
| D | `paired_mse_v3` | — | — | `runs/eval_paired_mse_v3_phase2a_10k_s42` | 未提交 |

## 总体成功率

| 口径 | C10k |
|---|---:|
| LIBERO-Plus 七类等权 | 79.46% |
| LIBERO-Plus 按实例 | 78.83% (7,907/10,030) |
| Plus · Camera Viewpoints | 78.74% (1,259/1,599) |
| Plus · Sensor Noise | 63.84% (1,022/1,601) |
| LIBERO 按实例 | 96.50% (1,930/2,000) |

## LIBERO-Plus 各类扰动（10k）

| 分项 | C10k |
|---|---:|
| Background Textures | 87.17% (938/1,076) |
| Camera Viewpoints | 78.74% (1,259/1,599) |
| Language Instructions | 83.99% (1,291/1,537) |
| Light Conditions | 83.63% (955/1,142) |
| Objects Layout | 82.95% (1,265/1,525) |
| Robot Initial States | 75.94% (1,177/1,550) |
| Sensor Noise | 63.84% (1,022/1,601) |

## LIBERO-Plus 各任务集（10k）

| 任务集 | C10k |
|---|---:|
| libero_10 | 71.89% (1,811/2,519) |
| libero_goal | 77.11% (1,998/2,591) |
| libero_object | 80.42% (2,025/2,518) |
| libero_spatial | 86.30% (2,073/2,402) |

## 标准 LIBERO 各任务集（10k）

| 任务集 | C10k |
|---|---:|
| libero_10 | 92.40% (462/500) |
| libero_goal | 97.20% (486/500) |
| libero_object | 98.00% (490/500) |
| libero_spatial | 98.40% (492/500) |

## 配对对比

E、D 尚在训练/评测队列中；每个 arm 完成后自动追加对比与配对 bootstrap CI。

## 计数口径

- [units.csv](units.csv) 逐实例记录 `benchmark/suite/start/category/total` 与各已完成组成功数，列为 C10k。
- 评测命令：`scripts/cluster_eval.sh <ckpt>/final_ema runs/<eval_out> --gpus 8 --shards 10 --bench both --envs-per-shard 4 --unit 10`；协议与 Phase 1 相同。
- 每个 eval 作业完成后由 `sh/watcher_phase2a_eval.py` 调用 `sh/publish_phase2a_results.py` 重新生成本文件、units.csv 并 commit/push。
