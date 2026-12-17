# 直接 Base 对照：AEFD vs AugFM 的 30k EMA 闭环结果

2026-12-17。两份训练均从 `pi05_base_jax2pt` 直接开始，完整 30k updates，使用相同的
`pairs_v2` 扰动流、超参数和 EMA 部署权重协议，并在同一套 fast 评测协议上评测
`final_ema`。这是单 seed 结果，不构成统计显著的最终方法结论。

## 1. 训练配置

除 `arm` 和 `sd_lambda` 外，两份 `args.json` 的所有字段一致：

- `init=pi05_base_jax2pt`，`norm_stats` 为同一份 LIBERO quantile 文件
- `steps=30000`，`batch=64`，`accum=4`，8 卡每卡 microbatch 8，有效 batch 256
- `lr=5e-5 → min_lr=3e-5`，`warmup=1000`，`clip=1.0`
- `online_aug_prob=0.6`，`paraphrase_prob=0.5`，`train_max_token_len=48`
- `action_horizon=10`，`discrete_state=False`，`seed=42`
- `grad_checkpoint=false`，`compile=true`
- 全模型 FP32 EMA，decay `0.999`，每 optimizer update 更新一次

| Arm | Job | `arm` / `sd_lambda` | 训练耗时 | 稳态中位 `step_s` | 峰值显存 | 最终 `fm_demo` | 最终 `sd` |
|---|---:|---|---:|---:|---:|---:|---:|
| AEFD（决策文档中的 ECSD 主方法） | `106282676` | `ecsd` / `0.07` | ~22h46m | 2.712 s（FM-only 2.087） | 58.94 GiB | 0.003183 | 0.005312 |
| AugFM（matched FM-only 对照） | `106346134` | `augfm` / `0.0` | ~16h38m | 1.962 s | 50.42 GiB | 0.003238 | 0 |

主方法在 2001 update 前为纯 FM，2001–4000 线性引入 SD，之后保持 `sd_lambda=0.07`；AugFM 全程
没有教师前向和 SD loss，但保留同样的 full-model FP32 部署 EMA。主方法输出目录沿用旧的
`runs/direct_base_ecsd_s42/` 命名，代码中默认 arm 已更名为 `aefd`。

实现版本说明：AEFD 主方法训练使用 commit `7de3829`，AugFM 使用后续性能优化版本
`79c3b8d`（含 `bd913f3` 的 JPEG loader、pin memory、EMA/权重复制优化）。配方层面两者只差
是否开启蒸馏；优化版等价性见
[2026-12-16 性能复核](2026-12-16-aefd-performance.md)。严格排除代码版本差异需要主方法也在
当前实现上重跑。

## 2. 评测协议

两份结果都来自 `final_ema`，评测作业均在当前优化版评测代码上运行：

| Arm | Eval Job | 输入 checkpoint | 输出目录 |
|---|---:|---|---|
| AEFD | `106338638` | `runs/direct_base_ecsd_s42/final_ema` | `runs/eval_aefd_s42_fast` |
| AugFM | `106391540` | `runs/direct_base_augfm_s42/final_ema` | `runs/eval_augfm_s42_fast` |

评测参数一致：`--gpus 8 --shards 10 --bench both --envs-per-shard 4 --unit 10`，
`flow_steps=10`、`replan_steps=5`、`seed=7`、10 个 settle steps，每实例 1 trial，
`graph_batches=[1..16]`，`fast_sim=true`。两份 `protocol.json` 的
`norm_stats_sha256` 相同，checkpoint 权重大小相同（`8286945048` bytes），
`discrete_state=false`、`action_horizon=10`、`max_token_len=200`。

## 3. 总体结果

| Benchmark | AEFD | AugFM | Δ（AEFD − AugFM） | 95% CI |
|---|---:|---:|---:|---:|
| LIBERO-Plus | 8950 / 10030 = **89.23%** | 9051 / 10030 = **90.24%** | **−1.01 pp** | [−1.71, −0.30] |
| LIBERO | 1937 / 2000 = **96.85%** | 1927 / 2000 = **96.35%** | **+0.50 pp** | [−0.50, +1.60] |

区间为对同单元结果做 20,000 次 unit-paired bootstrap 得到的 95% 区间（LIBERO-Plus 1005
个 unit，LIBERO 200 个 unit）。它只反映本次评测实例抽样，不包含训练 seed 方差。

## 4. 分项结果

### LIBERO-Plus tracks

| Track | AEFD | AugFM | Δ（pp） |
|---|---:|---:|---:|
| Background Textures | 991/1076 = 92.10% | 997/1076 = 92.66% | −0.56 |
| Camera Viewpoints | 1504/1599 = 94.06% | 1513/1599 = 94.62% | −0.56 |
| Language Instructions | 1341/1537 = 87.25% | 1378/1537 = 89.66% | −2.41 |
| Light Conditions | 1086/1142 = 95.10% | 1103/1142 = 96.58% | −1.49 |
| Objects Layout | 1321/1525 = 86.62% | 1313/1525 = 86.10% | +0.52 |
| Robot Initial States | 1228/1550 = 79.23% | 1255/1550 = 80.97% | −1.74 |
| Sensor Noise | 1479/1601 = 92.38% | 1492/1601 = 93.19% | −0.81 |

### LIBERO suites

| Suite | AEFD | AugFM | Δ（pp） |
|---|---:|---:|---:|
| `libero_10` | 464/500 = 92.80% | 454/500 = 90.80% | +2.00 |
| `libero_goal` | 488/500 = 97.60% | 493/500 = 98.60% | −1.00 |
| `libero_object` | 488/500 = 97.60% | 483/500 = 96.60% | +1.00 |
| `libero_spatial` | 497/500 = 99.40% | 497/500 = 99.40% | 0.00 |

## 5. 结论与边界

在本次单 seed、同评测量化设置下，AEFD 在 LIBERO-Plus 上低于 AugFM 1.01 个百分点，
unit-paired 区间不包含零；在普通 LIBERO 上高 0.50 个百分点，区间包含零。分项上 AEFD 的
主要下降出现在 Language Instructions、Robot Initial States 和 Light Conditions，而 plain
LIBERO 的提升主要来自 `libero_10`。

因此当前结果**不支持**声称该直接 Base 蒸馏配方优于 matched AugFM 对照；也不能排除性能优化
后的代码版本差异或训练 seed 的影响。正式方法结论需要：在当前实现上重跑主方法以对齐代码版本，
并至少在独立训练 seed 上复现后再做配对解释。完整逐单元结果与 `protocol.json` 保存在上述两个
评测目录中。

## 6. 文件位置

- AEFD 训练：`runs/direct_base_ecsd_s42/{args.json,metrics.jsonl,final_ema/}`
- AugFM 训练：`runs/direct_base_augfm_s42/{args.json,metrics.jsonl,final_ema/}`
- AEFD 评测：`runs/eval_aefd_s42_fast/{libero_plus,libero}/{protocol.json,results/}`
- AugFM 评测：`runs/eval_augfm_s42_fast/{libero_plus,libero}/{protocol.json,results/}`
- 实验决策：[2026-12-15 direct-from-Base 三组对照决策](2026-12-15-base-perturbed-only-training-decision.md)
