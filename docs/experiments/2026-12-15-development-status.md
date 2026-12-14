# 当前研究主线与本轮研发状态

更新：2026-12-15。来源为 `aefd` 的 `951f1a2`；本页区分历史测量、本轮实现和待执行工作。

## 当前决策

保留从 π0.5 Base 出发、全参数训练的 continuous EMA 自蒸馏作为研究主线，保留增强 FM + 评测 EMA 为强对照。
较早的冻结 Expert 配方只用于历史复现，不据此描述当前方法。月底完成论文的目标仍在；本轮没有改变研究对象，也没有把项目自动改为负结果论文。

最新有效历史计数见[诊断报告](2026-12-15-distillation-diagnosis.md)：Plus 的增强 FM EMA 为 9077/10030，SD EMA 为 9073/10030；普通 LIBERO 分别为 1946/2000 和 1939/2000。
单训练种子、训练与评测随机流未完全配对，仍是这些历史结果的边界。不得把修复后的代码描述为这些历史运行使用过的版本。

## 已有工作与本轮交付

| 工作 | 状态 | 能说明什么 |
|---|---|---|
| 30k FM/SD 与开环诊断 | 已有测量，见原报告和 CSV | 当前配方尚未证明额外闭环收益；不同层级误差不能混为因果结论 |
| E1/E2 240 个主要实例及备用清单 | 上游已固定协议并实现采集 | 是实验设计与工具；截至本次读取，GitHub 没有本轮闭环结果表 |
| E2 汇总入口 | 本轮实现并做 CPU 回归 | 原入口仅支持 E1；现可校验分支清单、回放对照和结果完整性，分别汇总失败与成功队列 |
| 参考模型初始化 RNG 隔离 | 本轮实现并做 CPU 回归 | 消除额外初始化推进随机流的具体来源；没有证明完整分布式预热已逐位相同 |
| 可选 `--sd-stop-step` | 本轮实现并做 CPU 回归，尚未训练 | 给有限时段研发提供可执行配置；不代表已经有效或足以作为论文贡献 |

E2 汇总以分支状态为计数单位，同时报告轨迹数、不同实例数和任务数。按任务聚类重采样，将同一任务的多个分支和重复评测保留在一起。
原失败样本与匹配成功样本分开报告；不按总体权重外推到完整 LIBERO-Plus，也不将重复评测种子称为独立训练重复。

## 一个有限研发候选

保持原始教师、数据、权重校准、2k 拉升、FM 和优化器，只增加可选的 SD 停止步数。
默认 `--sd-stop-step 0` 完全保留原有持续蒸馏配置。`20000` 表示第 20000 次更新仍可包含 SD，第 20001 次起权重为零且不再做参考模型前向，FM 与 EMA 更新继续。
EMA 的参数维护和参考副本拷贝仍会发生，因此不宣称后段成本与纯 FM 完全相同。

依据是共用训练缓存上 clean-view 的额外误差优势随训练减少，而当前损失持续到 30k。20k 是已有快照的边界，不是最优停止点。
这是一项配置层面的研发候选；不能从开环优势衰减推断其闭环收益，更不能凭这个选项宣称方法创新。

```bash
# 机器路径按 README 配置；使用新的输出 tag。以下为待执行命令。
SD_STOP_STEP=20000 bash scripts/train.sh continuous_ema --sd-target-share=0.2 --seed=42 --tag=_sd_stop20_new
```

先读取现有 20k SD/FM 的配对闭环表现和最终 FM 的 clean 干预结果，同时保留候选代码。
若早期已有优势但最终消失，时段候选更值得投入；若早期也无优势，它仍可能节约开销，但不足以支持鲁棒性增益叙事。
是否投入新训练还要结合可用算力和其他研发机会。没有开展权重扫描、数据重建或新训练。
当前分布式精确恢复仍禁用，不能只载入 20k 权重后重置优化器，再声称严格地从同一状态分支。

## 已有配对工具的执行顺序

使用[固定协议](2026-12-15-privileged/protocol.md)的 manifest 和权重身份。`ROOT` 是这次研究独立的输出目录，`DOCS` 是本协议目录，`PLUS` 是 LIBERO-Plus checkout。
`VLA_RUNS` 和 `VLA_RELEASED` 分别定位现有运行目录与发布模型。下面列出已有入口，不是已运行记录。

```bash
export PYTHONHASHSEED=0
export DOCS=docs/experiments/2026-12-15-privileged
mkdir -p "$ROOT"
python -m ecsd.eval.privileged.setup registry --manifest "$DOCS/manifest.csv" --root "$ROOT" --plus "$PLUS"
python -m ecsd.eval.privileged.setup camera --manifest "$DOCS/manifest.csv" --root "$ROOT" --plus "$PLUS"
python -m ecsd.eval.privileged.check --manifest "$DOCS/manifest.csv" --root "$ROOT" --plus "$PLUS"

# 先做协议规定的 pilot_a/pilot_b 并核对轨迹，再运行 E1。
python -m ecsd.eval.privileged.run --root "$ROOT" --docs "$DOCS" --plus "$PLUS" --model fm30 --views p c --phase e1 --gpu 0
```

主要 E1 矩阵是六个 FM/SD 10k、20k、30k 的扰动视图，加 FM20/30 的 clean 视图，共 240 × 8 = 1920 次 rollout；pilot 和条件性后续工作另计。
在没有实测吞吐前不承诺完成时长。可以优先完成 FM30 clean/perturbed 与 FM20/SD20；完成完整比较块后再输出汇总，不把部分成功任务当作整块结果。

采集好的 E2 结果按原有 collector 导出，新增统计入口如下：

```bash
python -m ecsd.eval.privileged.stats --docs "$DOCS" --phase e2 --branches "$ROOT/branches.csv" --label e2_primary "$ROOT/e2_outcomes.csv"
```

`branches.csv` 必须是事先固定的选择清单，结果必须包含 `fm30_p` 原轨迹回放对照；缺分支、重复分支、元数据不匹配或对照不再重现原结果都会报错。
新汇总只处理经过 collector 检查的成功计数，不能替代物理状态、控制器和 RNG 的回放一致性验证。

## 本地验证与下一项资源事实

本轮使用与上游一致的 OpenPI 提交 `215abfb`，复用已存在环境，隐藏 CUDA，仅做 CPU 单元/入口验证。
定向检查覆盖排程边界、CLI/启动脚本传参、初始化异常恢复、微型模型相同预热轨迹、E2 配对与条件统计。
集群包装器 `scripts/cluster_train.sh` 未包含在 GitHub 中，仅依赖该包装器的测试会明确跳过；仓库自带 `train.sh` 的测试仍执行。
有一项现有连续训练测试硬编码调用 CUDA 模型构造，本轮未将其当作 CPU 验证通过。

本机未挂载历史文档中的研究服务器目录，没有读取到这些最新 checkpoint 和 E1/E2 原始输出。因此本轮没有 GPU 实验或新成功率。
下一项需要补齐的是实际服务器/输出路径、正在运行的任务和可用预算；已有运行优先续接，避免重复启动。

论文可同步整理方法与实验设置、已测结果及限制。研究主张仍需相应证据，不能将增强和评测 EMA 的收益记到自蒸馏名下。
