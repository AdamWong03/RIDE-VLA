# 两篇参考论文在训练时具体做了什么

[回到本轮诊断](../2026-12-17-nosd-camera-teacher-gradients.md)

## Cross-View 的 EMA 用在保存权重，训练的一致性来自当步模型

核对 Huang 等的 [arXiv v2 正文和附录](https://arxiv.org/html/2608.06965v2)，以及对应的匿名公开实现 [Action-Flow Consistency Across Views，7f14186](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/README.md)。仓库自述为匿名投稿代码。[验证记录](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/docs/validation.md)只说明做过执行检查，没有提供复现论文成功率的完整训练结果或权重。下文分别引用论文实验和此版本的实现。

| 比较项 | 公开实现 | 本轮 AugFM / NOSD |
|---|---|---|
| 输入 | [默认只保留外部相机](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/src/openpi/policies/libero_policy.py#L139-L166)，训练和评测一致 | 两路都有效。只在诊断中屏蔽单路 |
| 配对 | [每条示范固定一个外部视角，按仿真状态渲染](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/scripts/data/render_libero_multiview_states.py#L314-L340)，[动作从同一索引起取 10 步](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/scripts/data/export_to_lerobot.py#L79-L96) | 每条示范 4 个离线方案，每次访问抽 1 个，另有在线增强 |
| 任务监督 | [标准和变化视角共同拟合同一个目标，取两路均值](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/src/openpi/models/cross_view.py#L115-L129) | 只有扰动路接受示范 FM |
| 一致性 | [当步模型共享权重，两侧反传，配对内共享流时间和噪声](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/src/openpi/models/cross_view.py#L185-L220) | NOSD 对齐全模型 EMA 的标准图预测，教师停止梯度。AugFM 没有这一项 |
| 采样和爬坡 | [每对取 2 组，Beta(2,3)，500 步到 0.10](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/src/openpi/models/cross_view_config.py#L12-L26) | 每行 1 组，Beta(1.5,1)，2k 后用 2k 步到 0.07。两边时间均映射到 [0.001,1] |
| 增强 | [两路独立颜色扰动，不做空间增强](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/src/openpi/models/cross_view.py#L91-L112) | 学生选取离线版本，有 60% 概率加在线光度或噪声。标准图教师不做在线增强 |
| 训练预算 | [10k 步，每步 192 对，调度跨度 30k](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/src/openpi/training/config.py#L436-L473) | 30k 步，每步 256 行。两者更新次数、图像和流样本数均不同 |

**核对 EMA 时需要看调用点。** 匿名实现[更新 0.999 EMA](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/scripts/train.py#L242-L254)并[优先导出它](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/src/openpi/training/checkpoints.py#L143-L163)。训练目标中的两路由同一次在线前向产生。我们的[本轮训练代码](https://github.com/AdamWong03/RIDE-VLA/blob/7de3829/ecsd/train.py#L441-L479)则在激活 SD 前同步 EMA，每次更新后继续同步，下次用来预测标准视角目标。去掉训练教师仍可以保留部署 EMA。

**状态输入需要单独核对。** 论文把本体状态列入输入。公开代码确实装载了该字段，但默认 [π0.5 配置](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/src/openpi/models/cross_view_config.py#L12-L16)关闭离散状态，[分词转换](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/src/openpi/transforms.py#L251-L268)因此给分词器传空状态，[连续状态投影](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/src/openpi/models/pi0.py#L125-L135)也仅在非 π0.5 分支发生。我没有在这个默认前向中找到数值状态路径，无法据此断定产生论文表格的那次运行有哪些额外设置。

### 参考论文中普通 LIBERO 的分数怎样变化

[第 4.1 至 4.4 节](https://arxiv.org/html/2608.06965v2)明确说明，屏蔽腕相机是为了隔离外部相机扰动的作用。表 1 中，朴素混合相机训练在普通 LIBERO 为 78.7%，配对双路 FM 为 93.6%，加一致性后为 94.2%。朴素训练和配对 FM 的数据来源及监督方式不同，比较这两者无法识别标准图占比的独立作用。真正同数据的对照在标准集只差 0.6 个百分点，在相机扰动上相差 7.4 个百分点。限制训练视角覆盖后，作者在部分外推轴上观察到更大收益，但在未见的仰角和标准相机上也观察到了代价。本轮随机外参探针属于训练范围内的新姿态，不能用来否定超出该范围时的可能收益。

### 它怎样验证收益确实来自配对

[正文第 3 节和表 2](https://arxiv.org/html/2608.06965v2)有一项能直接指导这里的数据设计。作者保留每一路原有的专家动作标签，仅在一致性项里将两个不同状态的输出错误配对。结果标准任务成功率为 50.8%，Camera 为 25.8%。[公开实现](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/src/openpi/models/cross_view.py#L115-L129)中用于挑选一致性伙伴的索引不改变 FM 标签。

这项实验与同数据的 FM-only 对照分工不同。FM-only 估计加入一致性后有多少增量，打乱配对则检验一致性是否依赖动作等价。前者是本项目需要的算法对照。后者提醒我们保留同状态渲染的同时，还要确认[固定设施位置与原示范相符](fixture_audit.md)。不应只靠近似时刻、同一语言标签或不同物体初态凑配对。在输入管线测试中打乱一个元素并检查对齐断言即可发现很多工程错误，不需要为此先做一次完整的错配训练。

### 为什么 0.10 不能直接换算成我们的系数

设两路预测是 `m + d` 和 `m − d`，同一条动作的 FM 目标是 `u`。在真实动作维上，将共同的 32 维平均系数提出，双路均值 FM 加一致性项得到

```text
(m − u)² + [1 + 4 × (32 / 7) × λ] d²
```

两路均值仍由任务监督决定，λ 为 0.10 时分歧项权重约 2.83。当前实现只有一边直接拟合示范，教师固定，λ 为 0.07 时实际维目标里教师占 24.24%，该维二次项整体权重也乘 1.32。两种系数控制的量不同。

- [v2 表 1、表 4](https://arxiv.org/html/2608.06965v2)里，Camera 由配对 FM 的 79.8% 提高到 87.2%。另一个单流样本、有独立空间增强的探索实验里，从 0.05、0.10 到 0.20 依次为 81.1%、80.9%、73.6%。不能把两套实验拼成同一条调参曲线。
- [v1 表 2](https://arxiv.org/html/2608.06965v1)的单向停止梯度组在标准集为 96.7%，Camera 为 84.3%。相对主方法还改了流时间分布，无法单独识别停止梯度的作用。该数值不对应本项目仅给扰动路 FM 的 Online-SG。
- [匿名仓库的评测方案](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/README.md)每个相机任务取 3 个初态，本轮完整 Plus 每实例取 1 个。加上腕部策略和训练数据差异，不能用两边的绝对成功率估算换方法后会增长多少。

## PICA-WAM 的蒸馏目标是动作特征

Zou 等的 [PICA-WAM 正文与附录 A](https://arxiv.org/html/2610.26813v1)说明了输入外观、视频噪声和网络深度三种差异。这里逐项对照[官方发布的 InternW0-Δ / RoboTwin 实现，0c5d328](https://github.com/YudeZou/PICA-WAM-release/blob/0c5d3287758c216b7c4f47b6d01ccea3146428ee/InternW0-Delta-RoboTwin/README.md)。这份代码可以确认具体做法，不能替代未核验的 LIBERO 训练脚本。

1. [数据配置](https://github.com/YudeZou/PICA-WAM-release/blob/0c5d3287758c216b7c4f47b6d01ccea3146428ee/InternW0-Delta-RoboTwin/configs/data/robotwin_pica.yaml#L6-L40)保留原始视频，在线做外观增强，整体概率 1.0，几何增强概率 0.25。论文附录说明按相机独立抽取参数，同一相机跨时间共享。这里的裁剪和旋转与实际改变外相机外参不同。
2. [EMA 实现](https://github.com/YudeZou/PICA-WAM-release/blob/0c5d3287758c216b7c4f47b6d01ccea3146428ee/InternW0-Delta-RoboTwin/src/wam/model/modules/pica_alignment.py#L35-L76)为动作专家维护 FP32 影子权重，视频分支复用在线模块。[任务配置](https://github.com/YudeZou/PICA-WAM-release/blob/0c5d3287758c216b7c4f47b6d01ccea3146428ee/InternW0-Delta-RoboTwin/configs/task/robotwin_pica.yaml#L20-L28)设衰减 0.9999、学生层索引 8、教师层索引 20、投影隐层宽度 512 和系数 0.05。
3. [损失函数](https://github.com/YudeZou/PICA-WAM-release/blob/0c5d3287758c216b7c4f47b6d01ccea3146428ee/InternW0-Delta-RoboTwin/src/wam/training/losses.py#L506-L568)重建标准视频和历史帧，复用视频噪声，降低教师的视频噪声时间并截断到非负值。动作输入和动作噪声时间共享。无梯度教师提供深层动作特征，学生经投影后对有效动作 token 求负余弦均值。将它与[生成目标相加](https://github.com/YudeZou/PICA-WAM-release/blob/0c5d3287758c216b7c4f47b6d01ccea3146428ee/InternW0-Delta-RoboTwin/src/wam/training/losses.py#L1062-L1083)。对齐层、噪声安排和数值尺度都不同于 7 维速度 MSE。
4. [论文表 5](https://arxiv.org/html/2610.26813v1)中，Fast-WAM 的 +Aug 到对齐动作特征，五项等权均值由 79.0% 到 83.1%，Camera 由 62.1% 到 64.7%。只做层和噪声差异的 +Aug + SRA 已到 81.3%。[表 3 对应的公开结果](https://github.com/YudeZou/PICA-WAM-release/blob/0c5d3287758c216b7c4f47b6d01ccea3146428ee/README.md#L36-L43)中，InternW0-Δ 的 Plus 均值从 92.8% 到 93.3%，Camera 从 90.6% 到 86.7%。两张表的模型、对照和平均方式都不同。

### 将本轮结果按表 5 重算

[论文表 5](https://arxiv.org/html/2610.26813v1)的五项不包括语言和机器人初态，且包含可能改变所需动作的物体布局。按相同分类和均值定义，用[本轮 1,005 个 Plus 单元](plus_units.csv)计算。我们的不同协议和模型仍限制跨论文的绝对值比较。下表每列只在本轮内比较。

| 本轮 | 光照 | 背景 | 噪声 | 布局 | 相机 | 五项等权 |
|---|---:|---:|---:|---:|---:|---:|
| AugFM | 96.58 | 92.66 | 93.19 | 86.10 | 94.62 | 92.63 |
| NOSD | 95.10 | 92.10 | 92.38 | 86.62 | 94.06 | 92.05 |
| 差值，百分点 | −1.49 | −0.56 | −0.81 | +0.52 | −0.56 | −0.58 |

先按每项的成功数除以该项试验数，再取五项平均。差值用未舍入分数计算。5,000 次按套件及起始编号共同识别的评测单元重采样，同单元内可能有多个类别，两组和各类别同步抽取。五项均值差区间 [−1.31, +0.15] 个百分点。完整 Plus 对所有 10,030 次试验取成功比例时权重也不同。论文的 +Aug 基线相机分数只有 62.1%，而我们在双路输入下已经达到 94.62%，不能假定有相同的改进空间。

### 对本轮决策的含义

- 若要检验当前方法的**干净图增量**，固定学生输入、全模型 EMA、系数和调度，只把教师改为看与学生相同的最终扰动图。要单独记录真正的标准图预测，避免 Same-view 默认诊断把两路教师变量设成同一值。
- 若要检验 **Cross-View 的方法**，需将双路 FM 对双路 FM 加双向一致性作为一对对照，输入协议、增强、采样和预算保持相同。临时屏蔽腕部的结果不能代替训练时就屏蔽的对照。只有光照、背景等也不变的相机子集适合回答纯视角问题。
- 若要检验 **PICA-WAM 的动机**，先看同状态下哪些动作层仍随视角明显变化、这些变化是否与命令错误相关。当前动作专家只有 18 层，不能照抄教师层索引 20。标准图本身也未必比扰动图更容易。直接增大全模型 EMA 衰减或给最终速度加权，无法复现它的层间投影和视频噪声差异。


### 只换流时间分布，结论会改变吗

在 30k 已经保存的速度预测上，做一次不更新模型的重加权。当前实现从 Beta(1.5, 1) 采样原始时间 q，再映射为 t = 0.001 + 0.999 q。按 Cross-View 的 [Beta(2, 3) 配置](https://github.com/anonymous0311/action-flow-consistency-anonymous/blob/7f141867f3fa7c83e168f9e7b17ad428efee443d/src/openpi/models/cross_view_config.py#L12-L26)，密度比为 `8 √q (1 − q)²`。用同一权重分别汇总 T(n) 和 T(p) 的平方误差。正数表示标准图误差更高。

| 30k 的固定预测 | 原分布下标准图的增量 | 按 Cross-View 时间密度重加权 | 重加权前后平均 t |
|---|---:|---:|---:|
| 训练缓存 3,072 行 | +3.59% [+1.81%, +5.69%] | +3.01% [+1.26%, +4.93%] | 0.603 → 0.403 |
| 开发集 480 行 | +0.44% [−0.96%, +1.85%] | +0.42% [−1.29%, +2.26%] | 0.604 → 0.405 |

[分组求和表](time_weights.csv)里 n 为观测数，w 和 sqw 为重要性权重和、平方和。t、sp、tp、tn 和 change 是流时间与相应误差的总和，加前缀 w 后为加权和。两组按行计算的有效样本量约为 1,872 和 294。区间分别重采样整条训练示范和整个开发任务。结果说明只改变这些固定预测中不同时段的统计权重，没有让标准图显示出稳定优势。真正按新分布训练会改变参数及其梯度，双路监督、采样次数、是否停梯度也都可能改变结论。
