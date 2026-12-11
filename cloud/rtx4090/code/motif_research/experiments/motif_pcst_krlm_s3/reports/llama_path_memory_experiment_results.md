# LinkSoul Llama 2 7B 与 Grounded-PCST-v2 路径记忆实验结果

实验日期 2026-12-02（北京时间） · 整理日期 2026-12-04

## 摘要

**RTX 3060 Laptop GPU 跑完了 200 条查询的开发对照。** 峰值显存分配为 3.54 GiB，4 图冻结特征导出用时 45.88 秒，模型加载和训练验证用时 152.00 秒。三组模型起始得分一致，冻结底座权重的 SHA-256 前后一致。

**真路径在本轮未显示出稳定的教师对齐收益。** 40 条验证查询上，K1、K5 真路径、K5 打乱路径与结构教师首选一致的次数分别为 32、28、32。真路径组的 4 次首选变化均集中在 NELL 的近并列候选上。以事后设定的 10⁻⁷ 容差视作并列时，三组均为 32/40。真路径与打乱路径的教师 KL 差值为 +3.39 × 10⁻⁵，按原始三元组配对的 95% bootstrap 区间跨零。 [1](../results/llama_development_200_01/summary.json) · [2](../results/llama_development_200_01/validation_per_query.json)

## 三轮实验与划分修正

| 运行 | 查询数 | 训练 / 留出 | 每组更新 | 脚本用时 | 峰值显存分配 | 验证范围 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 首次工程冒烟 | 16 | 12 / 4 | 12 | 62.74 秒 | 3.54 GiB | NF4 前向、反向和冻结权重检查通过 |
| 按原始三元组重跑 | 16 | 8 / 8 | 8 | 40.26 秒 | 3.54 GiB | 原始三元组无交叉，K5 改变 2/8 条完整排序，首选均与 K1 相同 |
| 200 条开发对照 | 200 | 160 / 40 | 160 | 152.00 秒 | 3.54 GiB | 真路径、打乱路径和 K1 在相同候选上配对比较 |

首次划分把 4 条留出查询的反向问法都放在训练侧。这轮留出分数排除在效果比较之外，前向和反向结果保留为工程记录。第二轮按原始三元组划分，将正反查询放在同一侧。8 条留出查询中，两组各有 4 条与结构教师首选一致。K5 路径编码器从第 2 步收到非零梯度。表中的脚本用时包含模型加载，200 条特征导出另计。 [3](../results/llama_local_pilot_01/summary.json) · [4](../results/llama_local_pilot_02_grouped/summary.json)

## 200 条开发对照

### 数据与处理

4 个图各复用 50 条历史开发查询，每图包含 25 个原始三元组的成对正反查询。用种子 `20261202` 从各图未用于小实验的三元组中抽取 5 个作为验证。训练 160 条查询对应 80 个三元组，验证 40 条对应 20 个三元组。两侧三元组无交叉，前两轮用过的 16 条全部进入训练侧。

冻结 MOTIF B2+D* 重放得到的全实体得分与历史缓存逐位一致。每条查询保留 50 个候选，沿用 Grounded-PCST-v2 的观测路径。四图各自首 4 条查询的候选 ID、得分及相关向量均复现了 16 条小实验的缓存。导出前后核对的 237 个源文件 SHA-256 一致。 [5](../results/llama_development_200_01/cache_index.json) · [6](../results/llama_development_200_01/split.json)

### 对照与指标

| 对照 | 输入或评分方式 |
| --- | --- |
| 结构参考 | 冻结 MOTIF 的原始 Top-50 得分，直接给出教师排序 |
| K1 | 50 个候选的冻结结构向量 |
| K5 真路径 | K1 候选向量加上与查询和候选对应的路径残差 |
| K5 打乱路径 | 同样的 K5 模型，路径由本图、同一数据划分、相同跳数的其他三元组提供 |

打乱组保留每条查询的证据槽位、路径数量和跳数。供体排除同一原始三元组和特征相同的路径。训练侧 3,779/3,779 条、验证侧 559/559 条路径均成功替换。三组模型共享底座、候选、初始参数和训练顺序。每组对同一批 160 条查询各更新一次，再评分同一批 40 条验证查询。 [6](../results/llama_development_200_01/split.json) · [7](../results/llama_development_200_01/shuffle.json) · [8](../results/llama_development_200_01/training_history.json)

- **教师 Top-1 一致数**是模型首选等于冻结结构教师首选的查询数。主指标按候选槽位顺序稳定处理分数完全相同的情况。
- **教师首选倒数排名均值**是教师首选在模型排序中名次的倒数，在 40 条验证查询上取平均。
- **教师 KL**是教师 Top-50 概率分布到模型分布的 KL 散度，在 40 条验证查询上取平均，越低表示分布越接近。 [1](../results/llama_development_200_01/summary.json) · [2](../results/llama_development_200_01/validation_per_query.json)

### 验证结果

| 组别 | 教师 Top-1 一致 | 教师首选倒数排名均值 ↑ | 教师 KL ↓ |
| --- | ---: | ---: | ---: |
| 结构参考 | 40/40（100%） | 1.000000 | 1.81 × 10⁻⁸ |
| K1 | 32/40（80%） | 0.893750 | 0.619840 |
| K5 真路径 | 28/40（70%） | 0.818194 | 0.619823 |
| K5 打乱路径 | 32/40（80%） | 0.893750 | 0.619789 |

结构参考与自身比较。它的 Top-1 一致率为 100%，KL 的微小非零值来自浮点计算。 [1](../results/llama_development_200_01/summary.json)

| 验证图 | 验证查询 | K1 一致 | K5 真路径一致 | K5 打乱路径一致 |
| --- | ---: | ---: | ---: | ---: |
| FB15k237Inductive_v1 | 10 | 5 | 5 | 5 |
| FBIngram_25 | 10 | 9 | 9 | 9 |
| NELLInductive_v1 | 10 | 10 | 6 | 10 |
| WN18RRInductive_v1 | 10 | 8 | 8 | 8 |

| 配对差值（真路径减对照） | 教师 KL 差值（95% CI） | 教师首选倒数排名均值差（95% CI） | 教师 Top-1 差值（95% CI） |
| --- | ---: | ---: | ---: |
| K5 真路径 − K1 | −1.66 × 10⁻⁵ [−5.78e−5, +2.61e−5] | −0.07556 [−0.10111, −0.03667] | −10 个百分点 [−12.5, −5.0] |
| K5 真路径 − K5 打乱路径 | +3.39 × 10⁻⁵ [−2.31e−5, +1.02e−4] | −0.07556 [−0.10111, −0.03667] | −10 个百分点 [−12.5, −5.0] |

区间基于 20 个验证三元组。先在三元组内平均正反查询差值，再在各图内以三元组为单位重采样 4,000 次，最后对四图等权汇总。区间反映这一训练种子下的验证样本波动，跨种子稳定性待验证。 [1](../results/llama_development_200_01/summary.json) · [9](../scripts/run_llama_development.py)

### 首选变化的数值敏感性

与 K1 或打乱路径组分别比较，K5 真路径都改变了 19/40 条完整候选排序，以及 4/40 条首选。4 条首选变化均出现在 NELL。逐条检查两个发生交换的候选，K5 真路径对它们的分差均为 5.9605 × 10⁻⁸，K1 的对应分差介于 0 与 5.9605 × 10⁻⁸ 之间。

事后将“教师首选与模型最高分之差不超过 10⁻⁷”计作并列命中，K1、K5 真路径和 K5 打乱路径均为 32/40。这项核对用于解释固定排序指标的敏感性，主表保留原始分数及其排序。 [2](../results/llama_development_200_01/validation_per_query.json)

## 实现与资源

- 底座为 `LinkSoul/Chinese-Llama-2-7b-4bit`，固定 revision `622351fe7d9ffdee329ca892024d2ee1e8edaa26`。从本地浮点分片加载时对 224 个线性层应用 bitsandbytes NF4 双重量化，计算采用 BF16。冻结底座用于三个对照，记忆接入层索引为 30（从 0 开始）。
- 只优化记忆投影、候选打分头及各组启用的路径模块。训练用 AdamW，学习率 `1e-4`，权重衰减为 0。损失为 0.5 倍教师首选伪标签交叉熵加 0.5 倍 KL。小批大小为 1，输入最多 32 tokens。
- 200 条对照中，K1 与两种 K5 的初始化最大得分差均为 0。两种 K5 的路径编码器第 1 步梯度均为 0，第 2 步分别为 `6.66e-6` 和 `6.62e-6`。冻结底座权重 SHA-256 前后一致。
- Windows 运行环境为 RTX 3060 Laptop GPU（6 GiB）、PyTorch `2.8.0+cu128`、Transformers `4.57.6` 和 bitsandbytes `0.48.2`。200 条对照峰值分配为 3.54 GiB，峰值保留为 3.81 GiB。训练对照阶段用时 112.41 秒，包含验证和末尾核对。运行进度最终为 `600/600`，对应 480 次训练更新和 120 次模型验证前向。 [1](../results/llama_development_200_01/summary.json) · [8](../results/llama_development_200_01/training_history.json) · [9](../scripts/run_llama_development.py) · [10](../results/llama_development_200_01/progress.json) · [11](../scripts/run_llama_local_pilot.py) · [12](../src/distillation_loss.py)

## 结果适用范围

本轮监督与验证均使用冻结结构教师。指标刻画的是 200 条历史开发查询范围内的教师一致性，正式知识图谱补全精度尚待真实标签及独立数据评估。既有数据审计确认独立跨源盲测图为 0，数据状态维持 `Data-Blocked`。当前研究结论限于本地工程可行性，以及真路径在该开发设置下未显示出稳定的教师对齐收益。 [13](dataset_exposure_audit.md)

## 产物与入口

| 产物 | 路径 |
| --- | --- |
| 开发对照汇总与分图指标 | [summary.json](../results/llama_development_200_01/summary.json) |
| 40 条逐查询候选得分、排序与证据槽位数 | [validation_per_query.json](../results/llama_development_200_01/validation_per_query.json) |
| 三组训练历史与梯度 | [training_history.json](../results/llama_development_200_01/training_history.json) |
| 查询划分、路径供体与缓存溯源 | [split.json](../results/llama_development_200_01/split.json) · [shuffle.json](../results/llama_development_200_01/shuffle.json) · [cache_index.json](../results/llama_development_200_01/cache_index.json) |
| 运行状态与日志 | [progress.json](../results/llama_development_200_01/progress.json) · [experiment.log](../results/llama_development_200_01/experiment.log) · [export.log](../results/llama_development_200_01/export.log) |
| 缓存导出与模型对照入口 | [run_llama_development_export.sh](../scripts/run_llama_development_export.sh) · [export_llama_development.py](../scripts/export_llama_development.py) · [run_llama_development.py](../scripts/run_llama_development.py) |
