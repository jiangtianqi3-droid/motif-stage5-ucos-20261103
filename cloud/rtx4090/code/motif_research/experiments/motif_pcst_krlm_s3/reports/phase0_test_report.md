# Phase 0 测试报告

最终运行 `phase0_tests_20261125_02`，真实导出 `phase0_real_20261125_05`。CPU Mock + 缓存契约检查共 45 项，45 通过，失败0，跳过0；pytest耗时见日志（外部进程总时长 6.81s）。
Mock 使用随机初始化的小型 attention，不能作为真实 KRLM 效果。真实数值仅来自冻结 MOTIF、既有 PCST 证据和只读离线统计。

|测试文件|子项|失败/跳过|
|---|---:|---|
|test_cache_contract.py|17|0/0|
|test_candidate_slots.py|9|0/0|
|test_data_leakage.py|8|0/0|
|test_memory_gradients.py|2|0/0|
|test_path_encoder.py|5|0/0|
|test_step0_equivalence.py|2|0/0|
|test_zero_evidence_mask.py|2|0/0|

Step-0：FP32、固定种子、确定性CPU与相同attention数值路径，torch.equal 逐位相等，最大绝对误差 **0.0**；未静默放宽容差。
Step-0 梯度：alpha/KRL适配层非零，编码器/Wp/bp严格零；一次 optimizer.step 后 Step-1 所有这些可训练模块非零且有限；K1+ 全局m=0时插件梯度严格零且适配层仍更新。冻结实体/关系输入 grad=None。
随机非零 alpha 与非零投影偏置，以及一次训练更新后，m=0 槽位仍严格 torch.equal。无后置LayerNorm。
1/2/3跳、空路径、padding不串、证据敏感性、两层树GNN、Mode A五种比例与右侧padding mask、Hook实际关键字及拒绝官方不支持的padding均通过。
真实16条缓存逐条验证事实属于 G_obs、无假设闭合边、正逆规范事实映射正确、CSR包含中间节点与正逆路径关系；还以历史raw logits独立重算候选序列。
缓存篡改、SHA/图谱/方法版本/embedding_source不匹配、方向错位、重复导出一致性及文件损坏均有负例并被拒绝。
初始 Mock 有5项失败（池化把特征轴误作序列轴）；已修复轴映射，保留 mock_initial_20261125.log/xml，随后全部通过。未修改零初始化或放宽精确断言。
真实导出前3次失败现场保留：01 WSL Git路径；02 上游规范事实ID为排序集合而非逐跳排列；03 官方词典部分名称实际是Q编号。已分别显式传提交、按真实edge索引构造逐跳映射、过滤假名称。04成功后补充排名注释和资源限额，以05重新冻结最终导出代码。

## 覆盖诊断：历史 Pilot 每图50条，只读统计

|图|MemRecall@50|Top16有证据|Top50有证据|无证据回退|17–50有证据|
|---|---:|---:|---:|---:|---:|
|WN18RRInductive_v1|90.00%|25.12%|8.04%|91.96%|0.0000%|
|FBIngram_25|68.00%|42.62%|13.68%|86.32%|0.0588%|
|FB15k237Inductive_v1|78.00%|47.12%|15.08%|84.92%|0.0000%|
|NELLInductive_v1|98.00%|63.12%|20.20%|79.80%|0.0000%|

该200条统计复用旧全实体分数/证据，没有新跑模型评测；16条真正导出样本另见 real_cache_diagnostics.json。Mode B 不改变候选列表，因而没有额外候选槽位召回损失；不能由此推断训练后的排序或MRR必定保持。

## 泄漏结论边界

新增数据流的零泄漏检查全部通过；但源域预训练事实含目标测试答案，见 dataset_exposure_audit.md。这种历史评测污染不可能被局部缓存单测消除，不能笼统声称整个研究无泄漏。
