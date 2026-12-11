# 结构证据只读缓存契约 v1

目录：`cache_krlm/<graph>/<fingerprint>/`，只在校验后原子发布，不覆盖相同/历史指纹。Mock fixture 只写 pytest 临时目录，正式真实缓存的 run_kind 必须为 real_frozen_export。

## manifest.json

IDENTITY 字段见 src/cache_validator.py；包括请求中的图谱、数据/观察图/检查点 SHA256、embedding_source（motif_b2_dstar 或 krlm_native）、v1/v2 检索版本及配置哈希、N/R/Q/K/d、3 跳/32 事实预算、文本可用性与创建提交。

补充 source_asset_hashes 绑定真实源查询/分数/冻结证明/检索 JSON、工作区代码与文本来源。当前 Grounded-PCST-v2 尚未提交，因此不能只信任 Git HEAD：实际源码文件 SHA256 也进入指纹。

allowed_observation_sha256 对外部传入的 G_obs 正逆闭包三元组排序去重并以 little-endian int64 求 SHA256；保留上游 observation_graph_sha256（原始边数组顺序哈希），两者含义不同。调用方必须传入可信 expected provenance 和外部 G_obs；只从缓存自身读取期望指纹不能建立可信来源。

全部三个 payload 文件各自 SHA256 写入 manifest。manifest 的 identity 哈希必须等于目录名；不允许 object/pickle NPZ，拒绝损坏、版本/来源/图谱/方向不一致与缺失能力。

## struct_cache.npz

|字段|形状|dtype/含义|
|---|---|---|
|topk_ids|[Q,50]|int64，原始 logits 降序，实体 ID 打破平分，只排除 G_obs 已知答案|
|topk_scores|[Q,50]|float32，真实 B2+D* MLP 原始 logits；不是 RRF/概率|
|topk_embs|[Q,50,d]|float32，冻结实体最后一层状态，已核实 d=64|
|head_embs / rel_embs|[Q,d]|同一冻结 forward 的 head state / 关系输出中 query 关系|
|margin_12|[Q]|Top-50 原始 logits 之差|
|query_ids/head_ids/relation_ids/directions|[Q]|unicode/int64；查询索引和预测方向显式绑定|
|subg_node_ptr / subg_rel_ptr|[Q+1]|int64 CSR，起点0，单调，末端等于总项数|
|subg_node_ids / subg_node_embs|[N_subg] / [N_subg,d]|每查询 S_q 端点唯一集合，含不在 Top-50 的桥接节点|
|subg_rel_ids / subg_rel_embs|[R_subg] / [R_subg,d]|S_q 中全部正逆关系；相同 query relation 条件化输出中取非查询关系表示|

不存全图实体 embedding，不修改冻结主干。FrozenBackbone 的真实原生 MLP pre-hook 读取 `[last_hidden, query]` 的前 d 维（当前总特征128），不改 forward；复用历史关系分组与 entity batch。每个导出查询的全实体 raw logits 必须与历史完整缓存逐位相等。

能力缺失时 manifest capabilities=false，校验器明确报错而非随机补特征；本轮真实样本三项能力均具备。Track-B 可切 embedding_source=krlm_native，但必须有另一套真实源资产哈希，不能只改标签。

## pcst_evidence.jsonl

每条记录包含 query_id、graph_id、head/relation/direction、方法版本、候选对应 evidence_mask[50]、原始事实 triple 和 canonical_fact_id、路径有向事实/方向/逐跳规范 ID、1–3 跳路径长度、intermediate_nodes、B2 接地分、所有路径节点 deg_quantile。

旧 v2 的 path canonical_fact_ids 是排序后的**集合**，不能按位置直接与路径边 zip。本适配层保留 source_canonical_fact_ids_set，并用真实 directed_to_id 重新构造逐跳对齐列表，不修改历史 JSON。旧 v2 的 degree 字段只含中间节点，新缓存补全路径两端分位数，来自真实 observation graph out_degree。

counts 显式记录 canonical_facts、original_directed_facts、message_edges、paths。在无重复事实的本轮样本中前两项相等，消息边为前两项的两倍；含重复边的新图须另外保留多重性并调整契约，不能暗中沿用该假设。

检索事实与路径全部逐条校验 G_obs 成员身份和正逆规范化；对 Top-50 所有假设 `(h,r,c)` 及其逆边均禁止进入 facts/消息闭包。候选函数没有任何测试真值/filtered mask 输入；同查询 Test Siblings 保持可召回。查询标签只供独立离线诊断；还原既有实体/关系词表的代码会读取公开 split 文件，使用目的仅为 ID 对齐并通过观察图逐边重建验证。

原 Grounded-PCST-v2 focus_core=12、focus_max=16。只有真实记录中的已检索路径可使 m=1；17–50 不虚构补路。Mode B 保留50槽及其顺序，零额外候选槽召回损失；不提高 Top-50 以外的召回上限。Mode A 会截短实体槽位，必须单独报告候选召回损失。

## text_vocab.json

按已验证上游词表顺序建立 ID 映射，再以来源标识 join 官方 Freebase 词典；NELL 使用来源 lexical identifier，WN 关系可使用来源关系词。没有名称时不把数字 synset、MID、Q/P 编号当文本。官方 name_entity 中部分 name 仍是 Q 编号，已过滤并反映在覆盖率中。实体/关系名称、描述、别名独立存储；缺描述/别名是 null/[]。anonymous_graph=true 时 has_entity_text=false 且融合 gamma=0。

src/cache_inputs.py 将 CSR 与记录转换为路径 padding 张量，并建立 S_q 的两层微型 GNN 输入；同批每查询子图是不相连的节点区间，没有实体 ID 可学习表。
