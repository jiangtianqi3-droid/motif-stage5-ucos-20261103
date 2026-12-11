# 25 图暴露与源图重叠审计

口径：12 张 GraIL + 13 张 InGram。三张源图另列；ILPC-small 等外部历史图为补充审计。
四类采用优先级：源域训练 / 开发选参 / 历史已暴露 / 独立跨源盲测。历史暴露区分精确版本实测与仅来源家族暴露。
三源：FB15k-237、WN18RR、CoDEx-M。事实去重后重叠率为交集/目标独特事实数；实体、关系重叠率另存 JSON。
无名称的 WN/Wikidata ID 仍可比较同一来源命名空间；名称匿名性不等于不可比较。合成或不可映射命名空间返回 null。文本词典不能从 ID 凭空恢复。

|图|分级|精确版本指标|匿名|三源事实重叠数（FB/WN/CoDEx）|
|---|---|---|---|---|
|FB15k237Inductive_v1|历史实验已暴露图|True|False|7138/0/0|
|FB15k237Inductive_v2|历史实验已暴露图|False|False|15997/0/0|
|FB15k237Inductive_v3|历史实验已暴露图|False|False|29317/0/0|
|FB15k237Inductive_v4|历史实验已暴露图|False|False|45109/0/0|
|WN18RRInductive_v1|历史实验已暴露图|True|True|0/8031/0|
|WN18RRInductive_v2|历史实验已暴露图|False|True|0/21963/0|
|WN18RRInductive_v3|历史实验已暴露图|False|True|0/36468/0|
|WN18RRInductive_v4|历史实验已暴露图|False|True|0/24031/0|
|NELLInductive_v1|开发与超参选择图|True|False|0/0/0|
|NELLInductive_v2|历史实验已暴露图|True|False|0/0/0|
|NELLInductive_v3|历史实验已暴露图|True|False|0/0/0|
|NELLInductive_v4|历史实验已暴露图|True|False|0/0/0|
|FBIngram_25|历史实验已暴露图|True|False|105189/0/0|
|FBIngram_50|历史实验已暴露图|False|False|91928/0/0|
|FBIngram_75|历史实验已暴露图|False|False|68507/0/0|
|FBIngram_100|历史实验已暴露图|False|False|65015/0/0|
|WKIngram_25|历史实验已暴露图|True|True|0/0/7896|
|WKIngram_50|历史实验已暴露图|False|True|0/0/5520|
|WKIngram_75|历史实验已暴露图|False|True|0/0/2026|
|WKIngram_100|历史实验已暴露图|False|True|0/0/7591|
|NLIngram_0|历史实验已暴露图|False|False|0/0/0|
|NLIngram_25|开发与超参选择图|True|False|0/0/0|
|NLIngram_50|历史实验已暴露图|True|False|0/0/0|
|NLIngram_75|历史实验已暴露图|False|False|0/0/0|
|NLIngram_100|历史实验已暴露图|False|False|0/0/0|
|ILPC2022SmallInductive_small|历史实验已暴露图|False|True|0/0/94811|
|Metafam_Metafam|历史实验已暴露图|False|True|None/None/None|
|WikiTopicsMT1_tax|历史实验已暴露图|False|True|0/0/133|
|WikiTopicsMT2_org|历史实验已暴露图|False|True|0/0/1105|
|WikiTopicsMT3_art|历史实验已暴露图|False|True|0/0/1329|
|FBNELL_FBNELL_v1|历史实验已暴露图|False|False|9127/0/0|

ILPC-small 永久剔除：与 CoDEx-M 的规范事实交集 94811；逐划分计数见 results/exposure_20261125/exposure.json。
独立跨源盲测图：0。缺失原始图：0。未证明精确版本接触不代表可恢复盲测资格。
Metafam 虽与三源来源不同，历史已审计并运行，不再是真正未暴露盲测。
词典：官方只携带 FB15k237_V1。其余 Freebase 图只可按真实 MID 交集部分复用；WN/NELL/Wikidata 需资产映射。数字/哈希 ID 不当文本。
历史证据：protocol.json、stage6/stage7、D:/motif-phase4-work/data_split_manifest.json 和 dataset_audit.csv；这些文件只读。
全部文件 SHA256、源图两端命名空间、每个 split 重叠数和率均保存在 JSON。

## 源域污染与验收门

FB/WN GraIL所有版本的test_ind及valid_ind都在相应预训练源事实中；不能以局部G_obs不含测试边就声称零样本独立性。FB-25测试4969/5716与FB训练源重叠；WK-25测试280/1131与CoDEx-M重叠。

这是实际历史预训练暴露/评测污染，不是本轮缓存插入测试边。新增检索数据流测试通过，但当前完整协议仍为No-Go；必须隔离来源与确认评测才能解除。

25图定义也已核对作者数据表：https://arxiv.org/html/2510.13909v2（12 IndE +13 IndER，另3源图）。
