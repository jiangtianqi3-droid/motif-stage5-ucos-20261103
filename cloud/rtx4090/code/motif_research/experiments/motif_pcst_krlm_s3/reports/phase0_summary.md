# Phase 0 总结与验收门

**最终结论：No-Go（当前配置不得进入 RTX 4090 正式训练/独立盲测）。**
本地工程模块与全部7类测试已完成。阻断来自真实数据审计：冻结骨干的源域预训练事实直接包含目标测试答案，当前25图没有真正独立的跨源盲测图。新增缓存零泄漏通过，并不能消除预训练暴露。
若只评估代码接口成熟度，可继续小模型接口适配；这不是放行4090或声称已复现KRLM。另有官方PT内容/许可证未核验，以及官方入口/依赖/padding/checkpointing差异，原本也最多满足Conditional Go。

## 仓库与新增资产

仓库 `D:\codex\图谱关联挖掘`；分支 `experiment/krlm-phase0-hybrid-memory`；HEAD `1c8973a5a79a36ef6e2eb199d340f8f24fde5643`。
新增目录 experiments/motif_pcst_krlm_s3/：缓存导出/校验、CSR→路径输入、PathTreeEncoder、Mode A/B、独立KRL Hook/Mock与单向KL、分差融合、7个测试文件、原始数据只读审计/获取、日志/配置/6份报告及实时进度窗口。
历史 P2 与官方KRLM源码未修改；冻结权重SHA、模型参数及D*缓冲前后相同。原有未跟踪V2源码没有被吞并、覆盖或删除。

## 上游与KRLM

v2三项修复真实存在，4图200条Pilot可复用；保留v1/v2版本和来源哈希。v2效果仍只是Pilot，不声称显著优于v1，也不比较不同计时起点的速度。
KRLM官方源码 HEAD 984f7f5e890271a949c8f7b1105ea653f29eb765；已核对完整调用链和Eq.14对应代码。README提供PT+数据链接，Git内只有结构权重与示例词典；完整PT实际内容/许可未验证，未下载7B。
关键改写：独立loader解决pretrain导入motif与main导入KGFM差异，显式config.structure_fq，Padding Mask包装器，checkpoint传记忆，GQA与dtype边界；原生默认不等于全32层注入。

## 25图与源图重叠

12 GraIL +13 InGram（已与作者arXiv v2数据表核对），全部原始文件CPU审计完成，缺失0；三源图独立列为源域训练图。25目标按优先级分为2张开发选参、23张历史/来源家族已暴露；其中15张未找到精确版本本地模型指标，绝不声称其已逐图跑过。独立跨源盲测为0。
FB/WN GraIL各4版本的全部原始事实都包含在对应源域训练快照中，包含test_ind真值。FBIngram_25测试事实4969/5716（86.93%）出现在FB源域训练快照；WKIngram_25为280/1131（24.76%）出现在CoDEx-M。
ILPC-small全体规范事实与CoDEx-M交集94811/105386（89.97%），test为2601/2902（89.63%），永久剔除。NELL/NL的三源词面重叠为0也不恢复开发/历史来源盲测资格。

## 真实缓存

运行 `phase0_real_20261125_05`，每图4条，共16条；全部64维，候选[4,50]与表示[4,50,64]，真实全实体logits重放均逐位一致。

|图|节点CSR总项|关系CSR总项|Top50外节点累计|非查询关系累计|实体文本覆盖|
|---|---:|---:|---:|---:|---:|
|WN18RRInductive_v1|12|12|1|8|0.00%|
|FBIngram_25|65|26|32|22|99.68%|
|FB15k237Inductive_v1|71|80|23|77|100.00%|
|NELLInductive_v1|56|30|4|30|100.00%|

CSR只保存每查询S_q的唯一节点/关系，包含正逆关系；实体/关系表示均为冻结模型真实查询条件化状态。Top50外节点项统计含S_q所有端点，不只严格内部桥接点，不跨查询去重。无名称的WN实体显式匿名，融合gamma=0。

## 模块与测试

Mode B完整50槽、alpha全零、显式二值mask与训练后无证据向量恒等；Mode A支持五种50总槽比例、类型嵌入、右侧补零和有效mask。PathTreeEncoder支持1–3跳、注意力聚合、可选2层S_q GNN和空路径严格零。
MarginGatedFusion为固定未拟合门控，接收原始结构分/语言分/分差/事实数/文本标记；匿名严格纯结构回退。没有引入目标图实体/关系ID可学习表。
最终7/7类、45/45子项通过，失败0、跳过0。Step0最大误差0；Step0/Step1/K1+精确梯度断言通过，无新增数值不一致或梯度阻断。
未实现并未声称完成：官方7B模型端到端、真实预测头/蒸馏训练、NF4/BF16/SDPA/Flash/checkpoint适配的实测、Mode A正式官方padding包装器、各比例搜索及4090显存测量。
3060 Laptop（6GB）仅冻结MOTIF小批推理：allocated峰值297.78MiB、reserved 408.00MiB、RSS 1017.01MiB；CPU完成Mock。未跑7B/8B训练、未调用外部LLM API、未做25图全量模型评测。

## Phase 1前必须解决

1. 独立来源与暴露协议：为后续确认实验取得尚未用于选择、且未被冻结预训练来源覆盖的新来源图，预注册观察图/查询/选参边界；或另设从预训练中排除目标来源的检查点。不得在本轮修改冻结骨干来掩盖问题。
2. 官方PT与底座：核验下载资产、许可、revision、tokenizer/config及checkpoint键；不可用则先源域小模型完整闭环，不把Mock称作复现。
3. 独立适配层修复命名空间、GQA、显式结构层频率、padding、dtype和checkpoint记忆传递；先微型模型+单向结构锚定蒸馏测试，再单查询真实PT推理。
4. 若以后放行4090，先做单步峰值显存实测，冻结LLM/结构骨干并只开放白名单插件/KRL层；K1+同训练步数、v1/v2及embedding_source Track-A/B对照均预先固定。
本轮止于Phase 0，未自动推进Phase 1。全部结果索引见 README.md、final_integrity.json 和 ARTIFACT_MANIFEST.json。
