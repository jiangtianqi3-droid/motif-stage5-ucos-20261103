# Phase 0.5 官方适配与微型蒸馏闭环

**Engineering Gate：Eng-Conditional-Go。Data & Blind-Test Gate：Data-Blocked。**

真实官方类接口、5处核心适配和微型闭环全部通过。完整PT归档超过500MB且KRLM自身许可未明确；Llama底座配置下载需授权，因此不能判Eng-Go。没有新独立盲测来源或干净检查点，不能放行正式25图/独立盲测。

## 起点、隔离与文件
仓库 `D:\codex\图谱关联挖掘`；分支 `experiment/krlm-phase05-adapter-closure`；HEAD `1c8973a5a79a36ef6e2eb199d340f8f24fde5643`。新增代码留在工作区，未自动提交/push，未推进Phase 1。
原240个Phase 0交付文件、原ARTIFACT_MANIFEST、2567个P2文件、67个官方源码/数据文件均逐SHA256保持不变；冻结MOTIF检查点哈希也相同。验证结果见 results/phase05_preflight/protection_verified.json。
新增源码：krlm_official_loader.py、krlm_official_adapter.py、distillation_loss.py、phase05_tiny_model.py。新增4个test_official*/test_checkpointing_and_gqa/test_tiny_distillation_closure测试文件与phase05_helpers.py；新增configs/phase05与Phase 0.5专用脚本/日志/报告。完整新文件清单见PHASE05_ARTIFACT_MANIFEST.json。

## PT与词典
详见 krlm_pt_and_vocab_audit.md：官方Drive包588,636,273 bytes，未下载；没有读取完整PT state_dict或归档内许可。现有2.26MB kgfm.pth安全读取93个结构张量，不含KRL记忆投影。HF元数据主分支SHA已记录，但不能当作PT训练revision；config/tokenizer下载401。
独立WordNet真实定义表已取得并保留来源/许可/SHA，WN18RRInductive_v1实体覆盖0%→100%（922/922）；四图关系文本覆盖100%，其他三图实体覆盖保持99.68%/100%/100%。新词典为overlay，没有改旧缓存匿名回退状态。

## 五处修复与真实官方调用链

|修复|实现与验证|
|---|---|
|命名空间|私有_krlm_official_<pathhash>包，AST只在内存重定位from motif/KGFM/util/base_nbfnet/datasets；pretrain的MOTIF导入映射到官方KnowledgeEncoder。绝不执行会自动训练的pretrain/main模块globals。项目motif/MOTIF导入身份前后不变。|
|structure_fq|显式配置官方默认4、every_layer=1、top_half_only策略；4层注入索引分别[0]、[0,1,2,3]、[2,3]，MHA/GQA均测试。32层官方默认只注入8层。|
|Padding Mask|官方LlamaAttention子类，继承官方初始化/投影/RoPE；投影前清除无效memory，softmax前加负无穷mask，空注意力行安全处理。MHA与原始官方FP32 attention逐位相同；全False与±1e4垃圾前向/反向严格不变。|
|Checkpoint|保留官方LlamaModel/DecoderLayer forward；替换实例checkpoint调度函数，将hidden/E_mem/bool mask显式作为checkpoint输入；重入模式必要时提供输入梯度桥接，基础参数仍冻结。两种reentrant模式下所有白名单梯度与关闭checkpoint一致。|
|GQA/Dtype|结构Q输出Hq*(d/Hkv)，K/V按KV分组repeat；MHA4:4/GQA4:2均通过。扩展Q时按组保留native投影权重。注意力logits/softmax为FP32；编码器和预测器是明确的FP32岛，GEMM在GPU autocast BF16/FP16运行，显式处理普通device属性。|

实际对象：官方llama_model.LlamaForKGReasoning → 官方LlamaModel → 官方LlamaDecoderLayer → 适配后的官方LlamaAttention子类；预测路径调用官方model_v2.LQLModel.get_target_embedding、TextAggregator、KGFM.models.EntityNBFNet及官方预测MLP。不是Phase 0的MockKRLAttention。
额外必要兼容：官方稀疏算子包导入会触发C++编译，微图实验为真实EntityNBFNet层安装原native接收/发送方向的可微torch sum后端，保留官方bellmanford、relation_projection、update/LayerNorm。独立dense参考最大误差2.3841858e-7（预设atol/rtol=1e-6），不冒充官方fused kernel性能复现。
预测GNN为2层微型配置，LLM为4层/128隐藏/256中间/512字节词表，结构维度64。预测器eval模式仅避免训练时删除边/重建图，参数仍可训练；G_obs只含CSR真实事实及正逆边，batch.triplets是评分索引，不进入观察事实。

## 十步闭环与精确断言
58组主矩阵：MHA/GQA ×4组配置 ×（CPU FP32 checkpoint关闭/两种开启，GPU BF16/FP16两种checkpoint开启）=56；另有2组K5 NF4码本模拟。另6组K5梯度细化验证分别证明Wp和bp，避免仅按模块总范数掩盖单项零梯度。
每组使用全部16条真实缓存查询；监督只用冻结结构分布及其argmax伪标签，不读取测试金标。固定lambda=.5、SGD lr=.01、momentum=0、weight_decay=0、10次更新。随机基础权重全部冻结，只开放路径编码/混合记忆、注入层KRL投影及官方预测适配层。
以下为CPU FP32、checkpoint关闭的代表数值；GPU列为对应架构/配置在全部低精度主矩阵中的最大allocated。loss只用于工程链路核验，不是任务精度。

|架构|配置|Step0对K1误差|loss 0→9|Step10 tanh(alpha)范数|冻结哈希|GPU allocated MiB|
|---|---|---:|---|---:|---|---:|
|MHA4:4|K1|0.0|2.76802015→2.68808460|—|一致|155.06|
|MHA4:4|K1+|0.0|2.76802015→2.68808460|0|一致|246.55|
|MHA4:4|K4|—|2.76839900→2.68591285|—|一致|243.99|
|MHA4:4|K5|0.0|2.76802015→2.68808460|1.6028178e-05|一致|246.80|
|GQA4:2|K1|0.0|2.77739620→2.65910983|—|一致|155.13|
|GQA4:2|K1+|0.0|2.77739620→2.65910983|0|一致|246.62|
|GQA4:2|K4|—|2.77761269→2.66949844|—|一致|244.37|
|GQA4:2|K5|0.0|2.77739620→2.65910983|3.0608197e-05|一致|246.61|

K1+：所有10步路径编码器/Wp/bp/alpha梯度为0，插件最大更新0；KRL/预测器梯度非零并执行正常优化。K5：所有精度Step0对K1的logits/loss差值0；Step0 alpha非零而路径/Wp/bp严格0，Step1均非零；每步及第10步无证据槽位严格torch.equal。
K4：真实路径摘要与40+10槽切分有效；每组有51个补零槽位（16查询合计），篡改为大幅随机垃圾后全模型logits及白名单梯度误差均0。
Wp/bp分别核验（Step1梯度L2范数）：

|架构|精度|Wp|bp|
|---|---|---:|---:|
|MHA4:4|fp32|8.60138571e-10|2.87733448e-10|
|MHA4:4|bf16|8.4075702e-10|2.81182772e-10|
|MHA4:4|fp16|8.46327286e-10|2.83223445e-10|
|GQA4:2|fp32|1.74387449e-09|6.04883255e-10|
|GQA4:2|bf16|1.73539583e-09|6.01897698e-10|
|GQA4:2|fp16|1.7446804e-09|6.05167527e-10|

数值很小但严格非零；没有破坏alpha=0初始化，也没有用容差把零梯度判为非零。细化运行的所有PathEncoder参数也分别验证了Step0零/Step1非零。

## Checkpoint与精度误差

|架构|精度|Checkpoint输出/损失/梯度误差|autocast相对同设备FP32 logits最大误差|
|---|---|---|---:|
|MHA4:4|fp32|0 / 0 / 0（两种reentrant均通过）|0|
|MHA4:4|bf16|0 / 0 / 0（两种reentrant均通过）|0.0007699877024|
|MHA4:4|fp16|0 / 0 / 0（两种reentrant均通过）|7.131695747e-05|
|GQA4:2|fp32|0 / 0 / 0（两种reentrant均通过）|0|
|GQA4:2|bf16|0 / 0 / 0（两种reentrant均通过）|0.001548975706|
|GQA4:2|fp16|0 / 0 / 0（两种reentrant均通过）|0.0001039355993|

这里的跨精度误差使用alpha=.02的独立checkpoint梯度对照，不与K5 Step0=0等价性混淆。没有静默放宽Checkpoint或Padding Mask容差。
NF4只做29个基础线性层的真实NF4码本数值模拟（每张量scale、FP32存储），MHA/GQA均完成10步且梯度/冻结检查通过；没有安装或宣称已验证bitsandbytes真实4bit存储/加载/内核，也没有声称节省了量化显存。

## 测试、资源与错误现场
原7类45项回归全部通过；新增4文件29项通过。补入细粒度梯度见证后局部复核2项；增强三种注入策略的实际前向/反向及安全入口import验证后，局部复核8项，均通过。唯一测试总数为74，失败0，跳过0，不把重复执行计为新增测试。
主矩阵耗时181.27s；GPU=NVIDIA GeForce RTX 3060 Laptop GPU，共享torch=2.1.0+cu118，Transformers=4.45.2（独立target目录）。
主矩阵及梯度细化最大PyTorch allocated=246.80MiB，reserved=290.00MiB。这些仅是微型模型/缓存的实测，不是7B显存，也不含桌面其他进程。
首次运行发现torch2.1即使enabled=False也拒绝CPU autocast dtype=float32，改用nullcontext；第二次发现官方TextAggregator普通device属性不会随.to(cuda)迁移，改为显式同步。两个错误现场均保留，最终主矩阵来自run03，未改第三方原文件。
可运行进度窗口读取phase05_progress.json；任务完成后不会继续训练。没有大型模型权重下载、外部LLM API或25图模型评测。

## 双门与4090前置动作
**Eng-Conditional-Go**：五处适配、原45项/新增29项、MHA/GQA/两种checkpoint/FP32-BF16-FP16及四组十步闭环全部通过且冻结参数零漂移；完整官方PT/许可与底座授权仍需人工处理。
**Data-Blocked**：没有新增独立来源预注册，也没有排除目标来源的干净检查点。维持Phase 0的源域预训练包含目标测试事实这一结论，工程通过不能放行正式25图或独立盲测。
4090前仅余：取得明确源码/PT许可与可审查checkpoint及准确底座revision/tokenizer/config；在隔离环境核验真实PT键名映射并做单图/小样本实际量化与显存冒烟。正式盲测还需另行解除Data-Blocked。以上均未在本轮自动执行。
