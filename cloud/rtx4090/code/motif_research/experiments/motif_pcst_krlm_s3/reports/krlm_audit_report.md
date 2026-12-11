# KRLM 官方源码审计（2026-11-25，编码前）

审计对象：`D:/motif-phase4-work/motif-pcst-api-poc-20261117-codex/third_party_sources/KRLM`。
本地干净 HEAD 与 `git ls-remote origin HEAD` 均为 `984f7f5e890271a949c8f7b1105ea653f29eb765`。
原始副本只读；本工程不会修补或复制冒充官方实现。来源：[官方仓库](https://github.com/lazyloafer/KRLM/tree/984f7f5e890271a949c8f7b1105ea653f29eb765)。

## 权重、配置与许可

- README.md 给出 `dataset_and_PTweight_GoogleDrive.zip` 链接，说明其中含 LoRA/PT `model.pth` 与数据，另需自行取得 Llama-2-7b-chat-hf 底座。故不能报告“官方无预训练权重”；准确状态是**公布下载入口，未下载、未验证内容或完整性**。本轮 Drive 页面读取失败，不能保证资产现在可下载。
- Git 中 `Llama-2-7b-chat-hf_LORA/best_pretrain/README` 仍写 accepted 后上传；`kgmodel_source/kgfm.pth` 为结构编码器权重，不是完整 KRLM PT。`tasks.py:491 load_ckpt` 需另行审查匹配键；路径约定与 README 的根目录路径不完全一致。
- configs.py 提供 dim=64、structure_fq=4、Llama-2-7b-chat-hf；KGFM_config/config.yaml 为 6 层 64 维。未附可核验的完整 LLM config.json、tokenizer、PT 配置指纹。
- 未找到仓库顶层 LICENSE / checkpoint 单独许可。依赖的许可证不能替代 KRLM 源码/权重许可；Llama 底座另受其上游条款约束。本轮不作法律许可已明确的断言。
- 原生入口是训练+evaluate；加载完整 PT 后可构造 eval-only 调用，但本轮未验证直接零样本。缺底座、PT、兼容依赖时不能仅靠 kgfm.pth 运行。

## 调用链与 KRL Attention

`LQLModel.forward`（model_v2.py:320）→ `KnowledgeEncoder.forward`（KGFM/models.py:16）→ `EntityNBFNet.forward/bellmanford` → `candidate_nbf_target_output` → `self.llm(... structure_embeddings=...)`（model_v2.py:394）→ `LlamaForKGReasoning.forward` → `LlamaModel.forward` → `LlamaDecoderLayer.forward` → `LlamaAttention.forward`。

论文 Eq.14 对应的联合知识/语言 attention 操作位于 llama_model.py:270–300：计算结构 QK，前置拼接语言 attention logits，联合 softmax，再乘拼接的结构/语言 V。OpenReview PDF 被验证页拦截后，已从[作者 arXiv v2 附录 D](https://arxiv.org/html/2510.13909v2#A4)独立核对 Eq.14：它是联合 attention 对最后 token 的分解形式；源码实现批量所有 token 的联合形式，不存在单独名为 eq14 的函数。与论文相比，源码使用逐头语言 head_dim 缩放，且注入层受 structure_fq 控制。

| 项目 | 真实接口 |
|---|---|
| E_mem | `structure_embeddings`: [B,50,d]，默认 d=64，原生未显式转换 dtype，常规结构分支 float32 |
| M_Q | 每个注入层独立 `structure_q_proj`: H→Hkv*(d/Hkv)；原生 view 为 Hq 个头，要求 Hq=Hkv，否则 GQA 可能形状错误 |
| K | 直接 reshape E_mem，无 `structure_k_proj`（被注释） |
| M_V | 每个注入层独立 `structure_v_proj`: d→Hkv*head_dim；非共享 |
| 缩放 | 除以 sqrt(language head_dim)，不是 sqrt(structure head_dim) |
| 候选 | KGFM/models.py:257 左右对全实体 total_score argsort，取 50，gather 最后一层 64 维 node state；candidate ID 本身未在返回 tuple 中单独返回 |
| Padding | 只为所有结构槽位添加零 attention bias，**不支持结构槽位 padding mask**；零向量 padding 仍消耗 softmax 质量 |
| 层数 | `layer_idx % config.structure_fq == 0`；参数默认 fq=4。32 层时为 0,4,…,28 共 8 层，不是默认 32 层。Llama3/Mistral 使用硬编码 fq=3 |

独立入口适配可以直接给 llm 传 `structure_embeddings`，Mode B 完整 50 槽无需 padding 改写。Mode A 变长证据的 mask 必须由独立 attention 包装器处理；仅输入 pre-hook 无法让原 attention 正确屏蔽 padding。保留原源码，Phase 1 在项目内提供 subclass/wrapper。当前 LlamaModel 的 checkpoint 分支（llama_model.py:518）未传 structure_embeddings，且 decoder 的位置参数表含扩展字段，不得直接开启后声称兼容。

## 预测与蒸馏

- KnowledgeEncoder 是 RelHCNet + EntityNBFNet；关系表示 [B,R,64] 对查询关系条件化，实体表示 [B,N,64] 对 (head, relation) 条件化。bellmanford 同时返回末层状态和 `[末层状态, query]` 的 128 维预测特征。
- model_v2.py:241 `get_target_embedding`：冻结词表 `.weight.data` 经 TextAggregator；以 head 文本初始化全节点输入，`tail_context_retriever=EntityNBFNet(is_target=True)` 为 GNN_p，返回 [B,N,128]；与 last-token hidden 降维 [B,64] 拼为 192 维，经 `self.mlp`→[B,C]。C 取 batch.triplets 的候选维，**最终预测不原生限制为记忆 Top-50**。
- 训练返回语言 BCE、结构 BCE、双向 KL（model_v2.py:437–442）；pretrain.py:250 / main.py:198 加权求和。KL 两端没有 detach。eval 使用对两个分支 logits `clamp_min(1e-9)` 后各自 softmax 再均值，负 logits 的差异被截断；本项目保留结构 logits 原语义，不继承该截断。
- 单向结构锚定：冻结原 kgmodel 参数并 eval，缓存全部 detach；保留语言预测损失 + KL(log_softmax(language),softmax(structure.detach()))，移除结构 BCE 与反向 KL。LLM 本体参数冻结时不可用包住整个 LLM forward 的 no_grad，否则插件梯度也断开。
- memory→structure Q/K/V→hidden→last token→predictor 的路径可微。零残差 gate 第 0 步只向 alpha 和 KRL 适配层传梯度，路径编码器/残差投影须第 1 步才开始收到梯度。本轮以明确隔离的 CPU Mock 验证此数学性质，不声称验证完整官方模型。

## 低比特与实现冲突

- 无 BitsAndBytesConfig / NF4 原生加载配置，未实测 4bit。需在独立 loader 量化 LLM 线性层，保留 structure projections/插件 FP32 或 BF16，显式边界 dtype；`.to(device)`、FP32 input_embs 分配、TextAggregator(dtype=float)、lm_head.weight.data 与低比特权重都需处理。
- README accelerate 示例 mixed_precision=no；无 BF16 实测。原生 FP32 投影与低精度张量存在 dtype 风险。AttE 的 `.cuda()` 是设备硬编码（当前默认未使用）。
- llama_model.py 为显式 matmul/softmax；导入 Flash/SDPA 不等于使用。pretrain.py 注释 Flash 参数会出错。联合知识前缀须自定义 additive mask 才能切到 SDPA，不能直接替换为标准 causal attention。
- environment.yml 包含 torch=2.6.0、transformers=4.57.1、peft=0.17.1、flash-attn=2.7.4.post1，但源码导入旧版 LlamaFlashAttention2 / LlamaSdpaAttention，环境清单本身不保证可运行。当前 WSL 的 2.1.0+cu118 环境不升级。
- README 指向的 pretrain.py:39–40 仍导入 `motif.util`、`motif.models.MOTIF`，而当前树仅携带 KGFM；main.py 则导入 KGFM 的 KnowledgeEncoder。这是两条入口的真实差异，不能把 main.py 调用链冒充 README 入口已可直接运行。KGFM/models.py 顶层 `from util` / `from base_nbfnet` 又依赖额外模块路径。Phase 1 独立 loader 须显式解析此命名空间，避免意外导入本地冻结 MOTIF（其 forward 仅返回分数，无法满足 LQLModel 的 8 项 tuple）。`config.structure_fq` 也未由 pretrain/main 显式写入 base LlamaConfig，不能只传命令行参数就视为生效。
- 冻结主干/结构编码器而训练新增插件与 structure projections 在架构上可行；原生训练没有冻结 kgmodel（相关代码被注释）。需独立参数白名单与梯度审计。
- 14–18GB 仅属设计假设，本轮没有大型模型显存实测。

## 文本、指令与归纳数据

- 没有名为 entity2text / relation2text 的完整跨图工具；preprocess_v2.py:174 `load_dict` 读取 name_entity.txt、name_relation.txt，与 ent2id[_ind] / rel2id[_ind] 映射；逆关系名称加 inverse of。WN 分支取第一个逗号前名称；重复关系名加编号，可能丢别名。
- Git 中只携带 FB15k237_V1 的词典和处理数据；不能据 configs.py 的数据名注释声称其余 25 图词典已齐备。Freebase 相同 MID/关系命名空间可以显式 ID join 部分复用；WN 需要外部真实词典；数字/哈希实体的 InGram 版本缺可核查映射时必须匿名。
- preprocess_v2.py 的 create_lql_from_kg / sampling_relation_paths 生成 KRL Instruction、最长 3 步的路径；末尾按 transductive / inductive / full_inductive 分支处理。loader.py:116 load_lql 使用 train/valid 与 test_ind（除三源图），load_kg 使用 train 图、归纳 train_ind 图和逆向扩边。不是一个可直接接受任意 MOTIF 图缓存的通用 IndE/IndER API。

## Phase 1 两条方案（本轮不执行）

有完整 PT：用户/后续任务取得并核验 Drive 资产和许可、底座 revision/tokenizer/config/hash；隔离兼容环境，修复独立 config 注入、GQA、padding 与 checkpoint wrapper；先单查询 eval-only，再 Track-A=MOTIF cache 与 Track-B=KRLM-native cache 对照，保留 K1+ 同步数对照。

无可用 PT：先随机初始化 2 层小 LlamaConfig（Hq=Hkv，d 可整除头数），仅在本地合成/源域小批形成 tokenizer→memory→attention→预测→单向 KL 最小闭环；该结果只验证接线。随后在源域训练适配层/必要的微型语言分支，再单独授权评估是否启动 7B；不能把小模型闭环称为 KRLM 复现。

目前源码已核实，但完整 PT、许可、依赖和原生接口差异尚未消除，最多允许 **Conditional Go：继续接口工作，暂缓 7B 训练**。
