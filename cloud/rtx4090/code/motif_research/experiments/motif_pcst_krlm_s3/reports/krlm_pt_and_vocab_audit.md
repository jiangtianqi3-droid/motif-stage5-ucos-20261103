# KRLM PT、底座与文本词典核验（Phase 0.5）

日期：2026-11-25。基线为只读官方提交 `984f7f5e890271a949c8f7b1105ea653f29eb765`；所有 HTTP 元数据、响应体哈希和错误见 `results/phase05_metadata/`。不改写任何 Phase 0 文件。

## PT 与许可结论

|资产|真实核验|处理|
|---|---|---|
|[官方 Drive](https://drive.google.com/file/d/1R4k55j2N6Xw_rPRdKX8Y6athEemZLKAl/view)|页面 HTTP 200；文件名 dataset_and_PTweight_GoogleDrive.zip；viewerData.itemJson[25][2] 为 **588,636,273 bytes**（588.64 MB / 561.37 MiB）|超过500 MB，未下载归档、未确认归档内部文件清单；也未发现单独 KRLM PT 许可|
|Drive 下载端点|HEAD 返回200但 Content-Type 为HTML、Content-Length为0|这不是压缩包大小，不能据此声称小文件；以页面元数据判定超限|
|GitHub releases API|200，空数组|没有找到另行发布的轻量 PT release|
|本地 kgmodel_source/kgfm.pth|2,260,294 bytes；安全 weights_only=True 读取 **93** 个模型张量|只读已有结构编码器；不含 structure_q_proj/structure_v_proj，不能冒充完整 KRLM PT|
|KRLM 源码/权重许可|固定源码树内没有 LICENSE 文件；Drive 包内许可未读取|许可未明确，不能据依赖许可证推断 KRLM PT 已获使用授权|

README 的“PT+数据包”与底座另行下载说明仍然存在，但不能仅凭588MB体积推断包内权重种类，也不能宣称已经核验完整PT键名/训练配置。完整PT的 `state_dict`、底座训练revision、structure_fq/K/d配置仍待作者/用户提供。现有小型结构权重的全部键/shape/dtype/哈希已落盘 `local_kgfm_state_dict.json`。

精确阻碍与人工提供清单：请在获得作者许可后，手动获取该归档并**仅提取** `model.pth`、对应 config/tokenizer清单、训练命令/底座revision、许可文件及实体/关系名称表；先提供文件大小与SHA256。若提取的checkpoint仍超过500MB，本工程继续只接收元数据和键名/形状清单，不自动下载。

## Llama-2 底座

官方 README 指向 `meta-llama/Llama-2-7b-chat-hf`。HF API 公开元数据可达，观察时主分支SHA为 `f5db02db724555f92da89c216ac04704f23d4590`，gated=`manual`；**该SHA不是已经证实的KRLM训练底座revision**。

API 标明 LlamaForCausalLM，并给出 BOS=`<s>`、EOS=`</s>`、UNK=`<unk>`、pad_token=null及chat模板。`config.json` 与 `tokenizer_config.json` 的实际下载请求均为401；底座需在 HF 获得 Meta 授权。API model card附 Llama 2 Community License；它不替代 KRLM 自身的缺失许可。没有下载任何7B/8B权重。

`links` 保存官方README与根脚本中的全部HTTP链接及来源文件；数据集原始来源已在Phase 0审计，不将源码注释中的28图名称当作28套已提供词典。

## WordNet 与四图文本覆盖

KRLM 固定源码仅附 FB15k237_V1 的 name_entity/name_relation，未附 WN 名称表。定向扫描本地研究/模型目录未找到标准 WordNet definitions/entity2text 文件；不能拿旧语义向量或生成描述冒充词典。

取得真实公开词典：[KG-BERT 保留的 WordNet 定义表](https://raw.githubusercontent.com/yao8839836/kg-bert/master/data/WN18RR/wordnet-mlj12-definitions.txt)，4,414,562 bytes，SHA256：

`70d85bc995d4f82c6c1038d6a3869a149e50622fbdf846af3ab45c519521f627`

这是独立公开来源，**不是声称已取得 KRLM 官方 WN 词典**。原synset offset、词形/POS/sense标识与definition均保留；以8位原始offset映射原观察图词表，不凭数字ID生成名称。WordNet使用条件核对[Princeton许可说明](https://wordnet.princeton.edu/license-and-commercial-use)，完整许可保存在 `WORDNET_LICENSE.txt`，KG-BERT仓库许可也单独保存，不能混为一谈。原WN18档案下载链接存在证书过期错误，未关闭TLS验证来绕过。

新运行 `results/phase05_vocab_check/` 只创建词典overlay，不修改 Phase 0 的struct_cache、manifest或text_vocab。

|图|实体总数|原实体文本覆盖|新实体文本覆盖|关系文本覆盖|
|---|---:|---:|---:|---:|
|WN18RRInductive_v1|922|0.00%|**100.00%**|100.00%|
|FBIngram_25|4097|99.68%|99.68%|100.00%|
|FB15k237Inductive_v1|1093|100.00%|100.00%|100.00%|
|NELLInductive_v1|225|100.00%|100.00%|100.00%|

缺名称的个别FB实体仍保留未知文本，不填伪名称。WN旧缓存仍保持anonymous_graph=true；新overlay已含真实名称，可明确记录为false。没有以此修改旧缓存中匿名图谱gamma=0回退记录。

## 无完整PT时的精确工程替代方案

`configs/phase05/tiny_closure.json`：真实官方 LlamaForKGReasoning +4层 LlamaDecoderLayer，hidden=128、intermediate=256、vocab=512、memory_dim=64、MHA4:4/GQA4:2，官方LQLModel预测适配层及2层EntityNBFNet。以固定UTF-8字节分词处理真实词典文本，基础随机权重完全冻结；使用Phase 0的16条真实查询/CSR，固定教师argmax伪标签和lambda=.5单向蒸馏，**不打开测试金标文件**。

启动命令（新运行日志独立落盘；已完成matrix不会覆盖）：

```powershell
wsl -d Ubuntu-24.04 -- bash '/mnt/d/codex/图谱关联挖掘/experiments/motif_pcst_krlm_s3/scripts/run_phase05.sh' experiments/motif_pcst_krlm_s3/scripts/run_phase05_closure.py
```

依赖安装在 phase05_runtime/deps，复用共享torch2.1.0+cu118与既有PyG/scatter；Transformers固定4.45.2，不升级共享环境。该闭环只证明真实官方接口与梯度可运行，既不是7B复现，也不是任务指标提升。数据盲测门继续 **Data-Blocked**。
