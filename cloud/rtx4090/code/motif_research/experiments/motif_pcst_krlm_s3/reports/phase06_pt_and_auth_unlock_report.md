# Phase 0.6 官方资产核验与千问小试

2026-11-26，本地 RTX 3060 Laptop GPU 6 GiB，WSL CUDA。千问匿名下载和离线训练冒烟通过，项目工程门维持 `Eng-Conditional-Go`，数据门维持 `Data-Blocked`。

## 千问实测

使用 Qwen 团队公开发布的 `Qwen/Qwen2.5-0.5B-Instruct`，revision `7ae557604adf67be50417f59c2c2f167def9a775`，Apache-2.0。公开下载无需账户。988,097,824 字节的权重通过 SHA-256 校验，模型离线加载时缺失键、额外键及形状错配均为 0。 [Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

| 核验项 | 结果 |
| --- | --- |
| 输入与输出 | 4 图、16 条冻结缓存查询，每条 50 个候选，候选得分形状为 `[16, 50]` |
| 底座与记忆 | BF16 千问 24 层，隐藏维 896，14 Q / 2 KV 头。每 3 层注入 64 维记忆，共 8 层 |
| 预测 | KRLM 的 `LQLModel.get_target_embedding`、`TextAggregator` 和 `EntityNBFNet`，复用 Phase 0.5 的原生 PyTorch 求和后端 |
| 初始化检查 | K1 与 K5 的候选得分逐位相同。屏蔽槽填入 NaN 后输出仍逐位相同。屏蔽半数可用槽使得分变化最大 0.8481 |
| 蒸馏 | 10 步，损失从 2.782440 到 2.703919。第 1 步更新残差门，第 2 步路径编码器与记忆映射收到非零梯度 |
| 冻结检查 | 底座与其他冻结参数的 SHA-256 前后一致。125 个证据槽更新，其他候选槽逐位保持原值 |
| 运行资源 | 3,510,785 个可训练参数，PyTorch 显存峰值分配 1.66 GiB、保留 1.71 GiB，脚本共 43.53 秒，训练进度条约 8 秒 |

蒸馏使用冻结结构得分作为教师，以教师最高分候选生成伪标签。损失变化只覆盖本次小批工程验证。首次尝试在 BF16 底座与 FP32 图解码器边界触发 dtype 错误。修正后先选出本批所需的文本词表行，再转为 FP32 交给官方聚合器，复跑通过。缓存读取器新增了可选分词器入口，原有字节分词仍为默认值。接入完成后复跑 74 项既有测试，Windows 45 项、WSL 29 项通过。完整梯度与进度见 `results/phase06_qwen_smoke_02/`。

## 官方资产与两个底座

- 官方 Drive ZIP 实测 588,636,273 字节，SHA-256 为 `52f014840e9e24fce3d615b9055f0df7e8ef5d833caf8fcb2c266c9bfe007d46`。核验 844 个 ZIP 条目和 28 个数据目录。归档内没有找到许可证。官方 WN18RR V1 实体表共 40,943 条，Phase 0.5 的 922 个原始 synset ID 全部匹配，展示名一致。完整清单见 `results/phase06_pt_audit/archive_audit.json`。
- 官方 `model.pth` 有 179 个 FP32 张量，其中 22 个为 KRL 记忆投影，48 个属于图尾实体解码器，另有图编码器和预测头等张量。记忆投影分布于层 `0,3,…,30`，Q/V 重量分别为 `[64,4096]` 和 `[4096,64]`。归档能确认发布包包含这些权重。能否复用以省去源图预训练，还取决于 Llama 底座、训练配置和加载结果，当前缺少验证。
- `meta-llama/Llama-2-7b-chat-hf` 的公共 API revision 为 `f5db02db724555f92da89c216ac04704f23d4590`，匿名配置请求仍是 HTTP 401。真实 32 层 Llama 与官方 PT 的逐键对齐没有完成，未下载 Llama 7B 权重。
- 用公开的 Qwen 7B 配置和 safetensors 索引在 `meta` 上构建 28 层、隐藏维 3584、28 Q / 4 KV 头的骨架。339 个底座键全部一致，缺失及额外均为 0。挂载千问适配器后可训练参数为 17,141,761。索引没有张量形状，下游真实 7B 权重加载和显存尚待实测。仅下载了 39,758 字节的配置、索引与许可证。 [Qwen 7B 固定 revision](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28)
- 以千问 7B 适配骨架对比官方 PT，按键映射后，21 个张量名称、形状、dtype 一致，27 个同名张量错配，131 个源键在目标中没有对应项，407 个目标非底座状态键没有源映射。目标统计含图解码器内部状态和新增插件。维度相符的少数张量只完成静态核对。千问试验重新初始化了所有图适配层，没有加载官方 PT。完整差异见 `results/phase06_pt_audit/qwen_7b_meta.json`。

## RTX 4090 迁移预检

迁移清单预计约 608.4 MB，列出文件级 SHA-256 与移植后的缓存索引，涵盖核心代码、4 图开发数据、WordNet 词典、冻结 MOTIF B2 检查点及 D* 配置、官方 ZIP 和千问 7B 小型元数据。正式图实验仍受数据门限制。以下命令只复验千问 0.5B 工程链与 7B 元数据骨架。

本机从仓库根目录运行清单校验，按需用 `--pack 输出路径` 在本地生成 ZIP。

```powershell
python experiments/motif_pcst_krlm_s3/results/phase06_pt_audit/pack_for_4090.py --check
```

4090 在解包根目录启动。先用 `nvidia-smi` 核对设备，再检查 CUDA BF16。3060 验证环境为 Python 3.9、PyTorch 2.1.0+cu118、Transformers 4.45.2、NumPy 1.26.4、PyG 2.4.0 与 torch-scatter 2.1.2+pt21cu118。辅助依赖为 PyYAML 6.0.2、Jinja2 3.1.6、easydict 1.13、safetensors 0.4.5 与 tqdm 4.67.1。将已校验的 Qwen 0.5B 模型目录单独传至 4090 并通过 `QWEN_05B_DIR` 指定路径。

```bash
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.cuda.get_device_name())'
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
lab=experiments/motif_pcst_krlm_s3
python "$lab/scripts/phase06_qwen_meta.py" \
  --metadata assets/qwen-7b-meta/a09a35458c702b33eeacc393d103063234e8bc28 \
  --official-source third_party/KRLM --archive-audit "$lab/results/phase06_pt_audit/archive_audit.json" \
  --output results/rtx4090_qwen_7b_meta.json
python "$lab/scripts/run_phase06_qwen.py" --model "${QWEN_05B_DIR:?set the local model directory}" \
  --official-source third_party/KRLM --output results/rtx4090_qwen_smoke
```
