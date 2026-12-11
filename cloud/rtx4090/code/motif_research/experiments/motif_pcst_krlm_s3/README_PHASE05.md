# Phase 0.5：真实官方 KRLM 接口闭环

结果：**Eng-Conditional-Go / Data-Blocked**。源码接口已通过微型真实官方架构验证；完整PT许可/资产和底座授权仍待人工处理。没有启动Phase 1或正式25图实验。

入口：[PT与四图词典核验](reports/krlm_pt_and_vocab_audit.md)、[五处适配与闭环报告](reports/phase05_adapter_and_closure_report.md)。Phase 0的README、报告、缓存、manifest及冻结MOTIF/官方源码均保持原样。

## 实现

- `src/krlm_official_loader.py`：私有命名空间动态加载原始官方源码，仅在内存重定位import；不执行训练入口的全局代码，不替换项目motif包。
- `src/krlm_official_adapter.py`：官方LlamaAttention子类、三种注入策略、Padding Mask、GQA、显式checkpoint记忆传递与dtype边界；另含明确标注的NF4码本数值模拟。
- `src/distillation_loss.py`：lambda=.5、冻结教师、CE+单向KL、训练白名单及参数SHA256。
- `src/phase05_tiny_model.py`：真实官方LlamaForKGReasoning/LlamaDecoderLayer与LQLModel预测器/EntityNBFNet；输入来自原16条真实CSR缓存及新的词典overlay。官方GNN使用可微torch sum小图后端，未伪称验证官方fused kernel性能。

四组K1/K1+/K4/K5；MHA4:4/GQA4:2；CPU FP32、3060 BF16/FP16、checkpoint关闭与两种reentrant。基础模型随机初始化并冻结，实验只验证接口/梯度/数值，不能当作KRLM精度复现。CE标签是冻结教师argmax，不读取测试金标。

## 资产

`results/phase05_metadata/`：Drive 588,636,273 bytes元数据、HF API授权/revision状态、原始响应/错误和本地结构检查点93张量键名。未下载完整PT或7B/8B底座。

`results/phase05_vocab_check/`：公开WordNet原始定义表、完整许可、来源SHA及四图新text_vocab overlay。WN实体覆盖922/922；旧匿名缓存没有重写。

`results/phase05_closure/matrix.json`：58组十步主矩阵；`gradient_details.json`：6组Wp/bp和全部PathEncoder参数的细化见证。每条记录有损失/梯度/冻结哈希/白名单/显存/耗时。run01、run02错误日志保留，完整主矩阵来自run03。

`results/phase05_preflight/`：原45项回归、新29项、局部增强断言复核、保护文件校验；`results/phase05_summary.json`与`PHASE05_ARTIFACT_MANIFEST.json`为本轮索引。独立依赖在phase05_runtime/deps，未升级共享torch/CUDA。

## 运行

在仓库根目录PowerShell中执行。已有完成的matrix不会覆盖；复验必须使用新的run-id：

```powershell
wsl -d Ubuntu-24.04 -- bash '/mnt/d/codex/图谱关联挖掘/experiments/motif_pcst_krlm_s3/scripts/run_phase05.sh' experiments/motif_pcst_krlm_s3/scripts/run_phase05_closure.py --run-id phase05_new_unique_id
```

新增测试（读取本轮已完成结果）：

```powershell
wsl -d Ubuntu-24.04 -- bash '/mnt/d/codex/图谱关联挖掘/experiments/motif_pcst_krlm_s3/scripts/run_phase05.sh' -m pytest experiments/motif_pcst_krlm_s3/tests/test_official_loader_isolation.py experiments/motif_pcst_krlm_s3/tests/test_official_padding_mask.py experiments/motif_pcst_krlm_s3/tests/test_checkpointing_and_gqa.py experiments/motif_pcst_krlm_s3/tests/test_tiny_distillation_closure.py -q -s
```

`watch_phase05_progress.ps1`读取Phase 0.5专用进度文件，显示完成量、ETA和最终双门结论；关闭窗口不影响后台任务。原Phase 0进度文件也没有改写。

## 进入4090前

人工明确KRLM源码/PT许可、取得可审查checkpoint及精确底座revision/tokenizer/config，再做单图小样本真实PT/真实量化/显存冒烟。当前NF4仅数值模拟、FP32存储，没有真实bitsandbytes量化结论。正式独立盲测还须另行解决新来源预注册或干净检查点；工程通过不会解除Data-Blocked。
