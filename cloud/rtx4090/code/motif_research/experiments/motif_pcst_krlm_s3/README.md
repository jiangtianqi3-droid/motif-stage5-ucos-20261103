# MOTIF + Grounded-PCST → KRLM：Phase 0

本轮完成本地工程资产，**当前验收 No-Go：暂不进入4090正式训练**。源域预训练事实覆盖部分目标测试真值，当前25图不存在真正独立的跨源盲测来源；完整PT/许可和官方接口兼容性也未实测。详见 [总结](reports/phase0_summary.md)。

原仓库与冻结骨干只读保留。分支 `experiment/krlm-phase0-hybrid-memory` 从当前 `1c8973a5a79a36ef6e2eb199d340f8f24fde5643` 建立。最新 Grounded-PCST-v2 是本工作区原有未跟踪目录，不能只凭 HEAD 识别；本工程保留其实际源码与运行资产 SHA256。

## 阅读入口

- [仓库、上游和环境](reports/phase0_environment_report.md)
- [KRLM源码、PT、词典和接口](reports/krlm_audit_report.md)
- [25图暴露/三源重叠/ILPC-small](reports/dataset_exposure_audit.md)
- [缓存契约与真实表示来源](reports/cache_contract.md)
- [七类测试与覆盖统计](reports/phase0_test_report.md)
- [结论与Phase 1前置条件](reports/phase0_summary.md)

## 产物和运行隔离

`src/`：cache_exporter.py / cache_validator.py（只读校验）、cache_inputs.py（CSR到路径/树输入）、text_vocab.py、path_tree_encoder.py、hybrid_memory.py（Mode A/B）、krlm_adapter.py（真实关键字Hook及明确标记Mock attention）、margin_fusion.py。

`tests/` 为请求中的7个文件，合计45个子项。随机模型/数据仅在 pytest 临时目录，不写入真实cache_krlm。`configs/phase0.json` 固定本轮边界；所有维度从配置/manifest读取，不学习图谱ID查表。

`results/real_cache_index.json` 指向当前有效的4图×4查询导出；`cache_krlm/<graph>/<fingerprint>/` 包含manifest、NPZ、JSONL和真实文本词典。旧成功指纹保留，不能按目录字母序猜测最新缓存。

`results/phase0_real_20261125_05/` 为最终真实导出证明；01/02/03为失败现场，04为初次成功资产，均保留。最终子图实体/关系表示均为64维。`results/phase0_tests_20261125_02/` 为最终45项测试报告；初始池化轴错误日志也保留。

`results/real_cache_diagnostics.json` 包含16条导出样本及旧200条Pilot的只读覆盖统计（后者没有重新跑模型）；`exposure_20261125/exposure.json` 包含25图+三源+补充外部图的逐文件哈希和逐split重叠率。新增下载的66个小型三元组文件仅放本目录 raw_snapshot，没有覆盖旧数据。

`results/final_integrity.json` 核验旧P2源码、官方KRLM工作树、冻结权重与当前导出代码；`ARTIFACT_MANIFEST.json` 为本轮可交付文件清单。

## 复核命令（PowerShell，仓库根目录）

```powershell
python experiments/motif_pcst_krlm_s3/scripts/audit_exposure.py
python experiments/motif_pcst_krlm_s3/scripts/diagnose_real_cache.py
python -m pytest experiments/motif_pcst_krlm_s3/tests -q -s
```

CPU检查复用本机 `E:/Python/Python39/python.exe`，torch=2.8.0+cu128，但测试不使用CUDA。真实MOTIF导出复用WSL既有Python3.9/torch2.1.0+cu118，不升级共享环境：

```powershell
$phaseCommit = git rev-parse HEAD
wsl -d Ubuntu-24.04 -- bash '/mnt/d/codex/图谱关联挖掘/experiments/motif_pcst_krlm_s3/scripts/run_frozen_export.sh' --run-id YOUR_NEW_UNIQUE_RUN_ID --queries-per-graph 4 --code-commit $phaseCommit
```

run-id必须为全新目录。导出只接受每图1–6条固定Pilot前缀，不进行25图全量模型评测。每次复核要使用来源匹配的预期manifest，检查点/观察图/版本/embedding_source或工作代码改变都会生成新指纹，不能改旧manifest强行复用。

## 进度窗口

```powershell
powershell.exe -NoProfile -STA -ExecutionPolicy Bypass -File 'D:\codex\图谱关联挖掘\experiments\motif_pcst_krlm_s3\scripts\watch_progress.ps1'
```

独立窗口读取 results/progress.json，显示阶段、已完成量、百分比和按实际吞吐估计的北京时间ETA。模型加载/首次编译阶段ETA可能变化；不能将估计当作承诺。窗口可最小化，关闭不终止后台任务；最终No-Go表示科学协议未获放行，不表示后台仍在等待训练。当前已完成，未启动任何7B/8B训练、权重下载或外部LLM API。

## 重要边界

Mode B的零初始化保证Step-0向量/同路径attention等价，以及训练后无证据槽位向量恒等；不保证其他槽位改变后的最终排名或MRR不降。Mode A将实体槽截短，正式实验必须报告候选召回损失。

Grounded-PCST-v2最多关注16个候选，core=12，其余最多4个来自13–30名；不是只覆盖前16名、更不是覆盖全部50名。证据mask逐个根据真实paths生成。

默认官方attention不支持记忆padding mask，且checkpoint分支漏传记忆；本地Hook会明确拒绝这些不支持组合。Mode A的padding已在Mock联合attention验证，尚未声称官方7B实现已支持。真实LLM适配、训练和显存验证留待后续独立任务。
