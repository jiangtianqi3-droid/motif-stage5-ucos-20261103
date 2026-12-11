# 本地仓库、资产与环境核验

日期：2026-11-25。真实工作区：`D:\codex\图谱关联挖掘`。
分支 `experiment/krlm-phase0-hybrid-memory`；基线/当前 HEAD `1c8973a5a79a36ef6e2eb199d340f8f24fde5643`。远端 `origin	https://github.com/jiangtianqi3-droid/motif-stage5-ucos-20261103.git (fetch)`。
当前 worktree 与历史参考 worktree 起点同为 1c8973a；最新 Grounded-PCST-v2 只在当前工作区，尚未提交，绝非旧参考分支里已存在的代码。
开始时仅有 experiments/motif_pcst_structural_p2/ 未跟踪目录；新实验分支从当前 HEAD 建立，原目录完全保留。新增代码与交付也留在工作区，未自动 push/merge。
完整原始 git status/log/worktree 和原代码哈希见 results/preflight_20261125/；结束再次逐文件校验结果见 final_integrity.json。

## 最新上游资产

V2 源码：`D:\codex\图谱关联挖掘\experiments\motif_pcst_structural_p2/p2f/grounded_v2.py`。三项修复均实际存在：pure_b2 仅取冻结 B2 gate 通道，边级 contrast_eta=0，focus_max=16（core=12）。
focus_max 是人数上限，不是最大排名：可选4人从13–30名扫描，少数排名>16候选也可能有真实证据，必须以 paths 为准。
200 条 Pilot：`D:\codex\图谱关联挖掘\experiments\motif_pcst_structural_p2\results\grounded_pcst_v2_pilot`；报告 report_grounded_pcst_v2_pilot.md，query_ids.json 和每查询 JSON 在四个图子目录。
V1 真正 raw 全实体分数、关系表示、D*、历史批次调度和 freeze proof：`D:\codex\图谱关联挖掘\experiments\motif_pcst_structural_p2/results/46bdfabd6296682ce3f0ee11f436f3d4bfc2cb0026111e76aa8f553ebc11ee89/pilot/<graph>/`。
检索配置：`D:\codex\图谱关联挖掘\experiments\motif_pcst_structural_p2/configs/grounded_pcst_v2.json`；配置哈希见 upstream_audit.json。
冻结 B2 文件：`D:\motif-phase4-work\topology-semantic-stage4-20261102\checkpoints\B2_s1024_step1000.pth`，SHA256 `1e85a7e85b57afa14b5b79813bab85c0fd075323b16ac05a5948f200c2aed790`。
D* 配置：`D:\motif-phase4-work/motif-stage7-asymmetric-20261106/entity_frozen.json`，D-Sender、gamma=.75、alpha=.20、anchor=true；全图统计按历史冻结缓冲逐位验证。
可复用反事实保真度：experiments/p2a_evidence_audit_v21/v21/backbone.py 的 FrozenBackbone 与 FactIndex；p2f/evaluate.py 与历史 full_scores_proof.json。只在本轮独立结果目录写新的导出证明。
实体模型 MLP 输入为128维 [最终64维状态,查询64维]，pre-hook 只读获取前64维；包括非 Top-50 的桥接实体。关系缓存 [query relation,R,64] 包含路径上非查询关系。
历史 P1/Stage7 有 1/(60+rank) RRF 缓存；本轮没有把它当 logit 或实体表示。全实体 raw logits 来自 P2 冻结缓存并以历史16实体查询批次重放核对。

## 环境

Windows Python：`E:\Python\Python39\python.exe`；3.9.10 (tags/v3.9.10:f2f3f53, Jan 17 2022, 15:14:21) [MSC v.1929 64 bit (AMD64)]；PyTorch 2.8.0+cu128 / CUDA 12.8；用于 CPU Mock。
WSL Ubuntu-24.04（WSL2）：`/mnt/d/ultra-phase1-env/env/bin/python`；Python 3.9.23 | packaged by conda-forge | (main, Jun  4 2025, 17:57:12) ；PyTorch 2.1.0+cu118 / CUDA 11.8；GPU可用。
设备：NVIDIA GeForce RTX 3060 Laptop GPU，6GB；NumPy 1.26.4 / SciPy 1.13.1；模块探测 {'pytest': False, 'transformers': False, 'peft': False, 'bitsandbytes': False, 'torch_scatter': True, 'torch_geometric': True, 'pcst_fast': False}。
pcst_fast 不在共享解释器普通搜索路径，但既有 P2 launcher 的 dependencies 路径包含原插件；本轮复用已有证据，不安装/重编 PCST。没有升级 PyTorch/CUDA，也没有安装 Transformers/PEFT/bitsandbytes 到共享环境。
实际小样本导出峰值 allocated=297.78 MiB，reserved=408.00 MiB，进程 RSS=1017.01 MiB。
这些是冻结 MOTIF 小批导出的 PyTorch allocator/RSS 实测，不是 KRLM 7B 显存，不包含桌面其他进程的显存。nvidia-smi 全卡使用约1.6–1.8GiB（含其他桌面应用）。
Windows worktree 的 .git 使用 D:/ 路径，WSL Git 无法直接解析；提交号改由 Windows Git 显式传入。错误现场在 real_01 日志，未改写 .git。
