# 冻结 MOTIF B2+D*：Fidelity 与 PCST / Direct-Path 决胜

当前默认已切换为小样本模式：`configs/pilot.json` 固定每图 50 条、总计 200 条，完成后停止并给出带 Bootstrap 置信区间的总体趋势预估，不自动启动 2146 条全量。旧运行完整保留。只复用数值源码、依赖、配置和全图 logits 校验一致的历史查询，并为每条复用记录保存来源 SHA256。实测样本与总体预测分开列报；预测不代表已完成全量验证。

独立工作树：`D:\codex\图谱关联挖掘`；分支 `experiment/p2-fidelity-direct-path`。
基于仓库当前提交复用已验证的 V2.1 冻结推理器；P1 检索源文件与结果只读，基准提交为 `180f77feccfea1f7dfc26a86cb2162073444df55`。

## 运行

推荐双击 `启动实验看板.cmd`。本地前端 <http://127.0.0.1:8769> 显示真实进度，独立后台控制器负责继续运行和检查点恢复，详情见 [monitor/README.md](monitor/README.md)。

Windows：`python experiments/motif_pcst_structural_p2/scripts/run_all.py`。入口先运行协议测试，再跑两阶段共同的四图各 20 查询冒烟；只有相同代码、配置、依赖哈希的冒烟全部通过才立即进入全量。

WSL：

```bash
bash scripts/run.sh -m unittest discover -s tests -v
bash scripts/run.sh -m p2f.run --smoke
bash scripts/run.sh -m p2f.run --full
```

四图全量为 1000 / 746 / 200 / 200 查询，来自 P1 原始缓存；各原始事实的正反方向一起固定采样。主配置在 `configs/fixed.json`，不读取目标验证集做选参。GPU 为 CUDA RTX 3060 Laptop，沿用 `/mnt/d/ultra-phase1-env/env`。默认只读外部资产仓库路径为 `/mnt/d/motif-phase4-work/motif-pcst-api-poc-20261117-codex/motif-research`，可通过 `MOTIF_LEGACY_REPO` 覆盖。

## 结构

- `p2f/grounding.py`：原生 MOTIF 角色、全图真实 B2 gate、目标图排他度、三跳简单路径、分差竞争池。
- `p2f/retrieval.py`：历史 P1 重放、无保底 Grounded-PCST、完整路径效用贪心、机制消融。
- `p2f/evaluate.py`：全实体 Filtered 排名、固定全图 D* 充分性与必要性、局部匹配对照、单列 OOD 压力测试。
- `p2f/audit.py`：P1 输入哈希、外围边占比、T0–T4、tau=1 的四聚合诊断。
- `p2f/report.py`：事实簇配对 2000 次 Bootstrap、四图等权宏平均、完整表和存废门。
- `results/<hash>/{smoke,full}/<dataset>/queries/`：原子落盘的逐查询原始 JSON。

三跳接地采用 TFH 内部 + HFH 首端 + TFT 尾端三个等权分量；二跳主闭合角色为 HFT(r1,q,r2)。原生 B2 排他度通道使用 `sigmoid(z_excl)`。缺失模体先验为 0，保存缺失计数；假设闭合边从不插入任何事实图。完整路径效用对边有互补性，本实现不声称边集合次模近似保证。

B2 原生乘法门值先做与 P1 相同的有界映射 `sigmoid(log(gate))`，再对六层平均；主配置与排他度各占 0.5。该映射固定，无目标图调参。Top-10 一致性在标准 Filtered 实体空间中计算，Spearman 使用两份 Top-10 的并集与真实分数并列秩。常量向量无法定义 Spearman 时，秩完全相同记 1，否则记 0。Local-Rand 单独计量匹配采样耗时；两种决胜方法的耗时均包含共享局部图与接地计算。

预算按原始有向观察事实去重，逆向消息成对保留/删除。Direct-Path 只用正接地边补齐；实际不足 32 时诚实记录。PCST 根连通截断后也记录实际边数。报告同时列实际边数与满预算率，不能将预算上限等同实际边数。

RSS 与 CUDA 分配/保留峰值、设备总使用量均记录并按十进制 4 GB / 5.5 GB 上限断言。禁止稠密实体邻接张量。代码和配置改变会产生新运行目录；失败保留在 `results/errors/`。`results/status.json` 和 `results/latest.json` 提供当前状态与产物入口。运行互斥锁防止并发 GPU 工作者。

所有主表使用同一完整实体词表、冻结关系表示、全图度数缩放和均值锚点。压力测试仅更改指定口径并在 finally 中恢复全部状态，不进入主表。配对比较以事实为重采样单元，恢复率每次重算分母。

实体反事实传播保持历史批次的全部查询投影、方向、顺序与目标行位置，对整批使用当前查询自己的事实掩码，只读取目标行的输出。该规则统一用于四图。这样避免原生 float32 批次分组改变近并列分数，确保无裁剪图的 logits 与基线逐位相同。其他批次查询仅提供固定张量形状，任何目标答案与 alltrue 都不传入模型。独立诊断入口为 `diagnostics/diagnose_batch.py`，输出保存在 `results/batch_diagnosis/`。
