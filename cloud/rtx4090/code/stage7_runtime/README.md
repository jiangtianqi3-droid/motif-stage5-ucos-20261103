# 新阶段七：非对称实体传播、起点门控与双阶段验证

完整独立目录：`D:/motif-phase4-work/motif-stage7-asymmetric-20261106`。
所有旧阶段数据、代码与检查点只读。训练更新为零；11 个目标图均有历史暴露。

沿用 WSL Python3.9/PyTorch2.1/CUDA11.8/PyG2.4/Triton2.1 环境及 RTX3060 6GB，不安装或升级依赖。

```bash
TASK=/mnt/d/motif-phase4-work/motif-stage7-asymmetric-20261106
bash "$TASK/run.sh" test_operator.py
bash "$TASK/workflow.sh"
```

各步骤为独立进程：init → static → query → synergy（仅三源）→ source-controls → rrf（冻结最终选择）→ formal（11图）→ report。
完整网格与冻结记录独占创建，不覆盖选模。源选择进程不调用目标评测，目标进程先核对冻结代码哈希。
固定源 B=4、目标 B=16，与阶段六一致；失败停止，不自动切换批量以避开数值可比性。
可恢复时以相同命令运行工作流，已有结果须通过配置、模型、数据与排名文件哈希核验；部分 `.rrf.npy` 没有完成记录时重做该评估。

原始排名 `evaluation/<graph>/<method>.npz` 中 triples 为 `(h,t,r)`，ranks 最后一维为尾、头；degree 来自完整观察图增强入度。alpha 为每事实、每方向实际门控值。
`*.rrf.npy` 保存所有候选的 `1/(60+未过滤悲观排名)`，供精确全候选融合；不会把只含真实答案的排名用于伪集成。

MA 表示全观察边均值锚定，不是节点均值。D2/D2-L5 保留历史增强总度、两侧 γ/2；D2-Formula 按新公式使用原始总关联度、两侧 γ。D-Sender 与 D-Asym 用原始总关联度。显式逆边不重复添加。

最终入口为 [report.md](report.md)，所有已生成数值表以 [results/summary.json](results/summary.json) 对应 JSON 同时输出。完成核验见 `results/completion.json`。
