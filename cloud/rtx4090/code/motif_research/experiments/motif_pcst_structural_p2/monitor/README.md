# 本地自动实验与进度看板

当前采用每图 50 条、共 200 条的小样本方案，完成后自动停止并生成总体预测，不自动扩展全量。前端会展示预测差值与置信区间。预测文件为 `forecast.json`、`forecast_population_estimates.csv` 和 `forecast_paired_differences.csv`；它们清楚标记为样本估计。旧计划和旧结果保留在原运行目录。

双击实验根目录的 `启动实验看板.cmd`，或执行：

```powershell
python monitor/launch.py
```

看板地址：<http://127.0.0.1:8769>。它每 3 秒显示从原子查询文件读取的真实完成数，包含四图进度、最近显存/RSS 采样、当前阶段、动态的本图剩余时间、日志和报告入口。

服务由 Windows 进程提供程序创建独立的 `pythonw.exe` 后台进程，不依赖 Codex 的终端进程。关闭看板或结束 Codex 对话不会停止后台控制器。它校验 WSL 进程的 PID、命令行和工作目录，优先接管正在运行的同一实验，避免重复 GPU 工作者。既有主干、检索规则、固定配置和已完成查询保持原有指纹。

首次执行自动完成协议测试、四图各 20 查询冒烟，再进入全量。已存在同一配置的冒烟门控时，恢复阶段直接执行 `p2f.run --full`，复用逐查询检查点。进程意外退出后最多自动恢复 3 次；显存/RSS 上限、冻结校验、排名或泄漏等失败会停止自动重试并显示错误。机器关机后需再次双击入口；页面的“启动 / 继续实验”可恢复已保存查询。

全部 2146 条查询和报告生成后停止实验自动执行，保留看板与结果入口。自动统计、2000 次配对 Bootstrap 及 PCST 决策仍由冻结实验自己的 `p2f.run` 完成。服务只在 `127.0.0.1` 上监听。

后台控制器的生命周期日志在 `results/controller/events.jsonl`，服务状态在 `results/controller/service.json`；新后台工作者的标准输出完整写入 `results/logs/background_*.log`，历史日志不删除。前端入口位于 `monitor/static/`。

验证：`python -m unittest discover -s monitor -p test_service.py -v`。这些测试验证进程识别、恢复条件、冻结错误停止、真实查询计数、跨来源请求拒绝和下载目录边界，不改变实验数值代码。

2026-11-23 已验证真实后台交接：原进程保存的 166 条查询逐文件 SHA256 完全不变，控制器自动启动新 WSL 工作者并继续新增查询；实验运行标识保持 `6e8d92519a98c953fecd224fb39346e1f6dd5bc960b993ed916127e870bdafad`。证据保存在 `results/controller/background_migration.json`。
