# 云端 RTX 4090 代码快照

2026-12-11 从云端 `/root/krlm_4090_workspace` 读取的源码、配置和既有说明文档。云端目录没有 Git 元数据，因此按原目录结构独立归档，保留仓库主分支现有代码和说明；不把云端较旧 README 覆盖到仓库根目录。

## 目录

- `code/motif_research/`：研究主代码与实验，包括 Stage-2A 的 `export_stage2a_cache.py`、`train_krlm_real_label.py`，PCST/KRLM 模块和测试。
- `code/motif_upstream/`：云端实际使用的 MOTIF 上游源码。
- `code/stage7_runtime/`：阶段七运行实现及其 MOTIF 算子源码。
- `code/third_party_KRLM/`：云端已有 KRLM 接口和算子源码。
- `meta/`：环境激活、依赖说明和核验脚本。
- `SOURCE_SNAPSHOT.json`：逐源文件 SHA256、大小和采集范围。
- `VALIDATION.json`：本次源码/暂存内容检查结果。

## 外部资产和运行边界

模型权重（包括小型 adapter/PT）、LLM 分片、数据集、结构/文本缓存、逐查询实验数据、日志、编译产物及压缩包均未提交。对应目录与常见二进制后缀已加入本目录 `.gitignore`；文件超过 2 MiB 也不会被本次导入白名单选中。

源码原始字节与服务器一致。部分入口保留 `/root/krlm_4090_workspace`、`/root/autodl-tmp` 或历史外部路径；需要按原布局准备独立资产与环境后运行。本快照不声称仅 clone 仓库即可复现实验。既有文档、协议和冻结清单是原样上下文，可能引用本次未包含的数据或报告，不是本轮新实验验证。

本轮不安装依赖、不启动训练、不改写云端算法。核验包括逐文件 SHA256、Python 语法、Shell 语法、敏感信息模式和 Git 暂存的大文件/二进制扫描；不是完整 4090 训练验收。第三方源码来源及许可继续以各项目原说明为准，未因本次归档取得额外授权。

## 已发现的接口不一致

`code/motif_research/experiments/motif_pcst_krlm_s3/scripts/train_krlm_real_label.py` 请求 `injection_plan(config, 'official_pt')`，但本快照 `src/krlm_official_adapter.py` 的 `injection_plan` 只实现 `official_default`、`every_layer`、`top_half_only`。该入口不能据此认定已可运行，需在后续修复中核对官方 PT 的层间隔与实际加载。此次保留云端原始代码，不据说明文字宣称训练已经成功。
