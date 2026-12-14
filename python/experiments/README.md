# 实验源码索引

| 子目录 | 内容 |
| --- | --- |
| `retrieval/` | 按原实验名称归档 KAG、中文个人记忆及 RC1–RC8 的构建、封存、评测和审计脚本。运行时模块可在 `extensions/retrieval/` 找到 |
| `paging/src/` | 上下文分页、LoCoMo、LongMemEval、RealTalk、对照脚本和补丁。`chat_path.eval-snapshot.py` 为实验环境留存的独立版本 |
| `paging/diagnostics/` | SQLite、I/O、长尾延迟与打包验证工具 |
| `paging/acceptance/` | 原始验收脚本与说明。原成品压缩包中的性能数据另行保管 |
| `validation/` | 案例、来源回溯和对照程序 |
| `reproduction-v242/` | 早期策略复现、训练及评测工具 |

这些文件按研究阶段归档，部分脚本依赖旧版 Windows 盘符、临时目录、独立模型、第三方服务或实验日志。部分脚本会请求 API、下载数据、改写文件或清理缓存。请先在隔离目录核对参数和路径。日常开发与离线回归只需根目录 README 中的命令。

`chat_path.2.4.8-dev.py` 记录早期开发试验。主线版本依据完整分发包和 `src/moyuan/version.py` 确定。

历史打包脚本原先使用的个人工作区路径已改为读取 MOYUAN_RELEASE_ROOT。它们是开发档案，当前终版请用 scripts/buildcheck.sh 核验。
