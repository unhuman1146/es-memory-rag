# 墨渊 · Moyuan

![Python 版已停止维护](docs/python-maintenance.svg)

> [!IMPORTANT]
> **Python 版已停止维护，敬请期待 Rust 新版本。**
>
> `2.4.7+ctxreuse.4` 为 Python 终版，保留源码、测试与构建说明。此后不再提供功能更新、错误修复或技术支持。Rust 版尚未在本仓库发布。

**面向智能体的可审计长期记忆系统**　|　Python 3.11+　|　核心版本 `2.4.7+ctxreuse.4`

墨渊将对话写入本地记忆库，按用户和会话范围取回证据，在上下文预算内组装模型请求。宿主可以检查来源、确认实际投递，并追踪遗忘任务。默认演示使用本地存储和检索，无需模型服务或 API 密钥。

[快速验证](#快速验证) · [组件与版本](#组件与版本) · [中文检索](extensions/retrieval/README.md) · [源码核验](docs/verification.md) · [变更记录](CHANGELOG.md)

## 快速验证

在本目录（含 pyproject.toml）执行。以下命令适用于 Linux，建议使用 Python 3.12。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m moyuan demo
```

演示使用临时数据库。输出的 `owner_context` 展示本人可用的记忆，`other_context` 用于核对用户隔离。

## 组件与版本

| 组件 | 路径 | 用途 |
| --- | --- | --- |
| 核心 SDK | [src/moyuan](src/moyuan) | `MemoryService`、SQLite、证据检索、上下文分页与回执 |
| 模型与宿主集成 | [adapters](src/moyuan/adapters) · [integrations](src/moyuan/integrations) | 适配器、Hermes、上下文预算与重排 |
| Code 0.1.1 | [extensions/code](extensions/code) | 从 Git 工作树按需读取代码、解析 Python 依赖、恢复任务 |
| 中文检索与 KAG | [extensions/retrieval](extensions/retrieval) | KAG、中文记忆、路由及 RC1–RC8 的源码与策略模块。使用原版 `2.4.7` |
| 测试和样例 | [tests](tests) · [examples](examples) | 离线回归、配置示例、小型测试数据 |
| 实验归档 | [experiments](experiments) | 开发脚本、训练与评测程序、历史对照 |
| 文档 | [核心参考](src/moyuan/references) · [历史设计](docs/historical) | 接入、存储、权限和技术演进 |

主线使用 `2.4.7+ctxreuse.4`。原始检索扩展会校验版本字符串，使用[独立环境](extensions/retrieval/README.md)保留其行为。RC8 处于实验阶段。仓库没有发布 2.5.0。

## 开发与测试

```bash
python -m pip install -r requirements-test.txt
python tests/run.py
python -m pip install ./extensions/code
python -m unittest discover -s extensions/code/tests
```

完整安装包核验在干净克隆中执行。请使用已启用的 Linux 虚拟环境。原版兼容宿主从随附的 163 项输入清单和 11 份差异文件重建。

```bash
python -m pip install "setuptools>=68" wheel
bash scripts/buildcheck.sh
```

`scripts/verify_import.py` 按终版与扩展的文件清单校验源码。修改运行时代码后，差异会反映在校验结果中。[验证说明](docs/verification.md)列出环境、覆盖范围和当前限制。

## 归档与许可

请阅读[安全说明](SECURITY.md)。核心沿用原包的 [MIT 许可](LICENSE) 和 [NOTICE](NOTICE.md)。外部模型、语料和第三方代码遵循各自条款。
