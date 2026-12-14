# 中文检索实验

本目录含 10 个 Python 包。KAG、中文记忆、RC1–RC8 按原始实验包拆分，原包内自动生成的策略模块也已保留。代码保留宿主校验，使用 `v2.4.7`。主线和 Code 使用另一套环境。

## 安装

在 Python 源码根目录用 Bash 执行。脚本从清单及随附的差异文件恢复原版宿主，核对 163 个输入文件的 SHA-256。目标目录应为空。

```bash
python3 scripts/restore_baseline.py ../moyuan-rc8-host
python3 -m venv .venv-rc8
source .venv-rc8/bin/activate
python -m pip install ../moyuan-rc8-host ./extensions/retrieval/moyuan-*/
python scripts/smoke_rc8.py
```

测试会导入各层模块，检验置信度和分差对补读的影响、前十边界候选过滤，以及缺少策略时的处理。测试不加载模型。

## 模型实验

[原始使用说明](ORIGINAL.md)描述 `personal_timeline` 配置，其中的路径对应早期 Windows 实验机。实际推理还需要本地 Qwen3-Embedding-0.6B、Qwen3-Reranker-0.6B、推理依赖和外部专家策略。将 `policy_path` 指向对应的 `frozen-policy.json`，按实际部署填写两个模型路径与设备。

原实验策略文件大小为 147,216,738 字节，SHA-256 为 `cf54148c87ec84897041d6de127d00bf9607456f3f529b6d585c714873026c8b`。它与模型权重、封存语料均独立于源码。路由器内置的 Python 策略模块随 Git 提交。

[评测脚本](../../experiments/retrieval)保留各轮的输入约定和轮次。运行前检查数据、输出目录、API 配置和清理逻辑。此快照未执行真实模型盲测。
