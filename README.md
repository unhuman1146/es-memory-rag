# 墨渊·Agent识海集成系统

[中文](README.md) | **[English](README.en.md)**

![Python 版已停止维护](python/docs/python-maintenance.svg)

> [!IMPORTANT]
> **Python 版已停止维护，敬请期待 Rust 新版本。**
>
> Python 终版 `2.4.7+ctxreuse.5` 的源码、测试和构建脚本已公开，后续不再提供功能更新、错误修复或技术支持。Rust 版尚未在本仓库发布。

[Python 终版源码](python/) · [安装与演示](python/README.md#快速验证) · [测试与已知限制](python/docs/verification.md) · [变更记录](python/CHANGELOG.md)

在仓库根目录使用 Python 3.11 或更高版本运行本地演示，无需 API 密钥。

```bash
python -m pip install ./python
python -m moyuan demo
```

## 旧版 Skill 1.4.1

以下保留原版 Skill 的安装方式和接入说明。上面的 Python SDK 有独立的安装入口。

**英文名：ES-Mind。** ES-Mind 是原 ES-Memory RAG 的新品牌，为 Agent 管理长期记忆、情绪关联与上下文工作集；不宣称意识。`es-memory-rag` 仓库、目录、Skill name、导入、CLI 与服务标识保持兼容。

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![版本](https://img.shields.io/badge/%E7%89%88%E6%9C%AC-1.4.1-blue)](https://github.com/unhuman1146/es-memory-rag/releases)
[![测试](https://img.shields.io/badge/%E6%B5%8B%E8%AF%95-286%20%E9%A1%B9-2ea043)](https://github.com/unhuman1146/es-memory-rag/actions)

**原版 Skill 为 1.4.1 补丁版。** 升级边界、旧向量索引重建与自然遗忘的抽象情绪余韵，见 [升级说明](references/upgrade-1.4.1.md)。

**主打能力：RAG 长期记忆 + 上下文异构换页。** RAG 根据当前话题筛选、重排并主动注入记忆；上下文工作集将近期对话、状态、摘要、记忆和工具结果分区管理，按需换页，避免把整段历史一直累加到模型请求。

仿生记忆结构是工程类比：短期工作区、长期事实记忆、状态台账分工协作；记忆权重会衰减，事实可压缩，低权重记忆进入受控遗忘。仿生情绪记忆分为事件时的情绪快照、随时间变化的情绪负荷、以及有版本记录的后续评价。它们提供可解释的记忆机制，不宣称复现生物大脑。

```text
入站消息 ──> 短期上下文工作集 ──超额/话题切换──> 换出旧页，原文留档
    │                    │
    └──独立记忆整理线──> 长期事实库/RAG ──当前话题检索与重排──> 主动注入主模型
                              └──仓管：衰减、压缩、提醒强化、情绪与遗忘
```

上下文分页器、RAG 适配器和参考记忆引擎均在包内；宿主需接上自己的消息循环、持久化原文、索引、权限和模型接口。复制 Skill 不会自动改变宿主运行架构。α3 的具体接线要求见[工作集规范](references/working-set.md)。

> **给 Agent 用：** 这是一个 Skill 包。把 `es-memory-rag/` 整个目录放进你的 Agent 的 skills 目录即可。
> 各 Agent 的具体路径、三种常见踩坑与验证方法见 **[INSTALL.md](INSTALL.md)**。
> 接入已有记忆系统前请先读 [GUIDE.md](GUIDE.md) 第 0 节——**不适用就明确不做**，
> 别为了用 skill 去重建整个 Agent。

## 它解决什么问题

大多数「让 AI 记得住」的方案把重点放在**存**，这里把重点放在**生命周期**：

- 记忆有**权重、曲线、档案**：随着时间衰减，可按重要性保留细节或压缩成核心事实投影
- 压缩是**有损的**，所以关键约束是「不丢主体、关系方向、否定、时间与来源」——不能把「甲不喜欢 X」压成「甲喜欢 X」
- 状态与叙事**物理分离**：关系台账、未闭合线程、禁区清单、当前任务属于状态层，**永不压缩、永不衰减、永不参与抽签**
- 上下文压缩会把关系降维成信息，所以正确的顺序是**把有损从写入时挪到读取时**：写入时保原文，读取时少给
- 上下文没有缺页中断——模型不知道自己缺了什么，只会自信地编。所以注入必须**声明缺失**：「另有 N 条相关记忆未加载」
- 衰减、抽签、权限、CAS、删除全部由**代码**执行；模型只判断价值与事实等价
- 想要**慢一点遗忘**也有得选：「请你慢一点遗忘我」模式带两档预设（遗忘降速 / 原文永存），
  纯配置、不改默认行为——但记住它改的是**存储层**，不是**检索层**：
  向量库存得下不等于模型看得见，「永远不遗忘」的真实含义是「只要它被召回，它就还在」

## 快速开始

```sh
git clone https://github.com/unhuman1146/es-memory-rag.git
cd es-memory-rag

# 建库（六张业务表 + WAL）
python scripts/memory_engine.py --db demo.db init

# 灌一条事件；同一条再跑一次会被 120 秒传输去重挡掉
python scripts/memory_engine.py --db demo.db event assets/example-event.json

# 夜间维护：默认是预览，--apply 才写
python scripts/memory_engine.py --db demo.db maintain
python scripts/memory_engine.py --db demo.db maintain --apply

# 待同步给 RAG 适配器的事件
python scripts/memory_engine.py --db demo.db outbox

# 「请你慢一点遗忘我」：两档慢遗忘预设（标准档 / 极致档）
python scripts/memory_engine.py presets
python scripts/memory_engine.py --db demo.db --preset 请你慢一点遗忘我 init

# 测试：共 286 项
python scripts/test_memory_engine.py
python scripts/test_context_budget.py
python scripts/test_adapter.py
python scripts/test_chat_path.py
python scripts/test_slow_forget.py
python scripts/test_release.py
python scripts/test_context_pager.py
python scripts/test_patch_141.py
```

需要 Python 3.11+，**零第三方依赖**（仅标准库）。

## 安装

把**整个** `es-memory-rag/` 目录复制进你的 Agent 的 skills 目录（别只复制 `SKILL.md`），
目录名必须与 `SKILL.md` frontmatter 里的 `name:` 完全一致。装完用「问 Agent 它的
description」+「在安装目录跑一次测试」两条方式自证。

各 Agent 的具体路径与验证步骤：**[INSTALL.md](INSTALL.md)**。

## 目录结构

```
es-memory-rag/
├── SKILL.md          行为规范（先读这份）
├── GUIDE.md          施工入口：适用性判据 → 六步施工顺序 → 验收
├── INSTALL.md        各 Agent 安装路径、常见踩坑、验证与升级
├── CHANGELOG.md      版本历史
├── NOTICE.md         第三方声明（本包无第三方代码）
├── references/
│   ├── design.md           规则、公式与状态模型
│   ├── integration.md      RAG / 独立仓管接线契约与验收门槛
│   ├── adapters.md         参考适配器接线（embedding 后端、凭据、阈值标定）
│   ├── slow-forget.md      「请你慢一点遗忘我」两档预设、实测数据与边界
│   ├── emotion.md          情绪三层（L1 快照 / L2 负荷 / L3 评价）
│   ├── state-ledger.md     状态层四件套与失效模式
│   ├── context-budget.md   512K 硬顶 / 256K 软线
│   └── evidence.md         哪些是实测、哪些是默认值
├── scripts/
│   ├── memory_engine.py    参考引擎（SQLite 事务、outbox、抽签、CAS）
│   ├── context_budget.py   上下文组装与预算
│   ├── presets.py          慢遗忘预设注册表与 overlay 深合并
│   ├── demo_live_rag.py    真机验收脚本（需 key，不在 CI）
│   ├── demo_live_injection.py  主动注入真机验收（需 key，不在 CI）
│   ├── demo_slow_forget.py 慢遗忘阈值标定与真机验收（需 key，不在 CI）
│   └── test_*.py           286 项测试
├── adapters/        参考适配器（embedding / 向量库 / rerank / 契约 / 主动注入 / outbox 消费）
└── assets/
    ├── config.example.json
    ├── presets/            慢遗忘预设（slow-forget.json / evergreen.json）
    ├── es-memory-warehouse.service / .timer   systemd 接线模板
    └── example-event.json / example-emotion-event.json
```

## 两条最容易踩的边界

1. **参考引擎不等于 RAG 已接通。** 它不做 embedding、不做 rerank、不调模型；outbox 有记录只代表**待办已写**。
   真实接通需要你自己实现 `RAGAdapter`（`upsert` / `delete` / `search` / `rerank` / `count`），
   远端确认之后才 ack。
2. **缺 reranker 或索引不可用必须显式报 degraded**，不能把「没重排」当成「已重排」。

完整验收门槛见 [GUIDE.md 第 6 节](GUIDE.md)。

## 哪些数字是实测的

[references/evidence.md](references/evidence.md) 明确区分了两类数字，**不要把默认值当结论引用**：

- **历史报告待核实**：旧文的总计 34 次、语义干扰 15/15 与 3×5×5=75 次设计矛盾；额外无关输出不能算严格正确。原始逐次记录缺失，不能据此保证无长上下文衰减或延迟与长度无关，详见 evidence.md。
- **未标定的工程默认值**：六档 λ、60/30 压缩边界、20% 日删除概率、情绪参数

本包共有 286 项离线单测。通过离线测试**不证明**宿主已接通真实 RAG、上下文换页或凌晨调度。要看真机跑通的样子，用
`python scripts/demo_live_rag.py`（检索层）、`python scripts/demo_live_injection.py`
（注入层）或 `python scripts/demo_slow_forget.py`（慢遗忘阈值标定），三者都需要 embedding 凭据与网络，不在 CI。

## 文档地图

| 文件 | 内容 |
|---|---|
| [SKILL.md](SKILL.md) | 行为规范——先读这份 |
| [GUIDE.md](GUIDE.md) | 什么时候做、六步施工顺序、验收门槛 |
| [INSTALL.md](INSTALL.md) | 各 Agent 安装路径、常见踩坑、验证与升级 |
| [references/design.md](references/design.md) | 规则、公式与状态模型 |
| [references/integration.md](references/integration.md) | RAG / 仓管接线契约与门槛 |
| [references/adapters.md](references/adapters.md) | 参考适配器：embedding 后端、凭据、相关性阈值标定 |
| [references/slow-forget.md](references/slow-forget.md) | 「请你慢一点遗忘我」：两档预设、实测数据、真实代价与边界 |
| [references/emotion.md](references/emotion.md) | 情绪三层 L1 快照 / L2 负荷 / L3 评价 |
| [references/state-ledger.md](references/state-ledger.md) | 状态层、禁区清单、失效模式 |
| [references/context-budget.md](references/context-budget.md) | 硬顶 / 软线预算与缓存前缀顺序 |
| [references/evidence.md](references/evidence.md) | 实测数字与工程默认值的分界 |
| [CHANGELOG.md](CHANGELOG.md) | 版本历史 |
| [NOTICE.md](NOTICE.md) | 第三方声明 |

## 许可

MIT，见 [LICENSE](LICENSE)。第三方声明见 [NOTICE.md](NOTICE.md)。

