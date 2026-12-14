# 墨渊 2.3.0：真实中文记忆检索结果

封存测试达到预先约定的混合检索改进门槛。

349 个留出问题来自 12 个完整聊天群；训练 / 调参 / 测试为 795 / 209 / 349，群间不重叠。语料共 80,299 条匿名中文群聊消息。

| 方法 | nDCG@10 | Recall@10 | MRR@10 | Hit@10 |
|---|---:|---:|---:|---:|
| 同模型 BM25 + 向量混合检索 | 0.2863 | 0.4113 | 0.2748 | 0.5415 |
| 同混合检索 + 同 Qwen3 重排 | 0.3458 | 0.4665 | 0.3439 | 0.6246 |
| 上下文召回 + 上下文重排 | 0.3243 | 0.4644 | 0.3149 | 0.6246 |
| 墨渊训练路由 | 0.3528 | 0.4786 | 0.3492 | 0.6418 |

路由相对混合检索：nDCG@10 绝对变化 +0.0664，相对变化 +23.2%；按聊天群 bootstrap 的 95% 区间 [+0.0397, +0.0913]。
路由相对固定同模型重排：绝对变化 +0.0070，95% 区间 [-0.0120, +0.0242]。区间跨 0，不能认定路由稳定优于固定重排。
测试路由分布：`{"rerank": 281, "context": 68}`。每次选定路线最多重排 32 个候选；并非同时运行三个重排器。
诊断用 Recall@64：普通候选池 0.6511，上下文候选池 0.6599。这不是最终前 10 条的召回率。

## 成本与可用性

真实模型为 Qwen3-Embedding-0.6B（1024 维）和 Qwen3-Reranker-0.6B；固定 revision 和官方权重 SHA256 均已校验。硬件为 NVIDIA GeForce RTX 5070 Ti Laptop GPU。

| 方法 | 查询延迟中位数 | P95 | 平均重排对数 |
|---|---:|---:|---:|
| 同模型 BM25 + 向量混合检索 | 0.057 秒 | 0.073 秒 | 0.0 |
| 同混合检索 + 同 Qwen3 重排 | 0.396 秒 | 0.708 秒 | 32.0 |
| 上下文召回 + 上下文重排 | 0.830 秒 | 0.969 秒 | 32.0 |
| 墨渊训练路由 | 0.499 秒 | 0.922 秒 | 32.0 |

延迟来自 24 个按固定哈希选择的留出问题，允许历史规模 87–2805 条。包含实际查询编码、BM25、融合和所选重排，不包含冷模型加载与文档索引建立；没有复用查询向量缓存。不能拿两条演示记忆的延迟代表真实语料。
本轮 CUDA 最大已分配张量显存 2.45 GiB（不等于整机显卡占用或最低硬件要求）。

## 接入与边界

- `examples/moyuan.learned.json` 可启用本地真实向量与固定重排；不自动加载语料训练策略。
- `examples/moyuan.learned-evaluation.json` 显式启用本轮冻结路由；修改本机模型和策略路径后使用。策略是非商业语料实验产物，见 benchmarks/LEARNED_POLICY_NOTICE.md。
- 真实安装 wheel 的服务测试已检查召回、身份隔离、遗忘、其他用户记忆保留和关闭模型。合成冒烟用例只验证接线，不混入质量分数。
- 实测指标衡量“检索到标签引用的消息编号”，不是官方生成答案分数，不是第三方双盲，也不等于对私人聊天或事实整理质量的保证。
- 查询和标签包含人工编写或标注流程；公开预训练污染无法排除；测试只有 12 个群。
- 服务的上下文来自授权当前记忆，评测来自原始群聊。生产服务另有前 8 条、相关度、权重和 token 预算限制，不能将离线 Recall@10 当作完整服务召回率。
- 原始语料中两个群共三个重复编号按编号合并全部不同正文；训练期间发现后修正，未打开测试标签、未更改划分或删掉测试问题。
- 未改动线上 Hermes 或用户历史记忆库；原 2.2.1 源码包和 wheel 保持不变。

## 可复核证据

- `benchmarks/real_memory_test.json`：测试指标、分层结果、区间和预测/策略/源码哈希。
- `benchmarks/real_memory_protocol.json`：语料与划分指纹、预注册门槛和排除原因；不包含原文和问题。
- `benchmarks/frozen_memory_policy.json`：测试前冻结的路由权重、模型版本、调参结果和源码指纹。
- `benchmarks/real_memory_latency.json`、`benchmarks/real_memory_wheel_smoke.json`：实际模型运行证据。
- 本机完整逐题预测、封存划分、原始数据位于 `D:/moyuan-next-20261116/runs` 与 `data`，不打入源代码包。
- 全量回归与安装验证见根目录 `VERIFICATION.md`、`wheel-smoke.json`、`package-validation.json`。

来源：[腾讯 GroupAssistBench](https://huggingface.co/datasets/tencent/GroupAssistBench)、[官方仓库](https://github.com/Tencent/GroupAssistBench)、[Qwen3 Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)、[Qwen3 Reranker](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)。
