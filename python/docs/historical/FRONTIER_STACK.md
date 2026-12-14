# 前沿技术集成清单

墨渊采用“稳定核心 + 可替换适配器”的路线。核心只负责证据链、身份隔离、事实版本、遗忘和可回退的 SQLite 队列；模型、向量库和编排器都在边缘层按需启用。

## 已落地

| 层 | 实现 | 作用 |
|---|---|---|
| 记忆 | revision/provenance/ACL/forget | 防止模型推断覆盖人类证据，支持删除和重放保护 |
| 检索 | 本地词面、HybridRAG、ANN/f32/f16/i8 | 从离线基线逐步升级到密集向量、关键词、重排 |
| 模型 | `AIHub` OpenAI-compatible 路由 | vLLM、Ollama、Hugging Face、其他兼容服务的优先级和故障切换 |
| 检索控制 | `AdaptiveRetrievalController` / MAM-RAG | 按问题复杂度选择 Hybrid、Graph、层级摘要、迭代和验证路径 |
| GraphRAG | `GraphRAGBackend` | 官方 `graphrag query` CLI、HTTP 网关或明确标注的本地实体图 |
| RAPTOR | `RaptorBackend` | `RetrievalAugmentation` 对象、树文件、HTTP 服务或本地多层摘要树 |
| ColBERT | `ColBERTBackend` / `ColBERTSearcherBackend` / `ColBERTServiceBackend` | token-level MaxSim、官方 `colbert-ai` Searcher、`colbert-serve` HTTP；确定性 hashing 仅用于离线连通性 |
| 向量 | SiliconFlow、Ollama、Hugging Face Inference embedding | 可选远程/本地 embedding，默认不联网 |
| 工具 | MCP `memory.recall/status` | 身份绑定的只读工具；写入/删除需宿主显式授权 |
| 发布 | GitHub CI、HF 文档、`.env.example` | 可复现测试和公开发布边界 |

## 推荐组合

- 多语言检索：`BAAI/bge-m3`（MIT，1024 维，多语言 dense+sparse+ColBERT）+ `BAAI/bge-reranker-v2-m3`（Apache-2.0）。阈值必须用自己的语料校准。
- 本地生成：vLLM/SGLang + Qwen 系列；按显存选择量化和上下文长度。模型许可证独立于本项目代码许可证。
- 多模态：Gemma 3 或 Qwen3-VL 通过 `vision` capability 接入；图片/音频原文由宿主存储，墨渊只保存摘要和哈希。
- 编排：需要 durable execution 或 human-in-the-loop 时可在外层接 LangGraph/smolagents；不要把它们设为核心依赖。
- 评测：用 MemoryAgentBench 思路覆盖准确召回、test-time learning、long-range understanding、selective forgetting；保留本地 JSONL traces，避免上传真实对话。

## 模型许可矩阵

代码许可证不自动覆盖模型许可证。发布时只提供模型 ID、revision 和下载/服务说明，不把权重提交到 GitHub。

| 模型/组件 | 用途 | 发布时需检查 |
|---|---|---|
| BAAI/bge-m3 | embedding | MIT 模型卡、revision |
| BAAI/bge-reranker-v2-m3 | cross-encoder rerank | Apache-2.0 模型卡、revision |
| Qwen3-Coder | 工具/代码生成 | Apache-2.0 模型卡与服务硬件 |
| Gemma 3 | vision/text | Google `gemma` license 与 gated 使用条款 |
| Qwen3-VL | 多模态 | 模型卡、地区/用途和算力要求 |

## 安全边界

长期记忆会受到 memory poisoning 和 prompt injection 影响。`MemoryService` 继续把模型建议放在 review 队列；MCP 工具从宿主锁定 scope/author，不接受模型传入的身份；`forget` 和外部工具写入默认关闭。任何新适配器都必须保留：原文证据、失败降级、ACL 二次校验、删除后的不可召回测试和无网络单元测试。

## 参考

- [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers/index)
- [vLLM OpenAI-compatible server](https://github.com/vllm-project/vllm/blob/main/docs/serving/online_serving/openai_compatible_server.md)
- [FastEmbed](https://github.com/qdrant/fastembed)
- [MemoryAgentBench](https://arxiv.org/abs/2507.05257)
- [MemoryOS](https://arxiv.org/abs/2506.06326)
- [Zep temporal knowledge graph](https://arxiv.org/abs/2501.13956)
- [From Untrusted Input to Trusted Memory](https://arxiv.org/abs/2606.04329)
