# 公开路线图

当前版本优先保证证据链、身份隔离、离线降级和可回退部署。AIHub 已提供标准库实现的 OpenAI-compatible 多端点路由和 MemoryAgent 外壳；下面的集成按“可选、可审计、可替换”推进：

MAM-RAG 的自适应控制器已经提供最小可用实现：它按问题复杂度在 Hybrid、Graph、层级摘要、迭代检索之间选择，并把预算、验证和停止原因写入 trace。

GraphRAG/RAPTOR 真实接入层已经提供：`GraphRAGBackend` 支持官方 CLI/HTTP，`RaptorBackend` 支持 `RetrievalAugmentation` 对象、树文件和 HTTP；两者都保留显式 availability 与离线回退边界。

ColBERT 真实接入层已经提供：`ColBERTBackend` 执行 token-level MaxSim，`ColBERTSearcherBackend` 接官方 `colbert-ai` 已建索引，`ColBERTServiceBackend` 接本地或 HTTPS 服务；离线 hashing encoder 只用于连通性和回归。

端到端质量基准位于 `examples/mam_rag_benchmark.py`，同时报告参考后端、外部运行时可用性、路由 trace 和 Recall@k/MRR/nDCG，避免把无模型回退结果当成 learned 模型效果。

1. **模型路由**：通过统一的 OpenAI-compatible/Hugging Face adapter 接入本地或远程模型，保存 provider、model、revision 和耗时元数据。
2. **检索增强**：保留词面召回作为零依赖基线；可选接入 sentence-transformers、BGE/E5 embedding、混合检索和 cross-encoder 重排。
3. **工具调用**：为搜索、文件和日程工具定义最小权限 manifest，工具结果带来源和过期时间后再进入记忆。
4. **评测**：增加 recall@k、事实版本正确率、跨 scope 泄露测试、延迟/成本与删除后不可召回测试。
5. **多模态**：图片、音频和文档只保存摘要及哈希，原始数据保留在宿主控制的存储中；默认不上传第三方服务。

所有新适配器都应有无网络测试、失败降级路径和许可证说明；核心安装不应因为可选模型不可用而失败。
