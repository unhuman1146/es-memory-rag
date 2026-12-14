# MAM-RAG：Moyuan Adaptive Memory RAG

MAM-RAG 不是把几个框架串成一条固定流水线，而是增加一个有预算的检索控制器：根据问题复杂度选择最小的检索路径，证据不足时才升级到更昂贵的路径。

```text
query
  ↓
complexity router
  ├─ simple      → hybrid/local
  ├─ graph       → graph → hybrid
  ├─ long/global → hierarchical → hybrid
  ├─ exact/term  → colbert → hybrid
  └─ multi-hop   → iterative → hybrid → local
  ↓
evidence fusion + ACL/revision check
  ↓
verifier
  ├─ sufficient → answer with provenance
  └─ weak        → bounded retry or explicit uncertainty
```

每个 backend 只需要实现 `search(query, limit)`；GraphRAG、RAPTOR、ColBERT、Self-RAG/CRAG 或自建服务都可以作为插件接入；核心不绑定任何大型框架。`AdaptiveRetrievalController` 的置信度只用于路由，不代表事实真实性。最终输出仍必须经过墨渊已有的 scope/author ACL、revision 和敏感记忆门控。

2.2.1 的 [AdaptiveMemoryAdapter](ADAPTIVE_MEMORY.md) 已把这条路径接入 `MemoryService`。控制器自身是通用编排器；记忆服务桥接会在 verifier、refiner、reranker 之前还原并核验当前权威正文，最终输出前再次检查。陌生 ID、旧 revision、其他 owner、禁区和无出处的生成摘要均不能成为记忆事实。

首轮路由失败时在剩余轮数内回退到 hybrid，再到独立 local；证据不足时才请求 iterative。所有阶段共享 max_rounds、max_candidates、max_evidence_chars。超长正文整条跳过，空证据无法 verified，NaN/Inf/字符串置信度或非布尔标志产生 verification-error；未配置验证器却要求验证时显式返回 verification-unavailable。置信度不足会继续有限轮次并返回 insufficient-confidence，而不是当作验证成功。trace 记录实际调用后端，plan 保留最初路由意图。

```python
from moyuan.adaptive_retrieval import AdaptiveRetrievalController, FunctionBackend

rag = AdaptiveRetrievalController({
    "hybrid": FunctionBackend(my_hybrid_search, name="hybrid"),
    "graph": FunctionBackend(my_graph_search, name="graph"),
    "hierarchical": FunctionBackend(my_tree_search, name="hierarchical"),
})
answer = rag.retrieve("A 和 B 为什么有关？")
```

推荐逐步接入：先把现有 HybridRAG 接成 `hybrid`，再接实体/时间线图，最后加层级摘要和 verifier。这样简单请求保持原有延迟，复杂请求才付出额外模型调用成本。每个部署都应记录 route、候选数、置信度、耗时和停止原因，用于后续校准。
