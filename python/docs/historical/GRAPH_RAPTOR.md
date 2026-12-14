# GraphRAG 与 RAPTOR 真实后端接入

MAM-RAG 通过 `search(query, limit=...)` 统一接入 GraphRAG 和 RAPTOR。适配器不会把离线参考实现冒充成官方引擎：每个实例都有 `availability`，会报告当前是官方 CLI、HTTP 服务、真实 RetrievalAugmentation 对象、树文件，还是 dependency-free 本地模式。

## Microsoft GraphRAG CLI

先在 GraphRAG 工作区完成索引，再显式传入 CLI 和工作区：

```python
from moyuan import GraphRAGBackend

graph = GraphRAGBackend(
    cli_path="graphrag",
    workspace="/srv/graphrag-workspace",
    method="global",  # 或 local
)
print(graph.availability)
rows = graph.search("A 和 B 为什么有关？", limit=5)
```

适配器执行官方命令：

```text
graphrag query "A 和 B 为什么有关？" --root /srv/graphrag-workspace --method global
```

也可以接入部署团队自己的 GraphRAG HTTP 网关；loopback 可以使用 HTTP，远程地址必须使用 HTTPS：

```python
graph = GraphRAGBackend(endpoint="http://127.0.0.1:8000/query", api_key=None)
```

请求 JSON 包含 `query`、`top_k`、`limit` 和 `method`；响应支持 `results`、`data`、`items` 或 `evidence` 列表。

## RAPTOR

如果部署使用 RAPTOR 论文实现或 `RetrievalAugmentation` 对象，直接传入对象即可：

```python
from moyuan import RaptorBackend

raptor = RaptorBackend(engine=retrieval_augmentation)
print(raptor.availability)
rows = raptor.search("这份报告的总体趋势是什么？", limit=5)
```

对象需要提供 `retrieve(query=..., top_k=...)`（适配器也兼容位置参数）。如果服务只暴露 HTTP，loopback 可以使用 HTTP，远程地址必须使用 HTTPS；如果已经导出了节点树，可以使用：

```python
raptor = RaptorBackend(tree_path="/srv/raptor/tree.json")
```

树文件格式可以是 `{"nodes": [{"id", "text" 或 "summary", "level", "children"}]}`。没有官方对象或树文件时，传入文档列表会启用本地多层摘要树；这一路径是可复现的离线算法，用于演示和回退，不代表 RAPTOR 模型已经安装。

## 与 MAM-RAG 组合

```python
from moyuan import AdaptiveRetrievalController, GraphRAGBackend, RaptorBackend

rag = AdaptiveRetrievalController({
    "hybrid": existing_hybrid_backend,
    "graph": GraphRAGBackend(cli_path="graphrag", workspace="./graphrag", method="local"),
    "hierarchical": RaptorBackend(engine=retrieval_augmentation),
})
result = rag.retrieve("总结项目中各模块的关系和演进", require_verification=True)
```

若官方服务不可用，控制器会按自己的预算和回退策略继续走 `hybrid`；部署层应记录 `availability`、`trace`、停止原因和实际调用耗时。

历史官方运行、本次产品适配器验证及各自局限见 [`REAL_FRONTIER_BENCHMARK.md`](REAL_FRONTIER_BENCHMARK.md)。
