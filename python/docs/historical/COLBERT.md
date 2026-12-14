# ColBERT late-interaction 后端

墨渊现在支持三种 ColBERT 接入方式：

1. `ColBERTBackend`：使用任意 token encoder，在本地执行 token-level MaxSim；`HashingTokenEncoder` 只用于离线演示和测试。
2. `TransformersColBERTEncoder`：懒加载 `colbert-ai` 官方模型与 Checkpoint 编码方法，包含训练好的线性投影、查询/文档独立预处理与归一化。
3. `ColBERTSearcherBackend` / `ColBERTServiceBackend`：分别接官方 `colbert-ai` `Searcher` 已建索引和本地/HTTPS `colbert-serve` HTTP 服务。

## 离线演示

```python
from moyuan import ColBERTBackend, HashingTokenEncoder

backend = ColBERTBackend(HashingTokenEncoder(dim=64), [
    {"id": "a", "text": "GraphRAG builds an entity graph"},
    {"id": "b", "text": "RAPTOR builds a summary tree"},
])
print(backend.search("entity graph", limit=2))
```

Hashing encoder 只验证 late-interaction 的数据流和 MaxSim 排序，不能替代训练后的 ColBERT 质量评测。

## 真实 ColBERT checkpoint

```bash
python -m pip install -e ".[colbert]"
```

```python
from moyuan import ColBERTBackend, TransformersColBERTEncoder

encoder = TransformersColBERTEncoder("colbert-ir/colbertv2.0", device="cpu")
backend = ColBERTBackend(encoder)
backend.upsert("doc-1", "A document to index")
print(backend.search("document", limit=5))
```

也可以传本地 Hugging Face 格式的 ColBERT checkpoint 目录。默认 CPU，需要 GPU 时显式设置 `device="cuda"`；模型权重与设备环境由部署方提供。缺少 `torch` / `transformers` / `colbert-ai` 时返回明确错误。

2.2.1 修复了旧版本仅使用通用 BERT hidden states 的错误：现在通过官方 `HF_ColBERT` 加载训练后的 `linear.weight`，colbertv2.0 输出每 token 128 维，加载时缺少投影权重会失败。`encode_queries()` 使用官方 `queryFromText()`，保留 `[Q]` 标记与 `[MASK]` 查询扩展；`encode_documents()` 使用官方 `docFromText()`，保留 `[D]` 标记并移除 padding 和配置要求屏蔽的标点。`ColBERTBackend` 已分别调用这两条路径，`encode()` 是文档编码的兼容别名。

`max_length` 控制文档长度（默认 512），`query_max_length` 默认 32，`batch_size` 默认 32。使用其他 checkpoint 时应按模型训练配置设置。不能再通过旧的 `model` / `tokenizer` 参数注入通用 Transformer；已有官方 Checkpoint 可以通过 `checkpoint=` 注入。自定义远程模型代码仍需 `trust_remote_code=True` 显式开启。

编码初始化基于 `colbert-ai 0.2.22` 的官方 Checkpoint 子类，仅省去编码不使用的 C++ 评分内核加载；官方 query/doc 及 tokenization 方法不变，已在 Windows CPU 实测。此兼容路径不修改安装目录或进程全局类。内存后端采用纯 Python **平均 MaxSim**，官方 Searcher 使用求和分数，二者分值尺度不同；大语料应使用正式索引后端。

## 官方 Searcher 或 HTTP 服务

官方 `colbert-ai` 后端必须传入已有 index，缺少 index 会在构造时失败：

```python
from moyuan import ColBERTSearcherBackend

backend = ColBERTSearcherBackend(
    index="/srv/colbert/indexes/wiki",
    collection="/srv/colbert/collection.tsv",
)
```

官方 `(pids, ranks, scores)` 返回值中的 PID 只作为标识。适配器从显式传入的 collection 或 `searcher.collection` 取回原文；缺少原文时抛出 `ColBERTError`，不会把 PID 字符串当证据。collection 必须对应建索引时的 PID 映射。也支持注入现成 Searcher。官方 0.2.22 在命中数少于 k 时仍返回 k 个 rank，适配器已兼容这种返回值。

Searcher 的索引和原生评分依赖由部署方负责；编码可在 Windows CPU 无 C++ 环境运行，并不表示官方磁盘索引的所有原生扩展在该环境已经可用。

本地 HTTP 服务使用 loopback HTTP，远程服务必须使用 HTTPS：

```python
from moyuan import ColBERTServiceBackend

backend = ColBERTServiceBackend("http://127.0.0.1:8080", path="/search")
```

官方 `colbert-serve` 示例使用 `GET /api/search?query=...&k=...`，可以直接这样接：

```python
backend = ColBERTServiceBackend("http://127.0.0.1:8893", path="/api/search", method="GET")
```

HTTP 支持官方 `{"query": "...", "topk": [...]}`，以及列表或 `results` / `hits` / `data` 包装。空命中列表合法；未知响应结构、缺少正文、非有限分数会明确报错。rank/prob 和 owner/scope/revision 等来源字段会保留到 metadata，同一来源字段冲突时拒绝结果。

两个后端都实现 `search(query, limit=10)`，可以直接交给 `AdaptiveRetrievalController` 的 `colbert` 或 `hybrid` 路径。

真实 `colbert-ir/colbertv2.0` checkpoint、官方 Indexer/Searcher、CPU fallback 和对比基准记录见 [`REAL_FRONTIER_BENCHMARK.md`](REAL_FRONTIER_BENCHMARK.md)。

2.2.1 修复实证见 [`colbert_repair_evidence.json`](../benchmarks/colbert_repair_evidence.json)：128 维投影与原权重逐元素一致、Q/D 标记、标点屏蔽、真实 Searcher 的正文回填、Controller 及 loopback HTTP topk 均验证通过。该索引验证在独立进程使用明确记录的 PyTorch CPU 内核替代，保留两阶段 centroid 过滤；它是接线冒烟测试，不构成原生内核性能或检索质量结论。

运行模型回归时设置 `MOYUAN_COLBERT_TEST_CHECKPOINT` 为本地模型目录，再执行 `python -m unittest discover -s tests -p test_colbert.py -v`；未设置时真实模型项明确跳过，其他测试仍运行。
