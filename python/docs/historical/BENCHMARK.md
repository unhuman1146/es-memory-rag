# MAM-RAG 端到端演示与检索基准

从仓库根目录运行：

```powershell
python examples/mam_rag_benchmark.py --output-dir benchmarks
```

如果已有兼容服务，可以把同一评测切换到真实 HTTP 后端：

```powershell
python examples/mam_rag_benchmark.py --graph-endpoint http://127.0.0.1:8001/query --raptor-endpoint http://127.0.0.1:8002/query --colbert-endpoint http://127.0.0.1:8003/search
```

这些参数会真的发起 HTTP 请求；远程服务只能使用 HTTPS，HTTP 仅允许 loopback。`--colbert-endpoint` 可以传 `/search` 或 `/api/search` 路径，默认按 POST 发送；官方 `colbert-serve` 的 GET 形式请直接使用 `ColBERTServiceBackend(..., path="/api/search", method="GET")`。

脚本读取 `examples/data/mam_rag_benchmark.json`，构建 7 篇中文文档和 6 条带相关文档标注的问题，然后实际调用统一的 `search(query, limit)` 接口。结果写入：

- `benchmarks/mam_rag_results.json`：逐问题排名、路由 trace、延迟、可用性和警告。
- `benchmarks/mam_rag_results.md`：便于审阅的 Recall@k、Precision@k、MRR、nDCG@k 表格。

演示优先使用项目中的真实适配器：`GraphRAGBackend`、`RaptorBackend` 和 `ColBERTBackend`。没有下载模型或运行外部服务时，它们分别使用本地实体图、本地多层树和 `HashingTokenEncoder`；报告会把这些模式标为 reference，并单独记录 learned/external backend 是否可用。参考模式用于回归和端到端连通性，不能替代真实模型 checkpoint 上的效果评测。

需要真实后端时，配置 `GraphRAGBackend(endpoint=...)`、`RaptorBackend(endpoint=.../engine=...)`、`ColBERTServiceBackend(...)` 或 `TransformersColBERTEncoder(...)`，再用同一评测 fixture 重跑，比较相同问题和相同 `k` 下的指标。

真实依赖、模型、索引及历史证据的校正见 [`REAL_FRONTIER_BENCHMARK.md`](REAL_FRONTIER_BENCHMARK.md)。GraphRAG 的历史记录包含本地 Ollama 索引与查询成功；本次没有重跑该模型链路。RAPTOR 新增真实 MiniLM 的标注叶节点 Recall、保存/加载及实际 `RaptorBackend` 产品适配器验证。ColBERT 本次经过实际产品编码器、Searcher 和 HTTP 适配器；历史结果则直接调用经过 CPU 改写的官方类，不能证明产品接线或原生 kernel 等价。

## 重跑真实 RAPTOR 小型基准

在已装好官方 RAPTOR 依赖的隔离环境中运行，路径替换为自己的本地 checkout 与 MiniLM 模型目录：

```powershell
python tools/benchmark_raptor_real.py --raptor-root C:/models/raptor --model-dir C:/models/all-MiniLM-L6-v2 --output benchmarks/raptor_repair_evidence.json
```

脚本要求现有 `model.safetensors`，设置 Hugging Face 离线模式；还需要环境已有 `tiktoken` 的 `cl100k_base` 缓存。它不安装依赖或下载模型。`keyword_hit_rate_at_4` 只检查 collapsed-tree 上下文中的预期词；`leaf_recall_at_4` 则依据手工选定的完整来源句定位相关叶节点，按相关节点集合计算 Recall。脚本同时记录所有来源句、节点正文、相关节点 ID、返回节点 ID、模型与脚本 SHA256，并实际比较保存/加载前的四条查询。4 条问题、8 个来源句不构成盲评。

同一脚本从当前源码导入 `RaptorBackend`，分别把真实建树对象和重新加载对象传给 `engine`，各执行 4 条查询。每次产品 `search` 的非空正文、层信息均与相同参数的官方返回对照，保存/加载后的产品结果也须一致；证据绑定实际适配器源码 SHA256。官方聚合 context 被规范化为单条外部证据，不代表独立文档列表、权威记忆事实或 ACL/revision 核验结果。这项验证不包含完整 trained `MemoryService` 管线。

## 发布测试证据

```powershell
python tests/run.py
python tools/release_metadata.py
```

runner 同时生成 `test-run.log` 和 `test-results.json`，记录同一个 run ID、版本、起止时间、输入文件指纹和日志 SHA256。元数据生成器拒绝旧格式、失败、版本不符或日志/输入变动；SDK 缺席与跳过会明示，不会算作通过。需要强制完整套件且零跳过时使用 `python tools/release_metadata.py --require-full`。真实模型基准是单独证据，不会因这两个命令自动更新。
