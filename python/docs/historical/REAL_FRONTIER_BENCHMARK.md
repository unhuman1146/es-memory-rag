# 真实前沿后端验证记录

这份记录区分 2.2.0 历史运行、2026-11-16 的 2.2.1 修复验证和离线参考基准。模型权重和索引文件不放进源码包；源码包保留 JSON 证据与复跑工具。真实模型并不自动意味着测试经过了墨渊产品适配器，各节明确说明调用路径。

## GraphRAG 3.3.0（2.2.0 历史运行）

- 隔离环境：`work/graphrag-venv`，Python 3.11.9，`pip check` 通过。
- `import graphrag`、`python -m graphrag --help`、`graphrag init` 和 `index --dry-run --skip-validation` 通过。
- 首次用官方占位 API key 的 `index` 按预期在 LLM preflight 失败；这次失败没有被写成质量分数。
- 随后使用本机 Ollama 的 OpenAI-compatible 接口完成真实运行：completion 为 `qwen3.5:2b`，embedding 为 `bge-m3:latest`。
- 官方 `standard` pipeline 成功生成 1 document、1 text unit、4 entities、3 relationships、1 community、1 community report，运行约 567.69 s。
- 官方 `local` query 成功回答 “What technologies does Moyuan integrate?”，结果包含 GraphRAG、RAPTOR、ColBERT 和 Data citations。
- 这证明的是当时官方安装、索引和查询链路在本地模型下可运行；没有因本次代码修复而重新执行。小型 fixture 和本地 2B 模型不代表生产规模吞吐或生成质量。

证据：`benchmarks/graphrag_real_evidence.json`、`benchmarks/graphrag_install_evidence.md`。

## RAPTOR 官方实现 + 真实 Hugging Face embedding

- 源码固定到 `parthsarthi03/raptor` commit `7da1d48a7e1d7dec61a63c9d9aae84e2dfaa5767`。
- 隔离环境 `.venvs/raptor-real`，使用 `torch 2.15.0+cpu`、`sentence-transformers 2.2.2` 和 `huggingface-hub 0.20.3`。
- 真实下载并加载 `sentence-transformers/all-MiniLM-L6-v2` 的 `model.safetensors`，大小 90,868,376 bytes，SHA256 `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`。
- 2.2.0 历史官方 `ClusterTreeBuilder` + `TreeRetriever` 构建 8 个叶节点、21 个节点、2 层；4 条查询的 `keyword_hit_rate_at_4=1.0`；建树约 12.15 s，单查询约 10–12 ms；pickle 保存和 QA callback 通过。该脚本没有加载保存后的树。
- 旧 `recall_at_4` 只是预期词是否出现在拼接后的上下文中，没有相关节点标注，已更名为 `keyword_hit_rate_at_4`。JSON 保留校正理由、原值、原文件 SHA256 和 2.2.0 来源。旧确定性 embedding 的 reload 成功不再写成真实 MiniLM 的 reload 成功。
- 2026-11-16 用包内 `tools/benchmark_raptor_real.py` 重新运行真实 MiniLM：6 个叶节点、15 个总节点、2 层，建树约 10.75 s。4 条查询的 collapsed-tree 关键词命中率为 `1.0`；独立叶层检索的 `leaf_recall_at_4=1.0`。源码、问题、完整来源句、相关叶节点 ID 和返回叶节点 ID 均存入新证据，计算为 `|返回叶节点 ∩ 标注相关叶节点| / |标注相关叶节点|`。
- 新脚本实际保存并重新加载树；四条查询的 collapsed-tree 和叶层上下文、节点 ID 均与保存前一致。叶层测试指定 `start_layer=0, num_layers=1, collapse_tree=False`，不能当作多层摘要检索质量。4 条手工问题和 8 个来源句是小型接线测试，不能当作独立盲评。
- 摘要与 QA 使用本地 extractive callback，没有外部生成模型或 API key，所以这份结果证明的是实际 embedding、树索引和检索链路，不宣称生成质量。
- 历史脚本只直接调用官方 RAPTOR；本次新增经过实际产品 `RaptorBackend(engine=ra).search` 的验证。真实建树对象和重新加载后的对象各执行 4 条查询，共 8 次产品调用；非空正文与相同默认参数的官方返回正文一致，层信息完整保留，保存/加载后的产品结果完全一致。新证据绑定 `src/moyuan/graph_raptor.py` 的 SHA256。
- 官方返回聚合上下文及层信息，产品将其规范化为一条外部证据，不能把它当成 4 条独立记忆或经过 ACL/revision 核验的权威事实。本次证明真实 MiniLM 到产品 RAPTOR 引擎适配器的接线与持久化往返，未执行完整 trained `MemoryService` 管线，不宣称完成生产部署或真实记忆质量验证。

证据：`benchmarks/raptor_minilm_evidence.json`、`benchmarks/raptor_minilm_evidence.md`、`benchmarks/raptor_repair_evidence.json`。复跑参数见 `docs/BENCHMARK.md`。

## ColBERT v2.0 官方实现 + 真实索引

- 隔离环境 `work/real_backends/colbert-venv`，`colbert-ai 0.2.22`、`transformers 4.45.2`、`torch 2.2.2+cpu`，`CUDA=False`。
- 真实 checkpoint `colbert-ir/colbertv2.0` 的 `pytorch_model.bin` 大小 438,405,935 bytes，SHA256 `26e4c2f9f95a3da4442252bb40d99e4fbfd098e733edac1d785c9937b8a278da`。
- 2.2.0 历史代码直接调用官方 `Indexer`/`Searcher` 建立 100 条文档索引（1600 embeddings、512 partitions），CPU 建索引和查询约 13.7 s。它没有穿过墨渊产品适配器。
- 历史 10 条目标 late-interaction 文档、90 条干扰文档测试中，Top-10 全部命中目标，Recall@10=`1.0`；该数值只描述当时经过改写的 CPU 路径与小型合成语料。
- Windows 主机没有 MSVC `cl`，旧验证覆盖了 segmented lookup、MaxSim、残差解码，并将 `filter_pids` 改成原样返回所有 PID 的 identity bypass。该改动绕开候选过滤，不能称为等价 Python 实现或未经修改的官方算法。历史 JSON 已明确校正，保留原始指纹及来源。
- 2026-11-16 新证据实际经过产品适配器：真实 checkpoint 编码器输出 `32×128`，投影层 `[128,768]` 与 checkpoint 权重逐元素相同；query/doc marker 和文档标点掩码、query 官方编码路径检查通过。`ColBERTSearcherBackend` 惰性构造真实 Searcher 后经过 collection 正文与 `AdaptiveRetrievalController`；真实 loopback HTTP 的官方 `topk` 结构经 `ColBERTServiceBackend` 成功解析 10 条结果。
- 新测试仍在验证进程内替换 CPU C++ kernel，但 `filter_pids` 保留两阶段剪枝，不再 identity bypass。未认证替换 kernel 与原生 kernel 的数值/性能等价；100 条合成索引只验证产品接线，不新增质量结论。

证据：历史 `benchmarks/colbert_real_evidence.json`、`benchmarks/colbert_verified_benchmark.json`；本次 `benchmarks/colbert_repair_evidence.json`。

## 统一 MAM-RAG 回归基线

`python examples/mam_rag_benchmark.py --output-dir benchmarks` 用于无外部服务的可重复回归。2.2.0 历史基线为 Recall@3=`0.9167`、Precision@3=`0.3889`、MRR=`0.9167`、nDCG@3=`0.8994`；本次重跑结果以 `benchmarks/mam_rag_results.json` 的时间和逐问题记录为准。它使用本地 reference 后端，不能替代真实模型证据。

