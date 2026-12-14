# MAM-RAG 与正式记忆链路

在 profile 的 `moyuan.json` 设置 `rag.mode` 为 `adaptive`（别名 `mam-rag`），即可让 Hermes 和使用同一配置的 MCP 服务接入正式链路：

`人类输入 → inbox → curator → 权威记忆 → outbox → 本地投影索引 → 身份/禁区过滤 → MAM-RAG → ChatPath → 回执`

完整配置见 `examples/moyuan.adaptive.json`。`local`、`hybrid` 配置保持兼容。自适应模式默认不需要密钥、不访问网络、不下载模型。

## 默认算法与能力边界

默认包含本地词面检索、实体共现图、抽取式分层树、HashingTokenEncoder 的 token MaxSim。它们是可运行、可解释的 **reference 实现**，不是微软 GraphRAG、论文 RAPTOR 或训练完成的 ColBERT 模型的等效复现，也没有经过真实语料质量对比验证。关系问题走 `graph`，总结问题走 `hierarchical`，精确术语问题走 `colbert`，其余使用词面/迭代路线。

树节点只用于排名，最终还原到原始记忆叶子。生成摘要、未标识来源的外部回答不能被注入为人类事实。verifier 只能提供检索判断，不能授予访问权限或写入事实。

每次请求只构建当前身份获准访问的文档集合，最多 `max_documents` 条（按记忆权重、ID 排序，默认 1000）。这是资源边界；较低权重且超过此上限的记忆本轮不会进入图/树/MaxSim。轮数、候选数、正文字符预算由同一个控制器执行，失败回退也消耗同一预算。

## 索引与升级

`my_adaptive_documents` 与权威记忆位于同一 SQLite 数据库。初始化时，事务内将已在其他模式确认过 outbox 的有效私有记忆补齐为投影索引，并清理已在其他模式删除的旧投影，支持 local/hybrid 与 adaptive 来回切换。带待处理或失败 outbox 的记忆始终留给同步链路处理。`upsert` 和 `delete` 真正写入或删除索引行，确认成功后 outbox 才会 ack。失败保留待处理事件并累计 attempts/dead 状态，`sync_index()` 可以重试。

索引与权威 revision 不匹配的记录不会参与检索。即使外部后端仍缓存旧正文，当前 owner、revision、删除/归档状态会在 verifier/refiner 前以及注入前重新检查。遗忘操作无论当前 mode 为何，都会同步删除该 owner 的本地自适应投影及默认 hybrid `.index.db` 的文档/词面索引，未确认的外部删除仍保留 outbox 记录。这里的 ack **只确认当前适配器目标**，不代表已脱离配置的宿主自定义远程服务删除了数据；这些服务的物理删除仍由宿主负责。这是数据库逻辑删除保证，不是磁盘取证级擦除保证。

## 真实模型和外部后端

可信宿主可通过 Python 提供 `configured_service(..., adaptive_backend_factory=factory)`，或创建 `AdaptiveMemoryAdapter(engine, backend_factory=factory)`。JSON 配置不加载任意 Python 模块，也不隐式授权外部传输。

```python
def factory(documents):
    # documents 仅含本轮已授权的当前投影。
    # 每条含 id、text、metadata(memory_id、revision、owner、source_ids)。
    return {"colbert": my_trained_backend,
            "verifier": my_verifier,
            "reranker": my_reranker}
```

外部检索后端使用 `search(query, *, limit)`；返回项必须携带 `memory_id` 和整数 `revision`（顶层或 metadata），并对应当前权威记忆。适配器用权威正文与来源替换外部正文，丢弃不可信附加 metadata，再交给 verifier/refiner/reranker。无法映射到具体当前记忆的 GraphRAG 全局答案、RAPTOR 摘要和旧索引结果会被排除。宿主需要自己管理远程索引构建、更新和物理删除，不能把本地 outbox ack 当作远端确认。

`backend_factory` 返回的后端由适配器在请求结束时 `close()`；工厂应返回请求拥有的对象。如果宿主复用一个 `AdaptiveRetrievalController`，可以直接从 `MemoryService.adapter_factory` 返回，服务会自动包上桥接器，其后端生命周期继续归宿主管理。控制器上的额外 `evidence_filter` 会保留，并在权威过滤之后执行；出错则拒绝本轮证据，不绕过策略。

owner 由 `stable_id(scope, author)` 派生。ScopeAdapter 在检索前绑定这个身份及当前 vetoes/proactive，并在任何外部重排前再次检查、重新取权威正文。情绪敏感门和用户“不要主动提/不要再提”禁区同样先于文档建模与外部回调。只有可信宿主确认用户主动询问时才可传 `proactive=False`；模型生成的 MCP recall 不授予这个权限。

## 回归验证

`tests/test_adaptive_memory.py` 使用真实临时 SQLite、MemoryService、outbox 和 ChatPath，覆盖三条路由、跨身份/跨 scope、当前 revision 与删除、索引写入失败及重试、外部回调前过滤与正文替换、宿主 filter、共享预算、敏感门、MCP 和旧数据迁移。外部模型回调使用受控假后端检查数据边界；这些测试不构成真实在线模型可用性或检索质量验证。
