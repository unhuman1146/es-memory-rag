# 候选排序与重排预算

2.4.0 的新策略先用同一 Qwen3 向量模型和中文 BM25 召回，再由离线训练的 LambdaRank 排序器综合 24 个数值特征排序：语义、词面、名次、说话者匹配、相邻消息和时间距离。候选池有界为 160 条。相邻消息只在当前授权集合中计算，不能读取未来或被权限过滤的消息。

预算路由根据候选置信度和排名分歧，预测额外重排的 nDCG 收益，选择 0、12、24 或 32 条真实 Qwen3 重排。最终以开发集确定的权重融合候选排序与模型重排。树模型导出为纯数值 JSON，运行时不依赖 LightGBM、不执行模型文件中的代码。LightGBM 仅用于离线训练。

没有设置新 `policy_path` 时，learned 模式仍使用固定真实重排。配置 `examples/moyuan.cascade-evaluation.json` 可显式加载新评测策略；路径须按实际目录修改。评测策略训练自 CC BY-NC 4.0 语料，仅作为非商业评测附件，不打进 wheel。商业使用应换用有授权的训练语料重新拟合。

验收发现：中文候选排序有提升，但动态预算没有胜过固定候选排序对照，英文跨语料测试明显下降。该配置仅用于中文评测；目前没有自动识别语言并回退的功能。具体指标和不确定性见 [CASCADE_RESULTS.md](CASCADE_RESULTS.md)。

固定重排也获得公共性能修复：不再编码未选中的上下文查询。授权索引按完整内容和元数据哈希复用，默认最多 4 份，`cache_entries` 可设为 0～8。每次请求仍重新做权限筛选，结果仍经过当前版本与禁区检查；遗忘、关闭清空快照和向量缓存。缓存不是持久数据库，也不会跨用户合并语料。

## 冻结与验证

旧版 349 道 L1 测试题已退役，不参与本轮拟合。训练使用原 28 个训练群的 L1/L2，共 1,436 题；开发使用原 10 个开发群，共 352 题。候选模型按群组做四折交叉拟合，再用折外候选的真实重排收益训练预算路由。开发集选择排序复杂度、融合、路由及计算成本，不能查看新测试标签。

两个新测试在预测完成前封存：

- 中文：原 12 个测试群中未使用的 L2 必需事实依据题，共 228 题。语料不是全新对话；169 题与旧 L1 题共享至少一个引用消息，因此它是新问题验证，不能称全新中文语料盲测。
- 外部：REALTALK 的真实英文人类对话，共 624 个可用文本证据题。104 题因引用缺失或没有文本证据排除；不使用图片、事件摘要或答案注释。对话包含共享参与者，置信区间按 3 个说话者连通分量计算，统计把握有限。

主要对照是同一 Qwen3 向量、BM25、同一 Qwen3 重排模型的固定 32 条重排；另报开发集最优固定级联预算，区分候选排序收益和动态路由收益。所有路线使用同样语料、截断长度和模型内核。主门槛预先写入封存文件：nDCG@10 绝对提升至少 0.015，群组 bootstrap 95% 区间下界大于 0，Recall@10 不下降超过 0.005，热模型查询中位延迟不超过固定重排的 80%，P95 不超过 110%。

先冻结源码、策略、模型与数据哈希，再完成两套全部预测，之后才打开任一测试金标。测试打开后不能继续调参。延迟采用 48 个按哈希选择的中文测试问题，每题两轮，随机方法顺序；包含查询编码、召回、路由和被选重排，不含模型加载或语料建索引。模型向量缓存关闭，预热模型共享。在线结果与批量评测排名逐条比对。

这是引用消息检索评测，不等于最终回答质量或完整长期记忆能力，也不是第三方双盲。公开预训练模型可能见过公开数据，无法排除污染。

## 复现入口

基础模型和 GroupAssistBench 下载沿用 `tools/fetch_memory_assets.py`。REALTALK 使用 [作者仓库](https://github.com/danny911kr/REALTALK) 固定 revision `48b3ab884a34baf659243d3188df478dd401a70a` 的 `data/Chat_*.json`，仓库 LICENSE 为 Apache-2.0。原始语料与问题不随源码包再分发。

在含既有分组封存与数据的根目录依次运行：

```powershell
python tools/fetch_realtalk.py --root D:/moyuan-assets
python tools/prepare_cascade_benchmark.py --root D:/moyuan-assets
python tools/benchmark_cascade.py --root D:/moyuan-assets --stage fit
python tools/benchmark_cascade.py --root D:/moyuan-assets --stage freeze
python tools/benchmark_cascade.py --root D:/moyuan-assets --stage test
python tools/time_cascade.py --root D:/moyuan-assets
python tools/verify_cascade.py --root D:/moyuan-assets
```

已封存的数据不能覆盖；已打开的测试不能再次用于训练。原始数据、缓存、模型权重和完整预测保存在本地 D 盘；交付附件保留协议、哈希、聚合结果、冻结策略和独立核验。
