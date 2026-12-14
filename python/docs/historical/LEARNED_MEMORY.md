# 中文长期记忆：真实模型检索

`rag.mode="learned"` 将本地 Qwen3-Embedding-0.6B、中文 jieba BM25、Qwen3-Reranker-0.6B 和可选训练路由接入 MemoryService。它仍使用墨渊原有的身份、版本、禁区、删除、回执及 outbox 边界。模型只对授权后的当前记录排序，不能生成权威事实。

## 启用

安装 `pip install ".[learned]"`，并按机器安装合适的 PyTorch CUDA 版本。实际验证环境为 Python 3.11、torch 2.11.0+cu128、transformers 5.19.0；ColBERT 的旧依赖环境应独立保留。

模型共约 2.4 GB，需要显式下载，不会在导入或运行时隐式联网：

```powershell
python -m pip install huggingface-hub
python tools/fetch_memory_assets.py --root D:/moyuan-assets --models
```

复制 `examples/moyuan.learned.json`，修改两个本地模型路径。在没有 `policy_path` 时，使用同模型混合召回后固定真实重排；只有显式提供冻结策略 JSON 才启用训练路由。`device="cpu"` 可用于没有 CUDA 的环境，但本轮性能测量只覆盖 CUDA。

```python
from moyuan.configuration import configured_service
import json

config=json.load(open('moyuan.learned.json',encoding='utf-8'))
service=configured_service('memory.db',config,lambda _: '')
# 按原 MemoryService 接口 ingest / context / delivered。
# 宿主完成使用后调用 service.shutdown() 释放模型。
```

无需模型 API Key，不将记忆发送到模型供应商。权重、分词器只从指定目录加载，禁用远程 Python 代码。模型运行失败会明确降级为本地词面召回。显式遗忘同时清空复用的向量缓存。

## 路线与预算

- hybrid：同一 Qwen3 向量召回 + 中文 BM25，以 RRF 融合。
- rerank：对 hybrid 的前 32 个候选进行真实交叉编码重排。
- context：使用最近 4 条已授权上下文理解指代，合并上下文召回与小权重近期通道，重排时补充候选之前 2 条证据。
- router：在训练聊天群上拟合三个路线的预期 nDCG 收益，在独立调参群选择正则化及回退阈值；运行时只使用查询、召回分差、排名重合等 15 个特征。

每次服务请求最多处理 3,000 条通过权限检查的当前记忆；按权重选取后按时间排列。每条模型输入最多 512 tokens。2.4.0 将授权语料快照缓存为最多 4 份，完整记录与权限元数据变化会生成新快照，显式遗忘清空缓存。可用 `cache_entries=0` 关闭；这不是百万级持久 ANN 服务。模型首次加载、长文本和冷缓存会增加耗时。新的候选排序与预算级联见 [CASCADE_MEMORY.md](CASCADE_MEMORY.md)。

服务中的“最近上下文”来自授权当前记忆按创建时间排列；公开评测使用原始聊天消息。二者不同，因此检索分数不直接证明完整记忆整理、事实更新或最终生成答案的质量。常驻关系状态和事实提取规则仍遵守原来的保守边界。

## 2.3.0 历史真实语料封存评测

来源为腾讯 [GroupAssistBench](https://huggingface.co/datasets/tencent/GroupAssistBench)，固定 revision `a96fc4fd42352efbaf90544c3cfd7a454aba089c`。它包含真实匿名中文群聊，任务和标签部分经过人工编写或生成、标注流程。数据许可证为 **CC BY-NC 4.0**，不随代码包再分发，也不能因项目代码许可而取得商业语料使用权。

```powershell
python tools/fetch_memory_assets.py --root D:/moyuan-assets --dataset-noncommercial
python tools/prepare_memory_benchmark.py --data D:/moyuan-assets/data/groupassist/dataset --output D:/moyuan-assets/runs/sealed
python tools/benchmark_memory.py --data D:/moyuan-assets/data/groupassist/dataset --seal D:/moyuan-assets/runs/sealed --models D:/moyuan-assets/models --output D:/moyuan-assets/runs/evaluation --stage dev
# 调参完成后依次运行同一命令的 --stage fit 和 --stage test。
```

50 个聊天群整群划分：28 个训练群 / 10 个调参群 / 12 个测试群，共 795 / 209 / 349 个有效 L1 问题。来源预览中已经看到的群全部排除在测试之外；跨训练/调参的完全重复问题不进入测试。

评测只索引提问前的消息，BM25 的词频统计也只计算该前缀。标签引用、答案原子、用户画像及未来消息不会进入模型。主要指标是引用消息的宏平均 nDCG@10，辅以 Recall@10、MRR@10、Hit@10 和候选召回；不是原论文的生成答案分数，也不是第三方双盲。

原始语料有两个群共三个重复的消息编号。评测按引用编号合并同编号的全部不同正文，保留说话者与内容，不选择性丢弃正文、不增加金标引用数量，也不因此删去测试问题。该修正在打开测试标签之前完成。

混合检索基线单独在调参集选择 RRF 参数，使用与新方法相同的语料和嵌入模型；更强对照额外使用相同重排模型。先冻结代码、权重、参数与路由哈希，再生成全部测试预测，之后才能解析测试标签。置信区间按聊天群整体 bootstrap 10,000 次，避免把同群问题当成独立样本。

预先设定升级门槛：相对混合检索的 nDCG@10 绝对提升至少 0.03、95% 区间下界大于 0、Recall@10 下降不超过 0.01。公开预训练污染无法完全排除，且只有 12 个测试群，必须结合不确定性解释结果。

模型来源：[Qwen3 Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)、[Qwen3 Reranker](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)。固定模型 revision、官方 LFS SHA256 与本地文件指纹保留在评测证据中。
