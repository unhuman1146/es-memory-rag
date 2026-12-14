# 双语专家排序与两阶段路由

当前版本线锁定为 2.4.x。两阶段路由通过 `experts` 策略显式启用；原有离线、固定重排与 2.4.0 cascade 配置继续兼容。`experts`、`cascade`、旧 `policy` 不能同时配置。

## 执行路径

1. 宿主从权威数据库构造当前身份可访问的记忆快照。
2. Qwen3-Embedding、BM25 与相邻记录产生至多 160 个候选；相邻记录也受同一权限和时间范围限制。
3. 原中文排序器和新双语排序器提供不同排序。路由器根据查询、候选差距及排序分歧选择低成本专家或请求 8 条 Qwen3 重排打分。
4. 第二阶段检查真实重排分数，可以保留低成本排序，也可以扩展预算。中文策略最多打分 8 条；英文可选择 16 条混合候选或 24／32 条普通混合召回候选。明确选择宽预算时可直接执行；探测后扩展时只计算尚未打分的候选，最多 40 个不同候选。
5. 校准器利用候选特征和已观察到的神经分数排序完整候选池。未打分候选有独立的缺失标记，不把缺失值当成负面判断。路由也可选择原始神经排序或神经／双语排序的秩融合，避免把全部请求强制交给一个校准器。
6. 宿主再次核验身份、删除状态和 revision，之后才能注入上下文。

原数值树解释器保留；新运行时将数值树展开为 NumPy 数组，并在候选与树两个维度同时求值。运行时不安装 LightGBM，也不执行策略文件中的 Python 代码。

路由复杂度、成本和先验偏置可按查询文字与记忆的 chronological 属性分别校准。所有选择使用开发验证集；运行时不读取数据集名称、问题类型标签、答案或数据集划分。多次开发迭代的分数有选择偏差，只能以随后冻结的测试结果判断泛化。

英文连续记忆的文档中位长度如果超过校准样本范围的两倍，会直接使用固定 32 条神经重排。这个保护阈值只由校准特征计算，在开发验证集上未改变任何请求；保护触发时优先维持固定基线的行为，不承诺减少该请求的计算量。

长文档采用查询词重叠选择文本窗口。固定 Qwen3 基线使用同样的窗口算法。窗口来自单个获准文档，不使用答案、证据锚点、未来记录或其他身份的内容。测试中的预热延迟针对已构建的授权索引，不包含模型加载、索引构建、窗口分词、宿主数据库取快照和回答生成；查询向量计算计入延迟，查询缓存关闭。

## 接入

安装 wheel 及 `learned` 可选依赖，将模型放到独立目录，按 `examples/moyuan.experts-evaluation.json` 修改绝对路径。评测策略为非商业附件，见 NOTICE；不应把它当成已对所有个人记忆分布验证的默认策略。

`LearnedMemoryFactory` 继续使用完整授权快照的内容哈希缓存索引；删除用户数据会清空快照、文本窗口与向量缓存。关闭服务会释放模型。`last_trace` 记录 `selected`、`initial_route`、实际 `reranker_pairs`，可以区分先探测后拒绝与完全不调用重排的请求。

直接使用 `AdaptiveExpertIndex(..., experts=ExpertPolicy(config))` 时，调用方必须构造已授权文档并传入正确的 `allowed`。可选 `metadata.kind` 只接受已知资料类型作为特征；基准数据含 profile/relationship/event/dialogue，而当前 MemoryService 事实投影未提供这些类型时按缺省值处理。直接索引基准的质量不能替代真实宿主事实投影后的质量验证。

## 复现顺序

数据与模型放在 `--root` 指向的外部工作目录，原始数据不随源码包分发。所有数据来源、revision 和 SHA256 保存在证据目录。

```text
python tools/prepare_bilingual_benchmark.py --root <root>
python tools/prepare_external_memory_test.py --root <root>
python tools/benchmark_experts.py --root <root> --stage base
python tools/train_expert_router.py --root <root> --stage collect
python tools/train_expert_router.py --root <root> --stage fit
python tools/time_experts.py --root <root> --phase dev
python tools/evaluate_experts.py --root <root> --stage freeze
python tools/evaluate_experts.py --root <root> --stage predict
python tools/evaluate_experts.py --root <root> --stage score
python tools/time_experts.py --root <root> --phase test
python tools/verify_experts.py --root <root>
```

封存文件存在时不能重新生成；打开测试答案后训练工具拒绝继续调参。`reserve` 人物始终保留给后续独立实验。历史 GroupAssist 和 REALTALK 测试已被打开，本轮仅作开发或回归数据，不能重新称为盲测。新中英测试使用未参与开发的人物，同一人物的两种语言不会跨训练／验证／测试划分。


## 2.4.2 的结构化记忆路径

保留 2.4.1 的固定 student、legacy、calibrated 排序器，以及中文／英文顺序对话的路由参数。只有 `chronological=false` 的结构化记忆使用新路由。它读取当前问题的意图、排序器首条／前几条证据的分歧，以及 8 条探测后实际可见的分数；不读取人物 ID、数据集名称、问题标签或答案。

新增的神经校准器只作用于结构化记忆的 probe8／probe16 路线。零次神经调用的 calibrated 对照保持原参数。路由仍可拒绝探测后的神经结果；扩展时只对尚未观察的候选打分。原有策略文件没有新字段时，继续走兼容路径。

`ExpertPolicy.rank` 是实际请求和最终封存评测共用的执行函数。最终评测逐条编码查询，按每个固定路线及动态路线真正调用的顺序、批大小执行神经模型。开发阶段的大批量特征和联合打分仅用于训练选择，不能代替最终在线一致性结果。

本轮训练材料中的 8 个人物来自已经打开并明确退役的 2.4.1 测试。新测试使用此前未打开的另外 8 个人物，中英文翻译始终保持人物隔离。旧 LongMemEval 48 题、GroupAssistBench 228 题和 REALTALK 624 题均作为回归，不再标为新盲测。历史证据保留于 `benchmarks/experts-v241`，新证据位于 `benchmarks/experts`。

### 复现步骤与边界

1. 按协议固定 revision 取得公开数据与两个 Qwen3 0.6B 模型。原始数据、模型权重、虚拟环境和运行缓存不打包。
2. 历史 `prepare_bilingual_benchmark.py` 和 `prepare_external_memory_test.py` 产生 v241 划分；`prepare_reserve_benchmark.py` 单独把预留人物提升为 v242 测试，拒绝覆盖已有封存目录。
3. 基础排序器沿用 `benchmarks/experts-v241/frozen-policy.json`；已公开的上一轮预测及模型打分用于路由训练。开发辅助脚本和本机运行路径见 `reproduction/`，文件哈希见原始证据清单。辅助脚本中的工作根目录应按本机实际位置调整。
4. 依次训练 `train_probe_calibration.py`、`train_structured_router.py`，完成开发计时后，再执行 `evaluate_experts.py --stage freeze`、`predict`、`score`。只有所有预测文件和哈希齐全之后，score 才打开新测试答案。
5. `verify_experts.py` 独立复算检索指标和权限／时间范围；`time_experts.py --phase test` 测量真实查询。计时包含查询编码，不含模型加载、建索引、窗口预分词、宿主数据库快照与生成回答。

直接索引基准提供文档类型与时间元数据；MemoryService 的事实投影尚未提供全部人物资料类型。已验证安装包接线、身份和遗忘语义，不能据此把基准分数当作所有个人助手场景的回答准确率。数值策略为含非商业数据的评测附件，需显式配置，默认离线行为保持。
