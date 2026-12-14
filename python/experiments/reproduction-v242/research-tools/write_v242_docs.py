from pathlib import Path
p=Path('D:/moyuan-next-20261116/moyuan-2.4.2');readme=p/'README.md';lines=readme.read_text(encoding='utf-8').splitlines()
lines[2]='2.4.2 继续修复英文检索退步，并为结构化记忆加入查询意图、排序分歧和小批神经证据校准。固定低成本排序器与顺序对话策略保留作为强对照；最终评测使用与在线请求相同的逐条编码和实际打分批次。接入见 [docs/EXPERT_MEMORY.md](docs/EXPERT_MEMORY.md)，真实测试结果与未通过项目见 [docs/EXPERT_RESULTS.md](docs/EXPERT_RESULTS.md)。版本继续锁在 **2.4.x**，不会因迭代次数升到 2.5.0。'
readme.write_text('\n'.join(lines)+'\n',encoding='utf-8')
doc=p/'docs/EXPERT_MEMORY.md'
doc.write_text(doc.read_text(encoding='utf-8')+'''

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
''',encoding='utf-8')
