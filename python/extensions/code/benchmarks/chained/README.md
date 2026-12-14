# 多模块连环 Bug 压测

一套独立的订单处理仓库包含 21 个 Python 模块。五张工单控制库存、账单、发货、增量入库和预订。每张工单有两个公开故障和一个隐藏故障。

| 工单 | 第一阶段 | 切回后的公开回归 |
|---|---|---|
| 库存 | 展开套件的实际数量 | 库存不足时整次预留回滚 |
| 账单 | 按分舍入口径算折后金额 | 税额以折后净额入账 |
| 发货 | 指数重试间隔 | 发货失败时水位停在连续已确认记录上 |
| 入库 | 处理同一时间戳的并列事件 | 水位随当前页最后一条推进 |
| 预订 | 分钟转换为到期秒数 | 重试只占用最后一份有效预留 |

两组从同一份故障源码开始，顺序均为库存、账单、发货、入库、预订，再按原序切回。第一轮之后，宿主在两个工作树中应用相同的未提交字段版本更新。切回时同时重跑第一项公开用例。任一工单只有在两个公开用例和一个隐藏用例全部通过时才算完全修复。

## 输入和权限

- 墨渊·Code 从实际 Python 调用边登记依赖，沿用工作集、任务检查点和换页回执。失败公开用例的运行轨迹提供需要升到 L3 的函数标识。恢复时可单独升档新版共享接口，强制依赖仍由现有调度器保护。两组接收同一格式的任务状态和公开测试结果。
- 普通 RAG 在同一源码范围内使用本地 BGE-M3。每块 384 token，重叠 64，按余弦相似度取前 5 块。
- 两组使用同一模型 `deepseek-v4.1-flash`，温度为 0。每阶段最多 3 次请求，每次最多 2,048 输出 token，允许读取授权范围内的当前源码和修改工单对应的三个实现文件。每次送入模型前都取工作树当前内容。Code 将显式补读放入下一次请求的引用区，并用位置引用去重。后续重试基于当前失败调用轨迹所需的 L3 工作集。RAG 沿用原来的固定块检索和整文件工具反馈。
- 模型只接触临时工作树里的实现、公开测试和工具反馈。健康源码、故障注入定义与隐藏测试文件都在工作树外。所有模型修复封卷后，独立评测进程给隔离的 Python 进程发具体输入，再在评测端比对期望输出。

## 复现

先离线确认健康版本能通过每条测试，且每个独立故障都能让对应测试失败。

~~~powershell
Set-Location 'D:\CodexWorkspace\Projects\ES-Mind-Code'
python -B -X utf8 -m benchmarks.chained.grade --preflight
~~~

真实模型对照使用已有的 BGE-M3 缓存和本地 OpenCode Go 凭据文件。每次复现使用新的输出路径。

~~~powershell
$core = 'D:\moyuan-eval\src\moyuan_memory-2.4.7+ctxreuse.3-py3-none-any.whl'
$bge = 'D:\moyuan-eval\hf\hub\models--BAAI--bge-m3\snapshots\5617a9f61b028005a4858fdac845db406aefb181'
$goKeyFile = '你的本机 Go Key 文件路径'
& 'D:\moyuan-eval\venv\Scripts\python.exe' -B -X utf8 -m benchmarks.chained.run --wheel $core --key-file $goKeyFile --embedding $bge --output .\evidence\chained-live-ab-local.json
~~~

## 全量注入对照

全量组每轮从当前工作树读入全部 21 个授权文件，保留各文件完整内容和版本哈希。任务状态、公开测试、补丁工具、工单顺序与封卷评分沿用同一个流程。每阶段仍是 3 次调用上限。两组都可配置相同的输出预留。这次全量对照将输出上限设置为 4,096 token。

~~~powershell
& 'D:\moyuan-eval\venv\Scripts\python.exe' -B -X utf8 -m benchmarks.chained.run --wheel $core --key-file $goKeyFile --control full --output-limit 4096 --output .\evidence\chained-full-context-local.json
~~~
