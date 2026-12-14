# 墨渊·Code 0.1.1

首个可运行版本将工程上下文换页接进了墨渊 Python SDK。宿主按任务组装下一轮请求，从当前 Git 工作树读源码，通过显式依赖找调用方，并把任务状态和调度回执保存到独立 SQLite 库。

Code 工作集按需增长到 262,144 token，整次请求包含系统消息、工单、源码和输出预留。宿主可通过 `PagerConfig.hard_tokens` 指定较小的模型窗口。当前焦点和必需依赖优先，随后处理点名的文件、符号及本工单最近使用的页，最后使用剩余空间预读候选文件。只保存成功发送并取得响应的工作集标识，恢复工单时重新检查授权并从当前工作树取正文。复核修复时释放之前用于排错的驻留页。

有模型计数器时，将完整消息计数函数传给 `CodeSession(count_messages=...)`。缺省按消息正文 UTF-8 字节数加消息格式余量保守准入。回执的 `budget_input` 记录准入用量，`input_tokens` 在缺少宿主计数器时仍为估算值。

## 离线运行回执演示

需要 Windows、Python 3.11 或更高版本、Git 和已交付的 `2.4.7+ctxreuse.3` wheel。在 PowerShell 中运行以下命令。

~~~powershell
Set-Location 'D:\CodexWorkspace\Projects\ES-Mind-Code'
$core = 'D:\moyuan-eval\src\moyuan_memory-2.4.7+ctxreuse.3-py3-none-any.whl'
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip --disable-pip-version-check install --no-index --no-deps $core .\dist\moyuan_code-0.1.1-py3-none-any.whl
.\.venv\Scripts\python.exe -B -X utf8 -m moyuan_code.demo --wheel $core --output .\evidence\receipt-demo-local.json
~~~

脚本会用已校验的核心 wheel 创建临时 Git 工作树。演示在工作树中修改 `MemoryService.delivered()` 的签名，再用同一份公开测试检查 `MemoryAgent.acknowledge_delivery()`。SDK 的 `AIHub` 把 5 轮真实 HTTP 请求送到本机回环接收器。接收器记录请求正文并回送固定确认，整个过程离线运行。[已验收的 HTTP 请求、调度回执和测试日志](evidence/receipt-demo.json)

| 本轮事件 | 实际送入请求的工程块 | 估算输入 token |
|---|---|---:|
| 查看回执接口 | 回执实现 L3、调用方契约 L1 | 726 |
| 未提交的签名变更使测试失败 | 当前回执实现 L3、调用方源码 L3、失败测试 L3 | 1,447 |
| 切到消息身份校验 | 换出 3 个回执块，换入身份校验源码 L3 | 355 |
| 重建 Code 会话并恢复回执任务 | 从检查点恢复目标和失败状态，重新换入 3 个当前版本的块 | 1,448 |
| 调用方修复并通过测试 | 调用方降回 L1，失败测试换出 | 737 |

旧签名只出现在修改前的首轮。改动后的四轮实际请求中，旧签名注入次数为 **0**。同一份公开测试依次得到**通过、预期的跨文件 `TypeError`、修复后通过**。通过时从独立 SQLite 连接读到回执，确认 WAL 与 `synchronous=FULL` 生效，错误归属无法确认，正确归属能确认一次且重复确认返回失败。

上表为 0.1.0 在 **32,768** 总预算与 **8,192** 输出预留下的历史测量，表中输入长度来自核心估算器。

## 测试基线

| 复跑范围 | 测试结果 |
|---|---:|
| 现有连接复用测试 | 6/6 |
| 现有热路径测试 | 7/7 |
| 现有尾延迟路径回归 | 7/7 |
| 原版 2.4.7 定向回归 | 6/6 |
| 墨渊·Code 新增回归 | 7/7 |

原核心测试在安装确切成品 wheel 的空虚拟环境里执行。原版定向用例沿用固定时钟 201，匹配测试中 Unix 时间 100 与 200 的事件。其余 20 项直接运行原文件。安装包指纹与四份原始测试指纹检验通过。新测试覆盖共享及循环依赖、撤权、组装期间文件变化、预算不足、检查点冲突与身份隔离、发送失败及避免写入异构数据库。[基线 JSON](evidence/core-baseline.json) · [基线测试日志](evidence/core-baseline.log) · [Code 回归日志](evidence/code-tests.log)

历史原版记录含 734 项测试，其中 723 通过、11 跳过。当前交付目录可用源码覆盖上述 26 项定向回归。完整原版套件需要对应的历史源码与测试包。历史原版验证记录（原始材料未随源码发布）

~~~powershell
python -B -X utf8 ./tools/run_core_baseline.py ../moyuan-rc8-host/src ../moyuan-rc8-host/tests/test_v247_fixes.py --output ./evidence/baseline-local
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v
~~~

## 这一版的接口

- `Workspace` 接收一个 Git 工作树、授权的 Python 文件清单以及依赖声明。它以模块名和符号名标识 MCB，读入未提交文件的实际内容，对未变文件复用解析结果。
- `CodeSession.save_task()` 和 `load_task()` 保存、恢复目标、约束、焦点符号和失败用例。更新检查点时使用预期修订号。
- `CodeSession.dispatch()` 先规划 L1 契约与 L3 精确源码，再检查预算、文件版本和权限。调用宿主传入的发送函数前提交调度记录。记录含块标识、内容哈希、精度和触发原因。
- `CodeSession.audits()` 返回调度结果，用于复核哪些块被实际换入或换出。正式接入时由宿主提供身份、路径授权和发送函数。

演示中的依赖由宿主声明，涵盖注入给 `MemoryAgent` 的未标注类型参数。当前实现覆盖单工作树、单身份、串行请求。
