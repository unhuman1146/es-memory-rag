# SWE-bench Verified 的 Pylint 工单对照

选用五张 Pylint 工单。它们的上游修复各涉及 2 到 4 个源码文件。每张工单保留数据集中的 `base_commit`，并使用相应的生产 Python 源码快照。

| 工单 | 要修复的行为 |
|---|---|
| #4551 | 生成 UML 时保留构造参数的类型注解 |
| #4604 | 类型注释中的模块引用不触发误报 |
| #6386 | `-v` 和 `--verbose` 都是无需取值的开关 |
| #6528 | 递归扫描遵守忽略目录和名称模式 |
| #8898 | 正则量词内的逗号保留，表达式之间仍能分隔 |

同一个工作线程先处理五张工单，再按原顺序切回。切回时恢复该工单的生产源码和此前的实际模型补丁，并开放第二个公开用例。全量组每次送入该提交下全部 `pylint/**/*.py` 的当前内容。墨渊按公开执行轨迹、问题描述和当前源文件选择工作集。0.1.1 将工作集上限设为 262,144 token，并按供应商声明的模型窗口取较小值，输出预留计入总额。每份评测 JSON 的 `code_context` 记录当次上限。两组使用相同的编辑权限、模型、输出上限和调用次数上限。

每张工单有两个公开用例和一个封卷后运行的隐藏用例，三个用例全部通过才计为修复。用例按公开问题编写，正式运行前验证原始版本能复现故障、上游补丁能通过全部用例。Windows 评测子进程使用临时应用目录和离线执行。该对照使用 Verified 的真实工单和固定提交，采用本地用例与任务切换协议。

[官方工单数据](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) · [源码快照归档](https://huggingface.co/datasets/ScalingIntelligence/swe-bench-verified-codebase-content)

## 复现

有与服务端模型匹配的本地分词器及聊天模板时，可传 `--tokenizer-dir` 按完整请求计数。默认使用保守的 UTF-8 字节上界，较长源码可能比模型实际窗口更早触发换出。

下面的路径位于 ES-Mind-Code 项目。依赖目录放在输入压缩包的同一父目录。只取所需源码与轻量 Python 依赖。

~~~powershell
$python = 'D:\moyuan-eval\venv\Scripts\python.exe'
$core = 'D:\moyuan-eval\src\moyuan_memory-2.4.7+ctxreuse.3-py3-none-any.whl'
$scratch = '.agent-tmp\verified-pylint'
$keyFile = '已有的 OpenCode Go 凭据文件路径'
& $python -B -X utf8 -m benchmarks.verified_pylint.inputs --output "$scratch\inputs.json.gz"
& $python -B -m pip install --no-cache-dir --no-compile --no-deps --only-binary=:all: --target "$scratch\deps2" astroid==2.11.7 isort==5.13.2 mccabe==0.7.0 lazy-object-proxy==1.10.0 wrapt==1.16.0 toml==0.10.2 tomlkit==0.12.5 dill==0.3.8 platformdirs==4.3.6 colorama==0.4.6 typing-extensions==4.12.2
& $python -B -m pip install --no-cache-dir --no-compile --no-deps --only-binary=:all: --target "$scratch\deps3" astroid==3.0.3
& $python -B -X utf8 -m benchmarks.verified_pylint.run --inputs "$scratch\inputs.json.gz" --wheel $core --key-file $keyFile --output 'evidence\verified-pylint-local.json'
~~~

主动换入相关模块的复跑沿用相同的任务顺序、工作树、公开用例、隐藏用例和模型设置。候选排序使用问题中的选项与源码位置、公开用例执行过的函数，以及相关文件的直接导入关系。预算允许时提前换入相关文件，较大的文件按函数提供源代码。切回工单时重新按当前版本选页。

~~~powershell
& $python -B -X utf8 -m benchmarks.verified_pylint.run --inputs "$scratch\inputs.json.gz" --wheel $core --key-file $keyFile --expand-workset --code-only --output 'evidence\verified-pylint-expanded-local.json'
~~~

省略 --code-only 可以同时复跑全量组。只复跑墨渊时用同一数据、提交与用例已有的全量结果对照。结果记录包含文件清单哈希、API 用量、模型动作和独立评分的入口。

## 关联召回开发实验

开启 `--association-recall` 后，召回器结合公开测试的实际输出和直接调用边，对执行过的函数重新排序。AST 里的同名属性读写是待验证的关联，运行时调用边来自公开用例的 Python 调用轨迹。工作树版本相同时，已有焦点排在尚未尝试的候选之后。切回工单时一并提供已修改路径及对应公开测试结果。

~~~powershell
& $python -B -X utf8 -m benchmarks.verified_pylint.run --inputs "$scratch\inputs.json.gz" --wheel $core --key-file $keyFile --expand-workset --association-recall --code-only --output 'evidence\verified-pylint-associations-local.json'
~~~

沿用五张工单的现有结果用于开发对照。隐藏用例只用于预检和封卷评分。使用新工单另测泛化，并用等预算消融区分调用边、候选轮换和诊断提示各自的影响。
