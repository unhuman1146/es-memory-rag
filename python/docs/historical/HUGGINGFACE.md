# Hugging Face 发布与演示

墨渊不是一个预训练权重仓库，而是可以给 Hugging Face 模型提供可审计长期记忆的运行时。建议把代码仓库与模型/Space 分开发布：代码仓库保存核心、适配器和测试，Space 只保存演示 UI，模型权重由 Hugging Face Hub 管理。

## 本地运行一个 Hub 模型

```powershell
python -m pip install -e ".[hf]"
$env:MOYUAN_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
python examples/huggingface_demo.py
```

`transformers` 需要一个后端（通常是 PyTorch）；请按你的 CPU/GPU 和 CUDA 版本从官方渠道安装对应的 `torch`，项目不会把数 GB 的深度学习运行时强行装进核心依赖。

首次运行会从 Hub 下载模型；生产环境请预下载并固定 `revision`，同时检查模型卡片中的许可证和用途限制。未安装 `[hf]` 时，`python -m moyuan demo` 仍只使用本地词面召回，不会联网。

如果你的模型服务提供 OpenAI-compatible API，可复制
`examples/moyuan.ai_hub.json`，再用 `load_hub_config()` 创建路由器。配置只保存
环境变量名，不保存密钥；路由器会按优先级尝试本地 Ollama、vLLM 或云端端点。

## Space 建议

- 使用 Gradio/Streamlit 作为薄 UI，所有记忆读写经过 `MemoryService`，不要在 UI 层直接访问数据库。
- 为每个访客生成独立 `scope` 和 `author`，不要把公开演示的输入写入共享持久卷。
- 在 Space secrets 中配置服务密钥，代码仓库只保留 `.env.example`。
- 对演示模型固定 `revision`，限制上下文长度，并在页面显示“记忆来自哪里”和删除入口。

## 可复现实验

发布模型或 Space 时一并保存：模型 ID、revision、Python 版本、依赖锁定文件、评测语料版本和 `python tests/run.py --new-only` 输出。不要把真实用户对话作为评测数据上传。
