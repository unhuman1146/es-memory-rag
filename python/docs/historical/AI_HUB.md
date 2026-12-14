# AI Hub：统一模型路由

墨渊的核心记忆引擎仍然可以完全离线运行。`moyuan.ai_hub` 是一个零强依赖的边缘层，把本地 vLLM、Ollama、llama.cpp、Hugging Face Inference 和其他 OpenAI-compatible 服务放进同一个可审计路由。

复制 `examples/ai_hub.json` 后按部署修改。远程端点必须使用 HTTPS，HTTP 只允许 loopback。凭据只从环境变量读取。

```powershell
$env:HF_TOKEN = '从 Hugging Face 设置的 token'
```

## 与墨渊记忆连接

```python
import json
from moyuan import AIHub, MemoryAgent, MemoryService

hub = AIHub.from_config(json.load(open('examples/ai_hub.json', encoding='utf-8')))
memory = MemoryService('profile/memory.db')
agent = MemoryAgent(memory, hub)
answer = agent.chat('qq:group:42', 'qq:10001', '我更喜欢茶')
print(answer.provider, answer.content)

# 只有宿主确认消息已经发送，才调用这一句。模型生成成功不等于送达。
agent.acknowledge_delivery('qq:group:42', 'qq:10001', answer.receipt, 'platform-message-456')
```

`MemoryAgent` 将召回块明确标记为参考资料，并保留原有 scope + author ACL、禁区和 revision 校验。模型不能通过回答内容改变身份、事实或删除策略。

## 端点建议

- 本地 GPU：vLLM 或 SGLang 提供 OpenAI-compatible `/v1/chat/completions`；将它放在 loopback 或反向代理后。
- 本地轻量：Ollama/llama.cpp 作为低优先级回退，适合开发机和无 GPU 演示。
- 云端/多供应商：Hugging Face Inference Providers 的 OpenAI-compatible chat endpoint；使用 `HF_TOKEN`，并为模型固定 revision/许可证审查记录。

不要把 API key 写进 JSON、数据库、日志或 `ModelEndpoint` 的 `repr`。模型端点失败只报告 provider 名称和错误类别，不回显响应正文。
