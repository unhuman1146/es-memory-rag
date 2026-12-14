# 墨渊 2.4.7 中文按需补读 RC8 实验扩展

需要 Python 3.11+、现有本地 Qwen3 检索依赖、两个 Qwen3-0.6B 模型目录和墨渊专家策略文件。解压后进入该目录，在 PowerShell 中安装十一个 wheel。

    $wheels = (Get-ChildItem -Filter *.whl).FullName
    python -m pip install --no-index --no-deps $wheels

在个人时间线显式启用实验扩展。

    from moyuan import MemoryService
    from moyuan_conditional_memory import from_config

    config = {"embedding_path": "本地 Qwen3-Embedding-0.6B 目录",
              "reranker_path": "本地 Qwen3-Reranker-0.6B 目录",
              "policy_path": "D:/moyuan-next-20261116/runs/v242/evaluation/frozen-policy.json",
              "device": "cuda"}
    factory = from_config(config, memory_profile="personal_timeline")
    service = MemoryService("order-test.db", adapter_factory=factory,
                            erasure_backend_id="local:zh-order-rc8")

宿主 2.4.7，中文稳定扩展 0.1.1。RC8 只改变显式启用的个人时间线。日期开头的日记在 token 预算内评分，分别融合候选分数以确定前十名单和前十内部顺序。多人对话根据首遍分差和召回一致性决定是否补读，只对选中的少数候选重新评分。角色式长会话对第十名附近的候选比较另一种文档视图。每条候选继续使用原始授权边界、记忆 ID、来源和回执。实验报告、逐题复盘与封存日志在成品目录中。
