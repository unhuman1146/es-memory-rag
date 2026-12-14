# Hermes 接线说明

本适配针对 `compatibility.json` 中有 SHA-256 记录的本地 Hermes SDK。SDK 目录没有 Git 元数据，因此用实际文件指纹定位版本，不虚构提交号。安装器只接受精确匹配的 turn hook；不匹配时在写配置前停止。

## 生命周期

```mermaid
flowchart LR
  A[宿主验证真人身份] --> B[on_turn_start]
  B --> C[原文持久入队]
  B --> D[确定性常驻状态更新]
  C --> E[后台 Curator]
  E --> F[事实版本与原 ES 引擎]
  F --> G[outbox 与检索索引]
  D --> H[prefetch 每轮注入]
  G --> H
  H --> I[Hermes 主模型]
  I --> J[sync_turn 仅归档]
  K[宿主真实送达回执] --> L[delivered revision 核验后强化]
```

提供标准 `MemoryProvider`：initialize、on_turn_start、prefetch、sync_turn、on_session_switch、on_pre_compress、工具 schema/dispatch、recall_status、shutdown。工具只有只读的 `moyuan_recall`，身份不接受模型传参。

`initialize` 使用宿主传入的 `hermes_home`，每实例持有自己的连接配置；群内每轮从 `author_id` 取当前发言人。`gateway_session_key` 存在时用于稳定频道身份，换 session 不重置关系。没有稳定频道时退回 session 隔离，宁可暂时不跨会话共享，也不猜测属于同一人。群聊缺少 author 时拒绝个人记忆访问。CLI 使用当前 profile 下的 `local-user`；subagent/cron/flush 不记成人类对话。

## 原生存储替换

安装器合并现有配置中的以下三项，保留其他键的语义：

```yaml
memory:
  provider: moyuan
  memory_enabled: false
  user_profile_enabled: false
```

不要设置 `skip_memory=True`，它会连外部 provider 一起跳过。要使用 `moyuan_recall`，保留 `memory` toolset；禁用原生两个存储开关，不等于禁用整个 memory toolset。此区别已按本地 SDK 源码核对。

原始 `MEMORY.md`、`USER.md` 不删除、不覆盖、不自动重标成真人证据。已有原生历史如需迁入，应先核对每段的归属、原话与是否过期，再经受信宿主输入或管理员整理器审核；不能把模型旧总结直接提升为个人关系事实。

## 为什么有一个兼容补丁

Hermes 的 `_memory_turn_start_and_prefetch` 原本跳过 trivial prompt，且会吞掉 prefetch 异常。普通检索可以这样降级，但“ok”这一轮也可能必须知道用户的禁区。

补丁只把这一处调用改为 `prefetch_for_turn`：

1. 墨渊声明 `requires_every_turn_context=True`，短消息和空文本轮也读取状态。
2. 未启用墨渊的 profile 保持原来的短消息检索策略。
3. 配置选了墨渊但 provider 初始化失败、读取失败或超时时，不允许悄悄省略常驻状态继续本轮。
4. 不向静态 system prompt 塞入动态召回内容，保持 Hermes 自身的前缀缓存约定。

核心模块返回“状态在前、叙事在后”的完整文本。Hermes 适配使用其现有当前用户消息参考区（API content sidecar），**没有宣称将状态插入整个 system prompt 的首部**；最新状态优先规则由 provider 的静态提示说明。这是为保持宿主布局与缓存兼容做的明确取舍。

## 仍由宿主掌握的两处边界

- Provider 能记录进入 `on_turn_start` 的人类消息，包括生成中断/没有最终回复的轮次。平台在触发 Hermes 之前过滤掉的群消息，不会凭空出现在 provider 中；若也需整理，应在你的认证后入站回调调用 `MemoryService.ingest`，示例见 `examples/host_adapter.py`。不要用 gateway 的 500 字摘要 hook 假装保存了完整原文。
- `sync_turn` 表示回复生成完成，不证明平台送达。因此本适配不会自动做“成功使用 +1”。你的发送层拿到真实 receipt 后调用 `MemoryService.delivered`。模型工具拿不到这项权限。

这两处保留为通用宿主接口；历史本地 SDK 测试覆盖过后者的保守行为。当前版本是否实际执行 SDK 测试，以 VERIFICATION.md 的逐项跳过说明及 test-run.log 为准；本次未改造线上平台入口/发送层。

## 安装、静态检查、回滚

在 Hermes Python 环境安装 wheel，按 README 执行安装命令。`hermes-install` 默认只输出路径与前后指纹，`--apply` 才保存备份并修改。修改三处：profile 的 config.yaml、Hermes 的 turn_context.py、profile 的 plugins/moyuan/__init__.py。

配置写入会规范化 YAML 排版，原文件字节保存在 `<profile>/moyuan-backups/<时间>/`。安装中途失败会恢复已经修改的文件。恢复命令：

```text
python -m moyuan hermes-rollback --manifest <安装输出的manifest绝对路径>
```

回滚先核对所有文件的安装后哈希；若用户之后改过配置，停止而不覆盖新修改。回滚不删除墨渊数据库。切回原生模式后，它仍保留，可再次使用。

`doctor` 是配置与补丁检查，不是线上健康证明。真实上线还应在目标实例核对 provider 启动、凭据、一次实际上下文与平台回复；本交付没有执行真实消息发送。

2.2.1 支持从原始 Hermes 挂钩、墨渊 2.1 或 2.2 的完整已知挂钩迁移到不带版本号的稳定标记。只接受唯一完整匹配；残缺、重复或未知实现拒绝自动修改。`doctor` 可识别旧版并报告 `hook_migration_available`；迁移保留原有 CRLF 格式，回滚逐字节恢复原文件。
