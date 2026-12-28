# magpie-plugin-Pirten-compact

## About this fork

Forked from [wtz44/magpie-plugin-Pirten-compact](https://github.com/wtz44/magpie-plugin-Pirten-compact).

Changes made in this fork:

- Lowered the minimum Python requirement to Python 3.7+.
- Fixed same-task automatic context handoff for WorkBuddy and other agents, so the handoff continues within the same client task/session without starting a new one.

为 Pirten 的 GPT-6.3 Astra 提供 Responses 上下文交接，并附带 T3 Code 本地转发入口。其他模型和已有供应商配置保持原样。

## 在 Magpie 里使用

需要 Magpie 和 Python 3.7+。Windows 默认寻找 `python`，其他系统寻找 `python3`。找不到时，在 Magpie 插件设置中把 `python` 设为解释器的完整路径。

```sh
magpie plugin add github:kkstone/magpie-plugin-Pirten-compact
magpie plugin login pirten-compact
```

用 Pirten API key 登录，在 Magpie 的 Agent 页面为 Codex 选择 **`pirten-compact/gpt-6.3-astra`**。同一个 `pirten-compact` 供应商可添加多个 Pirten 账号，由 Magpie 负责选择线路和故障切换。插件不会接管原有 `pirten` 供应商。若要让一个 Magpie 路由组统一选线，请将压缩线路添加到该组，直接指向原供应商的线路仍按原行为运行。

## 让 T3 Code 使用同一条线路

安装并登录上述 Magpie 插件。在 Magpie 中新建一个仅允许 `pirten-compact/gpt-6.3-astra` 的网关 key。下载此仓库或解包发行文件，然后在项目目录运行以下命令。

```sh
python runtime/bridge.py --relay
```

Linux/macOS 可将命令中的 `python` 换为 `python3`。命令会用隐藏输入提示分别输入 T3 本地 API key 和刚建的 Magpie 网关 key。无人值守运行时可由自己的凭据管理器注入 `PIRTEN_COMPACT_T3_KEY` 与 `PIRTEN_COMPACT_T3_MAGPIE_KEY`。两者需要不同。插件随 Magpie 请求启动，T3 转发进程需手动启动。

| T3 Code / Codex Free 实例的设置 | 值 |
| --- | --- |
| OpenAI Responses base URL | `http://127.0.0.1:18742/codex/v1` |
| API key | 启动 T3 转发时使用的本地 API key |
| 模型 | `pirten/gpt-6.3-astra` |
| 续聊方式 | 客户端在 `input` 回放历史 |

默认 Magpie 网关端口为 `3425`。可用 `--gateway-port` 和 `--port` 分别修改 Magpie 和转发监听端口。此入口仅监听本机，兼容 `/codex/v1/models` 和 `/codex/v1/responses`，与既有 `18741` 转发服务独立。它不会改写 T3 Code 配置，也不会提供原转发器的其他模型。

## 触发条件和数据范围

- 面向客户端的模型窗口仍为 872,000 token，但自动交接按 Pirten 官方的单次输入 **250,000 token 上限**和 **180K–200K token 交接区间**执行：输入估算达到 **190,000 token**，或当前上游分段已收到 **78 次成功响应**时，下一次请求使用新的上游会话 ID。轮次触发时，第 **79 次模型请求**会交接（处于 70–80 次调用的目标区间内）；78 次留出了距 100 轮上限的余量，有工具调用时一次用户消息可能产生多次模型请求。上下文触发会先于 250K 上限和 100 轮上限发生，避免整段会话被上游拒绝后无法继续。
- 交接在后台完成，编程工具中仍显示原来的同一个会话、同一个任务；不会新建任务，也不会更换客户端会话 ID。上游收到历史交接、客户端指令、工具定义及最近的原始消息。完整的调用和输出尽量成对保留。明确的上下文或轮数拒绝，若尚未向客户端发送任何回复，可以在新分段再尝试一次。其他错误交给 Magpie 处理。
- 默认用本地摘录交接。若愿意将历史摘录交给 KEY RUO，可向 **Magpie 插件宿主**注入 `PIRTEN_COMPACT_KEYRUO_KEY`，重启插件宿主后生效。模型摘要只会请求 `https://api.keyruo.com/v1/responses` 上的 `gpt-6.3-astra`，不带 Codex 系统提示词、工具定义、Pirten key 或 Magpie key。摘录含任务和工具输出片段，过滤规则无法识别所有敏感信息。请仅对允许共享给 KEY RUO 的会话启用。KEY RUO 不可用时仍使用本地摘录。
- 计量默认结合上游已报告的使用量和本地估算。可选的 `tiktoken` 与本地 `o200k_base` 词表可提高估算精度。运行时不下载词表。`PIRTEN_COMPACT_ENCODING_DIR` 可指向预先准备的词表目录。
- 历史和会话状态仅保留在插件进程内存中，重启后按客户端回放重建计数。Magpie 提供的 `X-Magpie-Session` 是优先使用的稳定会话 ID，并配合子代理头隔离并行任务；直接由 OpenCode 加载时由 `chat.headers` 写入同一标识。其他客户端仍可使用自身的会话头或 `prompt_cache_key`；若客户端完全没有发送任何会话标识，插件会按对话首条真实用户消息生成稳定作用域，仍可正常累计轮次并触发交接，不会因此跳过交接。只有 `previous_response_id` 或 `conversation` 的服务端续聊无法安全交接。本地不会读取 Magpie 或 T3 的账号文件及历史记录。
- 运行 `npm test` 可执行本地回归测试（Python 3.7+ / Node.js）：覆盖 78 次成功响应后的第 79 次请求自动交接、190K 上下文提前交接、无任何会话头时按对话首条消息归属并交接、单任务会话连续性、子代理隔离，以及 Magpie 会话头仅在本地使用、不转发给供应商。

首版未运行 Pirten、KEY RUO 或 T3 Code 的端到端在线测试。安装方式见 [Magpie 插件文档](https://usemagpie.ai/docs/plugins)。
