# memo MCP 使用手册

本文是当前 `memo` 项目的 MCP 接入说明。它面向要把 memo 当作“外部记忆服务”使用的 Agent 开发者，说明实际暴露的工具、每个参数的语义、返回结果、完整调用顺序和重试规则。

当前实现使用 **Streamable HTTP**，不是 stdio：MCP Server 是一个独立 HTTP 进程，外部 Agent 通过 URL 建立 MCP 会话。

---

## 1. memo MCP 能做什么

当前 MCP Server 只暴露五个面向普通 Agent 的工具：

| 工具 | 类型 | 用途 |
|---|---|---|
| `memo_before_turn` | 写入 + 召回 | 保存用户消息，召回记忆，生成给模型的 `model_input`。 |
| `memo_after_turn` | 写入 + 流水线 | 保存最终助手回答，完成本轮，并触发现有记忆流水线。 |
| `memo_memory_search` | 只读查询 | 主动搜索 L1 长期记忆。 |
| `memo_conversation_search` | 只读查询 | 主动搜索 L0 历史对话证据。 |
| `memo_drill_down_memory` | 只读查询 | 从一条 L1 记忆回溯其 L0 原始事件和附件证据。 |

它**不**暴露 cleanup、rollback、reindex、pipeline retry、persona review 等管理能力；这些功能不应交给普通 Agent。

---

## 2. 启动与连接

先进入项目目录并激活项目环境：

```bash
cd /Users/weijiaxin/Documents/pythonwork/mymemo/memo
conda activate mymemo
```

首次或模型变更后执行迁移：

```bash
alembic upgrade head
```

启动 MCP Server：

```bash
python -m app.adapters.mcp_server --host 127.0.0.1 --port 8765 --path /mcp
```

此时 MCP URL 为：

```text
http://127.0.0.1:8765/mcp
```

Server 监听地址由下列三项组成：

| 参数 | 环境变量 | 默认值 | 作用 |
|---|---|---|---|
| `--host` | `MEMO_MCP_HOST` | `127.0.0.1` | 监听网卡地址。 |
| `--port` | `MEMO_MCP_PORT` | `8000` | 监听端口。 |
| `--path` | `MEMO_MCP_PATH` | `/mcp` | MCP HTTP 路径。 |

外部 Agent 或 Demo 连接时使用完整 URL。Streamlit Demo 的配置示例：

```bash
MEMO_MCP_URL=http://127.0.0.1:8765/mcp streamlit run demo/streamlit_app.py
```

> 当前服务默认只适用于同机可信环境，没有认证机制。不要直接用 `0.0.0.0` 将它暴露到公网；远程部署必须补 HTTPS、认证，并把 `user_id` 绑定到认证身份。

---

## 3. 调用模型与 memo 的边界

memo 是记忆服务，不是模型运行时。职责划分如下：

| 外部 Agent 负责 | memo 负责 |
|---|---|
| 用户身份、会话身份和业务 Key | L0 事件写入与幂等判断 |
| 调用 LLM、工具编排、流式输出 | 记忆召回、`model_input` 拼装 |
| 同一次请求的重试策略 | 助手回答落库、L1/L2/L3 后台流水线 |
| 生成最终回答 | 长期记忆/历史对话查询和证据下钻 |

`context_key` 是唯一例外：它只能由 memo MCP Server 创建，用于关联一次 `memo_before_turn` 和随后的 `memo_after_turn`。它是临时运行时句柄，不是业务 ID，不应入库、更不能由 Agent 自己伪造。

一轮标准流程：

```text
Agent 生成业务 Key
        |
        v
memo_before_turn(user message + user event Key)
        |
        +--> memo: 写 user_message、recall、返回 context_key 和 model_input
        |
        v
Agent 将 model_input 交给自己的 LLM
        |
        +--> 可选：memory_search / conversation_search / drill_down_memory
        |
        v
memo_after_turn(context_key + assistant output + assistant event Key)
        |
        +--> memo: 写 assistant_message、完成 turn、调度记忆流水线
```

---

## 4. 业务 Key 与幂等

### 4.1 Key 的所有权

新接入的外部 Agent 应自行生成并传入以下业务 Key。memo 仍会在旧调用方漏传时生成兼容默认值，但这只是兼容模式，不应作为新 Agent 的常规依赖。

| Key | 由谁生成 | 传给哪个工具 | 语义 |
|---|---|---|---|
| `user_id` | 外部 Agent | 全部有用户范围的工具 | 用户隔离范围；必传。 |
| `session_id` | 外部 Agent | `before_turn`、两个搜索工具 | 会话隔离范围；`before_turn` 必传。 |
| `request_id` | 外部 Agent | `before_turn`、`after_turn` | 同一次外部请求的稳定标识；重试必须复用。 |
| `turn_id` | 外部 Agent | `before_turn` | 一轮 `user → recall → assistant` 的逻辑分组。 |
| `run_id` | 外部 Agent | `before_turn` | 一次 Agent 执行链路的审计标识。 |
| `event_id` | 外部 Agent | `before_turn`、`after_turn` | 单条事件的唯一 ID；用户与助手事件必须不同。 |
| `dedupe_key` | 外部 Agent | `before_turn`、`after_turn` | 同一 turn 中、同事件类型的防重键；用户与助手事件必须不同。 |
| `context_key` | **memo MCP Server** | `after_turn` | before/after 间的临时上下文句柄。 |

一个推荐的外部 Key 方案：

```text
submission = 9d27...              # 一次 UI 提交或 Agent 请求
request_id = agent-request:{submission}
turn_id    = agent-turn:{submission}
run_id     = agent-run:{submission}

user event:
  event_id   = agent-event:user:{submission}
  dedupe_key = user_input:{turn_id}

assistant event:
  event_id   = agent-event:assistant:{submission}
  dedupe_key = assistant_final:{turn_id}
```

### 4.2 memo 的防重优先级

L0 事件写入按以下顺序防重：

1. 同一个 `event_id`：返回已有事件。
2. 同一个 `user_id + session_id + event_type + request_id`：返回已有事件。
3. 同一个 `user_id + session_id + turn_id + event_type + dedupe_key`：返回已有事件。
4. `content_hash` 只用于内容指纹和诊断，**不会**自动阻止写入。

因此，“网络重试同一次请求”和“用户又发送了一遍相同文本”不同：

| 场景 | Key 做法 | 结果 |
|---|---|---|
| 网络/UI 重试 | 复用同一整组业务 Key | 不重复写事件。 |
| `after_turn` 写入失败后重试 | 复用原 `context_key` 和助手事件 Key | 可继续写入，不重复写成功过的事件。 |
| 用户主动再次发送同一句话 | 生成新的整组业务 Key | 视为新一轮，正常写入。 |

### 4.3 `key_sources` 怎么看

`before_turn` 和 `after_turn` 都会返回 `key_sources`。它仅用于解释 Key 的来源：

| 值 | 含义 |
|---|---|
| `external_agent` | 本次由调用 Agent 显式传入。 |
| `memo_compatibility_default` | 调用方未传，memo 为兼容旧接入生成。 |
| `not_provided` | 该字段既未传入，也没有对应落库值。 |
| `memo_mcp_server` | 仅用于 `context_key`，由 MCP Server 创建。 |

---

## 5. 工具契约

### 5.1 `memo_before_turn`

在调用模型**之前**调用。它会同步保存用户消息、执行 recall，并返回可以直接送进 LLM 的 `model_input`。

#### 参数

| 参数 | 类型 | 必填 | 说明 |
|---|---:|:---:|---|
| `user_id` | `string` | 是 | 当前用户 ID。 |
| `session_id` | `string` | 是 | 当前会话 ID。 |
| `message` | `string` | 是 | 原始用户输入。 |
| `request_id` | `string` | 新接入应传 | 用户消息所属外部请求 ID。 |
| `turn_id` | `string` | 新接入应传 | 当前对话轮次 ID。 |
| `run_id` | `string` | 新接入应传 | 当前 Agent 执行链路 ID。 |
| `event_id` | `string` | 新接入应传 | **用户消息事件** ID。 |
| `dedupe_key` | `string` | 新接入应传 | **用户消息事件**防重键，例如 `user_input:{turn_id}`。 |

#### 调用示例

```json
{
  "user_id": "u-1001",
  "session_id": "s-20260729",
  "message": "我以后希望回答更简洁。",
  "request_id": "agent-request:9d27",
  "turn_id": "agent-turn:9d27",
  "run_id": "agent-run:9d27",
  "event_id": "agent-event:user:9d27",
  "dedupe_key": "user_input:agent-turn:9d27"
}
```

#### 主要返回字段

| 字段 | 说明 |
|---|---|
| `context_key` | 后续 `memo_after_turn` 必传的临时句柄。 |
| `model_input` | memo 拼接召回信息后的模型输入；外部 Agent 应将它交给 LLM。 |
| `recall` | 完整召回结果，便于 Agent 解释、观测或调试。 |
| `recalled_memory_ids` | 命中的 L1 长期记忆 ID 列表。 |
| `recalled_scenario_ids` | 命中的 L2 场景 ID 列表。 |
| `recalled_persona_ids` | 命中的 L3 Persona ID 列表。 |
| `recall_trace_path` | 如果生成了召回 trace，返回对应路径。 |
| `user_record` | 刚写入或幂等命中的用户事件记录。 |
| `user_id`、`session_id`、`request_id`、`turn_id`、`run_id`、`event_id`、`dedupe_key` | 实际使用/落库的关联值，用于审计和兼容旧调用方。 |
| `key_sources` | 每个 Key 的来源说明，见 4.3。 |

`recall` 中常用字段包括：`recalled_memories`、`recalled_scenarios`、`recalled_persona`、`recalled_summaries`、`recalled_conversations`、`memory_context_text`、`persona_context_text`、`scenario_context_text`、`recall_route`、`recall_quality` 和 `recall_trace`。

---

### 5.2 `memo_after_turn`

在 LLM 产生**最终助手回答**后调用。调用成功后，`context_key` 会立即失效；再次使用会得到“未知或已完成的 context_key”错误。

#### 参数

| 参数 | 类型 | 必填 | 说明 |
|---|---:|:---:|---|
| `context_key` | `string` | 是 | 来自同一轮 `memo_before_turn` 的返回值。 |
| `assistant_output` | `string` | 是 | LLM 最终回答全文，而不是单个流式 token。 |
| `request_id` | `string` | 新接入应传 | 与本轮用户消息相同的外部请求 ID。 |
| `event_id` | `string` | 新接入应传 | **助手消息事件** ID，不能复用用户事件 ID。 |
| `dedupe_key` | `string` | 新接入应传 | **助手消息事件**防重键，例如 `assistant_final:{turn_id}`。 |

#### 调用示例

```json
{
  "context_key": "ctx-2d39f...",
  "assistant_output": "好的，后续我会尽量简洁地回答。",
  "request_id": "agent-request:9d27",
  "event_id": "agent-event:assistant:9d27",
  "dedupe_key": "assistant_final:agent-turn:9d27"
}
```

#### 主要返回字段

| 字段 | 说明 |
|---|---|
| `completed` | `true` 表示助手事件成功写入且本轮已完成。 |
| `context_key` | 本次已完成的上下文句柄；只用于审计，不能再次调用。 |
| `event_id`、`event_sql_id`、`event_type`、`status` | 助手事件的落库信息。 |
| `conversation_id` | 助手消息投影出的对话记录 ID。 |
| `extract_job_id` | 若本轮触发了后台 L1 提取，返回任务 ID；可能为 `null`。 |
| `request_id`、`turn_id`、`run_id`、`dedupe_key` | 实际落库的关联字段。 |
| `key_sources` | 外部传入还是兼容默认生成。 |

#### 失败与重试

- 如果 `after_turn` 在保存助手消息时失败，Server 会保留 `context_key`，可以用**同一个** `context_key` 和助手事件 Key 重试。
- 如果已经成功，再次调用同一个 `context_key` 会报错；这是正常的生命周期保护。
- 如果 Server 进程重启，进程内的 `context_key` 映射会丢失；当前版本不能跨 Server 重启继续 `after_turn`。

---

### 5.3 `memo_memory_search`

主动查询 L1 长期记忆，适合自动 recall 的上下文不够时由 Agent 追加检索。

#### 参数

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|---|---:|:---:|---:|---|
| `user_id` | `string` | 是 | — | 用户范围。 |
| `query` | `string` | 是 | — | 检索关键词或问题。 |
| `session_id` | `string` | 否 | `null` | 指定时只查该会话关联的记忆；省略则查该用户范围。 |
| `limit` | `integer` | 否 | `5` | 返回条数上限；最小会被归一为 1。 |

#### 返回结构

```json
{
  "tool": "memo_memory_search",
  "query": "写作偏好",
  "user_id": "u-1001",
  "session_id": "s-20260729",
  "count": 1,
  "items": [
    {
      "memory_id": 12,
      "memory_type": "preference",
      "content": "用户偏好简洁回答。",
      "priority": 80,
      "source_refs": {"event_ids": [101]}
    }
  ]
}
```

每个 `items[]` 还可能包含 `session_id`、`user_id`、`scene_hint`、`scene_reason`、`created_at` 和 `updated_at`。拿到 `memory_id` 后可调用 `memo_drill_down_memory` 回查证据。

---

### 5.4 `memo_conversation_search`

主动查询 L0 历史对话证据，适合回答“用户以前原话怎么说”“这句话在哪一轮出现过”。

#### 参数

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|---|---:|:---:|---:|---|
| `user_id` | `string` | 是 | — | 用户范围。 |
| `query` | `string` | 是 | — | 检索关键词或问题。 |
| `session_id` | `string` | 否 | `null` | 指定时优先在该会话内检索；省略时按用户范围回退查询。 |
| `limit` | `integer` | 否 | `8` | 返回条数上限；最小会被归一为 1。 |

#### 返回结构

```json
{
  "tool": "memo_conversation_search",
  "query": "简洁回答",
  "user_id": "u-1001",
  "session_id": "s-20260729",
  "count": 1,
  "items": [
    {
      "conversation_id": 33,
      "event_id": "agent-event:user:9d27",
      "turn_id": "agent-turn:9d27",
      "role": "user",
      "content": "我以后希望回答更简洁。",
      "attachment_refs": []
    }
  ]
}
```

`items[]` 的完整字段还包括 `session_id`、`user_id`、`created_at`；`content` 就是对话视图中可检索的文本，附件引用位于 `attachment_refs`。

---

### 5.5 `memo_drill_down_memory`

从一条 L1 记忆回溯其证据。它只接受当前用户范围内的 memory，因此不能通过猜测 ID 读取其他用户数据。

#### 参数

| 参数 | 类型 | 必填 | 说明 |
|---|---:|:---:|---|
| `user_id` | `string` | 是 | 当前用户范围。 |
| `memory_id` | `integer` | 是 | `memo_memory_search.items[].memory_id` 返回的 L1 记忆 ID。 |

#### 找不到时的返回

```json
{
  "tool": "memo_drill_down_memory",
  "found": false,
  "memory_id": 12,
  "user_id": "u-1001"
}
```

#### 找到时的主要返回字段

| 字段 | 说明 |
|---|---|
| `found` | 是否找到这条 memory。 |
| `memory` | L1 记忆完整内容与 `source_refs`。 |
| `source_events` | 支撑该记忆的 L0 原始事件列表。 |
| `source_attachments` | 支撑该记忆的附件列表。 |
| `next_drilldown.event_ids` | 后续可继续定位的事件 SQL ID。 |
| `next_drilldown.attachment_ids` | 后续可继续定位的附件公开 ID。 |

---

## 6. Python Agent 最小示例

项目使用官方 MCP Python SDK。以下示例展示真实 Streamable HTTP 协议调用：

```python
import asyncio

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


async def main() -> None:
    url = "http://127.0.0.1:8765/mcp"
    request_id = "agent-request:9d27"
    turn_id = "agent-turn:9d27"

    async with streamable_http_client(url) as (read_stream, write_stream, _):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # 可选：确认服务实际暴露的工具。
            tools = await session.list_tools()
            print([tool.name for tool in tools.tools])

            before = await session.call_tool(
                "memo_before_turn",
                {
                    "user_id": "u-1001",
                    "session_id": "s-20260729",
                    "message": "我以后希望回答更简洁。",
                    "request_id": request_id,
                    "turn_id": turn_id,
                    "run_id": "agent-run:9d27",
                    "event_id": "agent-event:user:9d27",
                    "dedupe_key": f"user_input:{turn_id}",
                },
            )

            # 官方 SDK 的结构化结果在 structuredContent；不同 client 可按自身 SDK 读取。
            payload = before.structuredContent
            model_input = payload["model_input"]
            context_key = payload["context_key"]

            # 这里替换成你自己的 LLM 调用。
            assistant_output = f"模型收到的输入：{model_input[:50]}..."

            await session.call_tool(
                "memo_after_turn",
                {
                    "context_key": context_key,
                    "assistant_output": assistant_output,
                    "request_id": request_id,
                    "event_id": "agent-event:assistant:9d27",
                    "dedupe_key": f"assistant_final:{turn_id}",
                },
            )


asyncio.run(main())
```

如果安装的 MCP SDK 版本使用旧名称，可把导入改为：

```python
from mcp.client.streamable_http import streamablehttp_client as streamable_http_client
```

---

## 7. 其他 Agent 框架的 MCP 配置

支持 Streamable HTTP 的 MCP Client 可配置为：

```json
{
  "mcpServers": {
    "memo": {
      "url": "http://127.0.0.1:8765/mcp"
    }
  }
}
```

框架完成工具发现后，建议在 Agent 提示词或编排逻辑中固定以下原则：

1. 收到用户输入时先调用 `memo_before_turn`。
2. 将返回的 `model_input` 作为本轮模型输入；其中已经包含当前用户输入和 memo 选择的记忆上下文。
3. 模型输出最终答案后必须调用 `memo_after_turn`。
4. 不要让模型自行构造 `context_key`。
5. 同一次重试务必复用原业务 Key；新用户消息必须生成新 Key。

---

## 8. 常见错误与排查

| 现象 | 原因 | 处理方式 |
|---|---|---|
| `ModuleNotFoundError: No module named 'mcp'` | 当前 Python 环境没有安装 MCP SDK。 | 在启动 Demo/Server 的同一环境执行 `pip install 'mcp>=1.27,<2'`。 |
| 连接失败或提示无法连接 Server | Server 未启动、端口不对，或 `MEMO_MCP_URL` 与 Server 地址不一致。 | 先启动 Server，核对 `host + port + path` 与 `MEMO_MCP_URL`。 |
| `unknown or completed context_key` | Key 写错、已成功完成、或 Server 重启后上下文丢失。 | 只使用本轮 before 返回的 key；成功后不要重复 after；Server 重启后重新发起本轮。 |
| 相同请求重复写入 | 重试时重新生成了业务 Key。 | 重试必须复用原 `request_id / turn_id / run_id / event_id / dedupe_key`。 |
| 用户连续发送相同文本却没有重复记录 | 外部错误复用了上一轮 Key。 | 每次真正的新消息都生成新的整组业务 Key。 |
| 搜索没有结果 | 当前用户/会话范围不对，或后台记忆提取尚未完成。 | 先用 `conversation_search` 查 L0 原话；确认 worker 正常运行后再查 L1。 |

后台记忆提取依赖 worker。若你需要观察 L1/L2/L3 是否持续生成，额外启动：

```bash
python -m app.workers.worker
```

---

## 9. 当前限制

- Server 的 `context_key -> HostTurnContext` 仅保存在当前 MCP Server 进程内；不支持跨重启、跨多实例继续 `after_turn`。
- 当前 MCP Server 没有认证和远程用户身份绑定，仅应服务同机可信 Agent。
- 首版只面向文本对话；Demo 的 MCP 路径暂未开放附件 capture。
- 查询工具只暴露 memory、conversation 和 memory 证据下钻；没有开放管理员操作。

后续若要公网或多 worker 部署，应先补齐 HTTPS、认证、`user_id` 绑定和 Redis/数据库化的 `context_key` 状态。
