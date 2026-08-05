# memo

`memo` 现在的主形态是一个 **上下文记忆内核 + LangGraph 可观察 Demo**。

- 库核心负责 `capture / recall / extract_l1 / build_l2 / persona`
- `demo/` 提供 Streamlit 本地观察台
- 页面里可以直接跑真实对话，并实时看记忆命中、最终注入文本、后台任务和数据库快照

当前对齐 `TencentDB-Agent-Memory` 时只关注主要能力：`L0/L1/L2/L3` 分层、L2 场景演化、分层 recall + drill-down、渐进式 pipeline、白盒投影。  
gateway、cleanup、diagnostic export、runbook 这类能力只是辅助工具，不是当前主线。

## 当前主结构

- `app/memo`
  - 记忆业务核心：L0 capture、L1/L2/L3 沉淀、recall、pipeline
- `app/adapters`
  - LangGraph / host 等外部接入适配层，只调用 memo，不定义记忆语义
- `app/ops`
  - CLI、生命周期、诊断与回滚等边缘运维能力
- `app/db`
  - SQLAlchemy 模型、session、迁移基座
- `app/integrations`
  - LLM / Embedding / Milvus / Redis / RQ 等集成层
- `app/workers`
  - RQ worker 与后台任务
- `demo`
  - Streamlit 页面、真实 LangGraph demo graph、样例与调试读取层
- `tests`
  - 单测与真实对话回放测试
- `alembic`
  - 数据库迁移

## 设计与路线图

- [CAPTURE_DESIGN.md](CAPTURE_DESIGN.md)：说明 event-first capture、附件真源、幂等和审计边界。
- [RETRIEVAL_DESIGN.md](RETRIEVAL_DESIGN.md)：说明 recall 路由、混合检索、SQL 回表和分层注入。
- [TENCENTDB_ALIGNMENT_TARGETS.md](TENCENTDB_ALIGNMENT_TARGETS.md)：只记录当前项目要复刻的 Tencent 主功能，不把所有小工具都列成目标。
- [OPERATIONS_RUNBOOK.md](OPERATIONS_RUNBOOK.md)：可选排障资料，不属于当前记忆主链。

## 快速开始

1. 安装依赖

```bash
pip install -r requirements.txt
```

2. 配置 `.env`

把 `.env.example` 复制为 `.env`，填好 MySQL、Redis、LLM 等本地配置。

3. 运行数据库迁移

```bash
alembic upgrade head
```

4. 启动 RQ worker

```bash
python -m app.workers.worker
```

5. 启动 Streamlit 观察台

```bash
streamlit run demo/streamlit_app.py
```

## 外部 LangGraph 项目接入示例

如果你不想用 Streamlit，只想在自己的 LangGraph agent 里接入 memo，可以看：

- `examples/external_langgraph_agent.py`

它展示了最小链路：

```text
LangGraphMemoAdapter.before_model_state()
-> 外部 agent 自己的 model 节点
-> adapter.build_capture_node()
-> adapter.build_extract_node()
```

直接运行示例：

```bash
python examples/external_langgraph_agent.py --user-id demo-user --message "你记得我的协作偏好吗？"
```

这条示例链路不依赖 `demo/streamlit_app.py`，用于证明 `memo` 可以作为外部 Python / LangGraph 项目的记忆内核。

`examples/host_adapter_gateway.py` 只是可选 sidecar 示例，不是当前主功能。

## MCP 接入

`memo` 提供一个基于 Streamable HTTP 的 MCP Server，让其他 Agent 不必 import Python 包也能使用记忆主链。默认只监听本机 `127.0.0.1:8000`，MCP 端点是 `http://127.0.0.1:8000/mcp`。

完整的参数、返回结构、调用示例、重试规则和排错说明见 [memo MCP 使用手册](memo%20MCP%20使用手册.md)。

先启动独立的 MCP Server：

```bash
memo-mcp
# 或源码方式
python -m app.adapters.mcp_server
```

### Server 监听地址

MCP Server 的完整地址由 `host + port + path` 组成。默认值是：

| 配置 | 默认值 | 含义 |
|---|---|---|
| `MEMO_MCP_HOST` / `--host` | `127.0.0.1` | Server 监听网卡；本机开发保持这个值。 |
| `MEMO_MCP_PORT` / `--port` | `8000` | Server 监听端口。 |
| `MEMO_MCP_PATH` / `--path` | `/mcp` | Streamable HTTP MCP 路径。 |

例如，把 Server 改到 `http://127.0.0.1:8765/mcp`：

```bash
python -m app.adapters.mcp_server --host 127.0.0.1 --port 8765 --path /mcp
```

或用环境变量：

```bash
MEMO_MCP_HOST=127.0.0.1 \
MEMO_MCP_PORT=8765 \
MEMO_MCP_PATH=/mcp \
python -m app.adapters.mcp_server
```

### Demo 连接地址

Demo 不读取上述三个 Server 监听变量；它通过单个 `MEMO_MCP_URL` 连接 Server。该值必须与前一节拼出的完整地址一致：

```bash
# 终端一：启动 Server
python -m app.adapters.mcp_server --host 127.0.0.1 --port 8765 --path /mcp

# 终端二：Demo 连接相同 URL
MEMO_MCP_URL=http://127.0.0.1:8765/mcp streamlit run demo/streamlit_app.py
```

如果 Server 使用默认 `127.0.0.1:8000/mcp`，则可省略 `MEMO_MCP_URL`。

首版只开放 5 个工具：

- `memo_before_turn(user_id, session_id, message, request_id?, turn_id?, run_id?, event_id?, dedupe_key?)`：模型调用前保存用户消息并执行 recall，返回 `context_key`、`model_input` 和记忆召回结果；业务 key 会被原样回显，便于调用方审计。
- `memo_after_turn(context_key, assistant_output, request_id?, event_id?, dedupe_key?)`：保存模型最终回答并完成本轮；成功后 `context_key` 失效。
- `memo_memory_search(user_id, query, session_id?, limit=5)`：搜索 L1 长期记忆。
- `memo_conversation_search(user_id, query, session_id?, limit=8)`：搜索 L0 原始对话证据。
- `memo_drill_down_memory(user_id, memory_id)`：从 L1 记忆下钻到原始事件和附件证据。

事件防重 key 契约：

| Key | 生成方 | 用途 |
|---|---|---|
| `request_id` | 外部 Agent / Demo 应生成 | 表示同一次外部请求；网络重试或 UI 重试必须复用。 |
| `turn_id` | 外部 Agent / Demo 应生成 | 表示一轮 user -> recall -> assistant；默认 dedupe_key 依赖它。 |
| `run_id` | 外部 Agent / Demo 应生成 | 表示一次 Agent 执行链路，主要用于审计和串联 tool/error。 |
| `event_id` | 外部 Agent / Demo 应为每条事件生成 | 表示单条 L0 事件，适合事件级重放；用户消息和助手消息必须使用不同值。 |
| `dedupe_key` | 外部 Agent / Demo 应为每类事件生成 | 表示同一 turn 内同类事件的防重键；用户消息和助手消息必须使用不同值。 |
| `content_hash` | memo 生成 | 只做内容指纹和索引一致性诊断，不自动阻止写入。 |
| `context_key` | MCP Server 生成 | 只在 `before_turn -> after_turn` 之间找回临时上下文，不作为入库防重键。 |

`request_id / turn_id / run_id / event_id / dedupe_key` 的所有权属于外部 Agent。它们出现在 MCP 返回中只是回显实际落库值（兼容旧调用方未传 key 时也能知道 memo 的兜底值），不是要求 Agent 使用 memo 生成的值。Streamlit Demo 已始终全量传入用户、助手和错误事件所需的业务 key；只有 `context_key` 必须由 memo MCP Server 创建。

L0 事件防重优先级固定为：`event_id` -> `request_id + user_id + session_id + event_type` -> `user_id + session_id + turn_id + event_type + dedupe_key`。相同文本但不同 `request_id/turn_id` 会被视为用户主动发送的两轮，不会因为 `content_hash` 相同而被误杀。

其他 Agent 的通用 Streamable HTTP 配置示例：

```json
{
  "mcpServers": {
    "memo": {
      "url": "http://127.0.0.1:8000/mcp"
    }
  }
}
```

推荐调用顺序：

```text
memo_before_turn -> Agent 使用 model_input 调模型
                 -> 可选 memory/conversation search + drill-down
                 -> memo_after_turn
```

Streamlit Demo 固定使用 `MCP Streamable HTTP`，不再提供 Python 直连开关。启动 Demo 前必须先启动上面的 MCP Server；Demo 默认连接 `http://127.0.0.1:8000/mcp`，也可以通过 `MEMO_MCP_URL` 指定其他地址。每轮会通过真实协议完成初始化、`list_tools`、生命周期调用和主动查询；右侧“LangGraph 状态”会展示工具参数、结果、耗时和协议错误。当前 MCP v1 Demo 只支持文本对话，暂不开放附件 capture。

启动顺序：

```bash
# 终端一：MCP Server（默认 http://127.0.0.1:8000/mcp）
python -m app.adapters.mcp_server

# 终端二：Streamlit Demo
MEMO_MCP_URL=http://127.0.0.1:8000/mcp streamlit run demo/streamlit_app.py
```

当前默认配置只面向同机可信 Agent，没有鉴权。远程部署前必须使用 HTTPS 和认证，把 `user_id` 与认证身份绑定，不能继续信任模型传入的用户标识；同时需要把 `context_key` 状态外置到 Redis/数据库，才能安全支持多 worker。

## CLI 最小入口

安装为包后可以直接用 `memo` 命令；本地源码运行也可以用 `python -m app.ops.cli`。

当前最常用的是这些主链命令：

```bash
python -m app.ops.cli check
python -m app.ops.cli config
python -m app.ops.cli migrations
python -m app.ops.cli worker
python -m app.ops.cli pipeline-status --user-id demo-user --session-id demo-session
python -m app.ops.cli recover --user-id demo-user --session-id demo-session
python -m app.ops.cli pipeline-retry --user-id demo-user --session-id demo-session --stage l2
python -m app.ops.cli pipeline-retry --user-id demo-user --session-id demo-session --stage l2 --execute
python -m app.ops.cli persona-status --user-id demo-user
python -m app.ops.cli scenario-rollback --user-id demo-user --session-id demo-session --snapshot-path /tmp/memo/snapshots/scenarios/demo-user/xxx.json
python -m app.ops.cli persona-rollback --user-id demo-user --session-id demo-session --snapshot-path /tmp/memo/snapshots/personas/demo-user/xxx.json
python -m app.ops.cli playback --user-id playback-user --session-id playback-session
python -m app.ops.cli playback --user-id playback-user --session-id playback-session --execute
```

说明：

- `config` 只输出脱敏配置摘要，API key 只显示是否已配置。
- `migrations` 只检查 Alembic 当前版本和代码 head，不会自动执行迁移。
- `pipeline-status` 只读展示当前 session 的 L1/L2/L3 checkpoint 和阶段状态，适合先判断卡在哪一层。
- `recover` 默认只检查 shutdown flush / pipeline recovery 状态，不改任务；加 `--execute` 才会触发 active flush，加 `--wait` 可等待收口。
- `pipeline-retry` 默认只预览指定 L1/L2/L3 阶段会入队什么任务；加 `--execute` 才会真正重试该阶段。
- `persona-status` 只读展示当前 L3 persona、漂移信号和最近 review 状态。
- `scenario-rollback` 默认只预览从 snapshot 恢复 L2 场景块的影响；加 `--execute` 才会覆盖当前场景块、重建投影并写入回滚审计事件。
- `persona-rollback` 默认只预览从 snapshot 恢复 L3 persona 的影响；加 `--execute` 才会写入新的 active persona 版本并记录回滚审计事件。
- `playback` 默认 dry-run 并写入质量历史；加 `--execute` 才会跑真实回放；`playback-history` 只读查看长期质量趋势。

其他命令，例如 `export-diagnostic / cleanup / archive / reindex / runbook / preflight / host-contract`，先视为可选辅助能力；它们不是当前对齐 Tencent 的主要实现功能。

## 你会看到什么

- 左侧聊天区
  - 真实 LangGraph 对话
  - LLM 流式输出
  - 只读记忆测试问题库
- 右侧观测区
  - LangGraph 当前 state
  - Recall 命中的 L1/L2/Persona
  - 最终注入给模型的 `model_input`
  - `memo_tasks`
  - `memo_pipeline_states`
  - 最新 `conversations / memories / scenarios / personas`

## 真实测试

基础测试：

```bash
pytest -q
```

真实多轮 LLM 回放测试：

```bash
RUN_REAL_E2E_TEST=1 pytest -q tests/test_langgraph_e2e_real.py -s
```

如果你要强制切到 DeepSeek，可在命令前临时覆盖：

```bash
OPENAI_BASE_URL=https://api.deepseek.com/v1 OPENAI_MODEL=deepseek-chat RUN_REAL_E2E_TEST=1 pytest -q tests/test_langgraph_e2e_real.py -s
```
