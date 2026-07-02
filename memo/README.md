# memo

`memo` 现在的主形态是一个 **LangGraph 可观察演示项目**：

- 库核心负责 `capture / recall / extract_l1 / build_l2 / persona`
- `demo/` 提供 Streamlit 本地观察台
- 页面里可以直接跑真实对话，并实时看记忆命中、最终注入文本、后台任务和数据库快照

## 当前主结构

- `app/memo`
  - 记忆业务核心与 LangGraph 节点
- `app/db`
  - SQLAlchemy 模型、session、迁移基座
- `app/integrations`
  - LLM / Redis / RQ 等集成层
- `app/workers`
  - RQ worker 与后台任务
- `demo`
  - Streamlit 页面、真实 LangGraph demo graph、样例与调试读取层
- `tests`
  - 单测与真实对话回放测试
- `alembic`
  - 数据库迁移

以下目录不再作为主路径维护说明：

- `app/api`
- `app/schemas`

它们可以视为历史残留，不参与当前 demo 主链。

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

## 你会看到什么

- 左侧聊天区
  - 真实 LangGraph 对话
  - LLM 流式输出
  - 测试样例按钮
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
