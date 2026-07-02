# demo

`memo` 的本地可观察演示台。

## 启动方式

1. 安装依赖

```bash
pip install -r requirements.txt
```

2. 跑数据库迁移

```bash
alembic upgrade head
```

3. 启动 RQ worker

```bash
python -m app.workers.worker
```

4. 启动 Streamlit

```bash
streamlit run demo/streamlit_app.py
```

## 页面说明

- 左侧是聊天与测试样例
- 右侧是 LangGraph state、Recall 命中、最终注入、后台任务、流水线状态和数据库快照
- 页面优先展示真实数据库里的状态，不只展示内存里的临时值
