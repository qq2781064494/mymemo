"""memo 主动下钻工具测试。"""

from datetime import datetime
from types import SimpleNamespace

import pytest

from app.ops import tools as tools_module
from app.ops.service import MemoOpsService


# 这些 fake 对象故意只覆盖当前测试会触发的最小协议，避免把测试写成
# SQLAlchemy 行为的镜像实现。
class FakeScalarResult:
    """模拟 SQLAlchemy scalars() 结果。"""

    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return iter(self._rows)


class FakeAsyncSession:
    """最小异步 session，可记录 execute 调用并返回指定行。"""

    def __init__(self, rows=None, results=None):
        self.rows = rows or []
        self.results = list(results) if results is not None else None
        self.executed = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute(self, stmt):
        self.executed.append(stmt)
        # drill-down 测试经常需要一次调用返回不同批次的数据，这里允许按 execute
        # 次序依次弹出预设结果。
        if self.results is not None:
            return FakeScalarResult(self.results.pop(0))
        return FakeScalarResult(self.rows)


# ---------------------------------------------------------------------------
# 测试数据构造器：统一生成 L0/L1/L2/L3 假对象，减少每个测试里的样板字段
# ---------------------------------------------------------------------------


def _memory(**kwargs):
    now = datetime(2026, 7, 6, 12, 0, 0)
    return SimpleNamespace(
        id=kwargs.get("id", 1),
        session_id=kwargs.get("session_id", "s1"),
        user_id=kwargs.get("user_id", "u1"),
        memory_type=kwargs.get("memory_type", "preference"),
        content=kwargs.get("content", "用户偏好中文注释。"),
        scene_hint=kwargs.get("scene_hint", "中文协作"),
        scene_reason=kwargs.get("scene_reason", "用户多次要求中文注释。"),
        priority=kwargs.get("priority", 88),
        source_refs=kwargs.get("source_refs", {"event_ids": [10]}),
        created_at=now,
        updated_at=now,
    )


def _conversation(**kwargs):
    now = datetime(2026, 7, 6, 12, 0, 0)
    # content_json 默认带附件引用，方便直接验证对话搜索会不会把证据链丢掉。
    return SimpleNamespace(
        id=kwargs.get("id", 2),
        event_id=kwargs.get("event_id", "evt-2"),
        session_id=kwargs.get("session_id", "s1"),
        user_id=kwargs.get("user_id", "u1"),
        turn_id=kwargs.get("turn_id", "turn-1"),
        role=kwargs.get("role", "user"),
        content=kwargs.get("content", "以后请用中文注释。"),
        content_json=kwargs.get("content_json", {"attachment_refs": [{"attachment_id": "att-1"}]}),
        created_at=now,
    )


def _scenario(**kwargs):
    now = datetime(2026, 7, 6, 12, 0, 0)
    # 默认把 source_memory_ids 绑到 memory id=1，让 scenario drill-down 测试
    # 不需要在每个 case 里重复补齐来源关系。
    return SimpleNamespace(
        id=kwargs.get("id", 3),
        user_id=kwargs.get("user_id", "u1"),
        session_id=kwargs.get("session_id", "s1"),
        title=kwargs.get("title", "中文协作"),
        summary=kwargs.get("summary", "用户偏好中文注释和简洁解释。"),
        source_memory_ids=kwargs.get("source_memory_ids", [1]),
        scenario_type=kwargs.get("scenario_type", "collaboration"),
        heat=kwargs.get("heat", 2),
        evidence_count=kwargs.get("evidence_count", 1),
        last_touched_at=now,
        status=kwargs.get("status", "active"),
        embedding_status=kwargs.get("embedding_status", "done"),
        created_at=now,
        updated_at=now,
    )


def _scenario_operation(**kwargs):
    """构造 L2 操作审计记录测试对象。"""
    now = datetime(2026, 7, 6, 12, 0, 0)
    operation_payload = kwargs.get("operation_payload")
    if operation_payload is None:
        operation_payload = {"system_overrode_model_action": True}
    return SimpleNamespace(
        id=kwargs.get("id", 30),
        user_id=kwargs.get("user_id", "u1"),
        session_id=kwargs.get("session_id", "s1"),
        model_action=kwargs.get("model_action", "create"),
        effective_action=kwargs.get("effective_action", "update"),
        reason=kwargs.get("reason", "normalized_title_duplicate"),
        target_scenario_id=kwargs.get("target_scenario_id", 3),
        model_scenario_id=kwargs.get("model_scenario_id"),
        source_memory_ids=kwargs.get("source_memory_ids", [1, 2]),
        merge_scenario_ids=kwargs.get("merge_scenario_ids", []),
        absorbed_scenario_ids=kwargs.get("absorbed_scenario_ids", []),
        operation_payload=operation_payload,
        created_at=now,
    )


def _persona(**kwargs):
    now = datetime(2026, 7, 6, 12, 0, 0)
    # persona 默认引用 scenario id=3，对应上面的 L2 假对象，保证 L3 下钻链路闭环。
    return SimpleNamespace(
        id=kwargs.get("id", 4),
        user_id=kwargs.get("user_id", "u1"),
        version=kwargs.get("version", 1),
        content=kwargs.get("content", "用户偏好中文协作，解释保持简洁。"),
        source_scenario_ids=kwargs.get("source_scenario_ids", [3]),
        status=kwargs.get("status", "active"),
        embedding_status=kwargs.get("embedding_status", "done"),
        created_at=now,
        updated_at=now,
    )


def _event(**kwargs):
    now = datetime(2026, 7, 6, 12, 0, 0)
    # L0 事件默认同时带 content_json 和 summary_text，这样既能测原话下钻，也能测
    # 摘要/附件相关字段的透传。
    return SimpleNamespace(
        id=kwargs.get("id", 10),
        event_id=kwargs.get("event_id", "evt-10"),
        request_id=kwargs.get("request_id"),
        user_id=kwargs.get("user_id", "u1"),
        session_id=kwargs.get("session_id", "s1"),
        turn_id=kwargs.get("turn_id", "turn-1"),
        run_id=kwargs.get("run_id", "run-1"),
        parent_event_id=kwargs.get("parent_event_id"),
        event_type=kwargs.get("event_type", "user_message"),
        source=kwargs.get("source", "user"),
        actor=kwargs.get("actor", "user"),
        status=kwargs.get("status", "done"),
        content_text=kwargs.get("content_text", "以后请用中文注释。"),
        content_json=kwargs.get("content_json", {"attachment_refs": [{"attachment_id": "att-1"}]}),
        content_hash=kwargs.get("content_hash", "hash-10"),
        summary_text=kwargs.get("summary_text", "用户要求中文注释。"),
        summary_status=kwargs.get("summary_status", "done"),
        summary_model=kwargs.get("summary_model", "qwen"),
        error_message=kwargs.get("error_message"),
        dedupe_key=kwargs.get("dedupe_key", "user_input:turn-1"),
        created_at=now,
        updated_at=now,
    )


def _attachment(**kwargs):
    now = datetime(2026, 7, 6, 12, 0, 0)
    # source_event_id 默认指回 event id=10，保证 attachment drill-down 能直接追到真源事件。
    return SimpleNamespace(
        id=kwargs.get("id", 20),
        attachment_id=kwargs.get("attachment_id", "att-1"),
        user_id=kwargs.get("user_id", "u1"),
        session_id=kwargs.get("session_id", "s1"),
        source_event_id=kwargs.get("source_event_id", 10),
        file_name=kwargs.get("file_name", "note.md"),
        file_ext=kwargs.get("file_ext", ".md"),
        mime_type=kwargs.get("mime_type", "text/markdown"),
        file_size=kwargs.get("file_size", 123),
        storage_path=kwargs.get("storage_path", "/tmp/memo/attachments/u1/s1/note.md"),
        content_hash=kwargs.get("content_hash", "att-hash"),
        attachment_type=kwargs.get("attachment_type", "document"),
        parse_status=kwargs.get("parse_status", "pending"),
        ocr_status=kwargs.get("ocr_status", "not_needed"),
        created_at=now,
        updated_at=now,
    )


@pytest.mark.asyncio
async def test_memory_search_returns_l1_items():
    """memory_search 应返回 agent 可读的 L1 记忆和 source_refs。"""

    session = FakeAsyncSession(rows=[_memory()])
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(tools_module, "search_vectors", _return_async([]))
    monkeypatch.setattr(tools_module, "search_keyword_hits", _return_async([]))
    result = await tools_module.memory_search(session, user_id="u1", session_id="s1", query="中文注释")
    monkeypatch.undo()

    # 工具名本身也是外部 agent 契约的一部分，先锁住返回结构。
    assert result["tool"] == "memo_memory_search"
    assert result["count"] == 1
    # 核心检查点是 L1 id 与 source_refs 是否保留下来，方便后续 drill-down。
    assert result["items"][0]["memory_id"] == 1
    assert result["items"][0]["source_refs"] == {"event_ids": [10]}
    assert session.executed


@pytest.mark.asyncio
async def test_memory_search_prefers_hybrid_hits(monkeypatch):
    """memory_search 应优先走 hybrid 命中，而不是直接退回 SQL LIKE。"""

    session = FakeAsyncSession(results=[[_memory(id=7, content="用户偏好中文协作。")]])

    async def fake_search_vectors(query, *, user_id, session_id, limit_by_type, top_k):
        return [
            tools_module.VectorSearchHit(
                doc_type="memory",
                sql_id=7,
                event_id=None,
                user_id=user_id,
                session_id=session_id,
                chunk_index=0,
                role=None,
                score=0.88,
                content_hash="vector:memory:7",
            )
        ]

    async def fake_search_keyword_hits(session, *, query, user_id, session_id, limit_by_type):
        return [
            tools_module.VectorSearchHit(
                doc_type="memory",
                sql_id=7,
                event_id=None,
                user_id=user_id,
                session_id="s1",
                chunk_index=0,
                role=None,
                score=0.41,
                content_hash="keyword:memory:7",
            )
        ]

    monkeypatch.setattr(tools_module, "search_vectors", fake_search_vectors)
    monkeypatch.setattr(tools_module, "search_keyword_hits", fake_search_keyword_hits)

    result = await tools_module.memory_search(session, user_id="u1", session_id="s1", query="中文协作")

    assert result["tool"] == "memo_memory_search"
    assert result["count"] == 1
    assert result["items"][0]["memory_id"] == 7
    assert len(session.executed) == 1


@pytest.mark.asyncio
async def test_conversation_search_returns_evidence_with_attachments():
    """conversation_search 应返回原始对话证据，并保留附件引用元信息。"""

    session = FakeAsyncSession(rows=[_conversation()])
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(tools_module, "search_vectors", _return_async([]))
    monkeypatch.setattr(tools_module, "search_keyword_hits", _return_async([]))
    result = await tools_module.conversation_search(session, user_id="u1", session_id="s1", query="中文注释")
    monkeypatch.undo()

    assert result["tool"] == "memo_conversation_search"
    assert result["items"][0]["conversation_id"] == 2
    assert result["items"][0]["attachment_refs"] == [{"attachment_id": "att-1"}]


def _return_async(value):
    async def _result(*args, **kwargs):
        return value

    return _result


@pytest.mark.asyncio
async def test_conversation_search_prefers_hybrid_hits(monkeypatch):
    """有 session 时应优先走 hybrid 命中，而不是退回 SQL LIKE。"""

    session = FakeAsyncSession(results=[[_conversation(event_id="evt-2", content="请用中文注释。")]])

    async def fake_search_vectors(query, *, user_id, session_id, limit_by_type, top_k):
        return [
            tools_module.VectorSearchHit(
                doc_type="conversation_chunk",
                sql_id=10,
                event_id="evt-2",
                user_id=user_id,
                session_id=session_id,
                chunk_index=0,
                role="user",
                score=0.91,
                content_hash="vector:evt-2",
            )
        ]

    async def fake_search_keyword_hits(session, *, query, user_id, session_id, limit_by_type):
        return [
            tools_module.VectorSearchHit(
                doc_type="conversation_summary",
                sql_id=10,
                event_id="evt-2",
                user_id=user_id,
                session_id=session_id,
                chunk_index=0,
                role="user",
                score=0.45,
                content_hash="keyword:evt-2",
            )
        ]

    monkeypatch.setattr(tools_module, "search_vectors", fake_search_vectors)
    monkeypatch.setattr(tools_module, "search_keyword_hits", fake_search_keyword_hits)

    result = await tools_module.conversation_search(session, user_id="u1", session_id="s1", query="中文注释")

    assert result["tool"] == "memo_conversation_search"
    assert result["count"] == 1
    assert result["items"][0]["event_id"] == "evt-2"
    assert len(session.executed) == 1


@pytest.mark.asyncio
async def test_drill_down_memory_returns_source_events_and_attachments():
    """memory 下钻应能从 L1 追到 L0 event 和附件真源。"""

    memory = _memory(source_refs={"event_ids": [10], "attachment_ids": ["att-1"]})
    session = FakeAsyncSession(results=[[memory], [_event()], [_attachment()]])

    result = await tools_module.drill_down_memory(session, user_id="u1", memory_id=1)

    assert result["tool"] == "memo_drill_down_memory"
    assert result["found"] is True
    # 既要返回 L1 本体，也要把 source_refs 展开的 L0 event / attachment 一并带回。
    assert result["memory"]["memory_id"] == 1
    assert result["source_events"][0]["event_sql_id"] == 10
    assert result["source_attachments"][0]["attachment_id"] == "att-1"
    assert result["next_drilldown"]["event_ids"] == [10]


@pytest.mark.asyncio
async def test_drill_down_scenario_returns_source_memories():
    """scenario 下钻应返回支撑这个 L2 场景的 L1 memories。"""

    session = FakeAsyncSession(results=[[_scenario(source_memory_ids=[1])], [_memory()]])

    result = await tools_module.drill_down_scenario(session, user_id="u1", scenario_id=3)

    assert result["tool"] == "memo_drill_down_scenario"
    assert result["scenario"]["scenario_id"] == 3
    assert result["source_memories"][0]["memory_id"] == 1


@pytest.mark.asyncio
async def test_scenario_timeline_returns_l2_operation_ledger():
    """scenario_timeline 应返回 L2 场景演化操作记录和纠偏摘要。"""

    session = FakeAsyncSession(rows=[_scenario_operation(id=2, effective_action="merge"), _scenario_operation(id=1)])

    result = await tools_module.scenario_timeline(session, user_id="u1", session_id="s1", scenario_id=3)

    assert result["tool"] == "memo_scenario_timeline"
    assert result["count"] == 2
    assert result["items"][0]["operation_id"] == 1
    assert result["items"][0]["source_memory_ids"] == [1, 2]
    assert "系统改为 update" in result["items"][0]["transition_summary"]
    assert result["items"][0]["evidence_summary"]["source_memory_count"] == 2
    assert result["items"][0]["evidence_summary"]["next_drilldown"]["memory_ids"] == [1, 2]
    assert "纠偏为 update" in result["items"][0]["drift_hint"]
    assert result["summary"]["by_effective_action"] == {"update": 1, "merge": 1}
    assert result["summary"]["system_override_count"] == 2


@pytest.mark.asyncio
async def test_scenario_timeline_exposes_absorbed_merge_evidence():
    """merge 时间线应暴露被吸收场景的旧证据，方便 agent 沿 L2 下钻。"""

    operation = _scenario_operation(
        id=3,
        effective_action="merge",
        reason="merge_primary_scenario_id",
        source_memory_ids=[1, 2],
        merge_scenario_ids=[3, 8],
        absorbed_scenario_ids=[8],
        operation_payload={
            "title": "中文协作偏好",
            "system_overrode_model_action": False,
            "absorbed_scenarios": [
                {
                    "scenario_id": 8,
                    "title": "中文注释旧场景",
                    "summary": "旧场景记录了用户希望中文注释优先。",
                    "source_memory_ids": [5, 6],
                    "evidence_count": 2,
                }
            ],
            "absorbed_snapshot_paths": ["/tmp/memo/snapshots/scenarios/u1/8-before_merge.json"],
        },
    )
    session = FakeAsyncSession(rows=[operation])

    result = await tools_module.scenario_timeline(session, user_id="u1", session_id="s1", scenario_id=3)
    evidence = result["items"][0]["evidence_summary"]

    # merge 后不仅要展示当前场景来源，还要保留被吸收旧场景的证据入口。
    assert evidence["absorbed_source_memory_ids"] == [5, 6]
    assert evidence["next_drilldown"]["memory_ids"] == [1, 2, 5, 6]
    assert evidence["absorbed_scenarios"][0]["scenario_id"] == 8
    assert "中文注释" in evidence["absorbed_scenarios"][0]["summary_preview"]
    assert evidence["absorbed_snapshot_paths"] == ["/tmp/memo/snapshots/scenarios/u1/8-before_merge.json"]


@pytest.mark.asyncio
async def test_drill_down_persona_returns_source_scenarios():
    """persona 下钻应返回支撑这个 L3 画像的 L2 scenarios。"""

    session = FakeAsyncSession(results=[[_persona(source_scenario_ids=[3])], [_scenario()]])

    result = await tools_module.drill_down_persona(session, user_id="u1")

    assert result["tool"] == "memo_drill_down_persona"
    assert result["persona"]["persona_id"] == 4
    assert result["source_scenarios"][0]["scenario_id"] == 3


@pytest.mark.asyncio
async def test_drill_down_event_returns_attachments():
    """event 下钻应返回原始事件和 event_attachments 关联到的附件。"""

    link = SimpleNamespace(event_id=10, attachment_id=20)
    session = FakeAsyncSession(results=[[_event()], [link], [_attachment()]])

    result = await tools_module.drill_down_event(session, user_id="u1", event_id=10)

    assert result["tool"] == "memo_drill_down_event"
    assert result["event"]["event_sql_id"] == 10
    assert result["attachments"][0]["attachment_sql_id"] == 20


@pytest.mark.asyncio
async def test_drill_down_attachment_returns_source_event():
    """attachment 下钻应返回附件真源元信息和来源事件。"""

    session = FakeAsyncSession(results=[[_attachment(source_event_id=10)], [_event()]])

    result = await tools_module.drill_down_attachment(session, user_id="u1", attachment_id="att-1")

    assert result["tool"] == "memo_drill_down_attachment"
    assert result["attachment"]["attachment_id"] == "att-1"
    assert result["source_event"]["event_sql_id"] == 10


def test_trace_search_reads_recent_markdown(monkeypatch, tmp_path):
    """trace_search 应读取最近 recall trace，作为“为什么这么回答”的证据。"""

    monkeypatch.setattr(tools_module, "get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))
    trace_root = tmp_path / "recall_traces" / "u1" / "s1"
    trace_root.mkdir(parents=True)
    (trace_root / "old.md").write_text("# old", encoding="utf-8")
    latest = trace_root / "latest.md"
    latest.write_text("# latest\n\n命中 persona", encoding="utf-8")

    result = tools_module.trace_search(user_id="u1", session_id="s1", limit=1)

    # trace_search 应按最近文件返回，否则调试时容易拿到过期解释。
    assert result["tool"] == "memo_trace_search"
    assert result["count"] == 1
    assert result["items"][0]["file_name"] == "latest.md"
    assert "命中 persona" in result["items"][0]["preview"]


def test_drill_down_task_node_reads_ref_preview(monkeypatch, tmp_path):
    """task node 下钻应能按 node_id 找到 refs 文件预览和任务图路径。"""

    monkeypatch.setattr(tools_module, "get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))
    monkeypatch.setattr(
        "app.adapters.task_context.get_settings",
        lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)),
    )
    root = tmp_path / "task_context" / "u1" / "s1"
    refs = root / "refs"
    refs.mkdir(parents=True)
    ref_path = refs / "node-1.md"
    ref_path.write_text("# tool result\n\n完整工具日志内容", encoding="utf-8")
    (root / "task_graph.json").write_text(
        '{"nodes":[{"node_id":"node-1","label":"tool:web","ref_path":"%s","content_hash":"hash-1"}],"edges":[]}'
        % str(ref_path),
        encoding="utf-8",
    )
    (root / "task_graph.mmd").write_text('flowchart TD\n  node_1["tool:web"]\n', encoding="utf-8")
    (root / "task_events.jsonl").write_text('{"node_id":"node-1","event":"offload_payload"}\n', encoding="utf-8")

    result = tools_module.drill_down_task_node(user_id="u1", session_id="s1", node_id="node-1", preview_chars=20)

    assert result["tool"] == "memo_drill_down_task_node"
    assert result["found"] is True
    # node 本体、ref 预览和 task events 要一起可读，agent 才能复盘任务图的一个节点。
    assert result["node"]["node_id"] == "node-1"
    assert result["ref"]["exists"] is True
    assert result["ref"]["preview"].startswith("# tool result")
    assert result["task_events"]["matched"][0]["event"] == "offload_payload"


@pytest.mark.asyncio
async def test_ops_service_exposes_memory_tools(monkeypatch):
    """MemoOpsService 应暴露工具接口，避免 MemoService 混入诊断搜索能力。"""

    calls = {}

    async def fake_memory_search(session, **kwargs):
        calls["memory"] = kwargs
        return {"tool": "memo_memory_search", "items": []}

    async def fake_conversation_search(session, **kwargs):
        calls["conversation"] = kwargs
        return {"tool": "memo_conversation_search", "items": []}

    monkeypatch.setattr("app.ops.service.memory_search_impl", fake_memory_search)
    monkeypatch.setattr("app.ops.service.conversation_search_impl", fake_conversation_search)
    monkeypatch.setattr(
        "app.ops.service.trace_search_impl",
        lambda **kwargs: {"tool": "memo_trace_search", "items": [], "kwargs": kwargs},
    )

    service = MemoOpsService(session_factory=lambda: FakeAsyncSession())
    # service 层测试只关心参数是否正确代理，不在这里重复验证底层 SQL 查询细节。
    await service.memory_search(user_id="u1", session_id="s1", query="偏好")
    await service.conversation_search(user_id="u1", session_id="s1", query="原话")
    trace = await service.trace_search(user_id="u1", session_id="s1")

    assert calls["memory"]["query"] == "偏好"
    assert calls["conversation"]["query"] == "原话"
    assert trace["kwargs"]["session_id"] == "s1"


@pytest.mark.asyncio
async def test_ops_service_exposes_drill_down_tools(monkeypatch):
    """MemoOpsService 应暴露精确下钻接口，让外部调用方不直接管理 session。"""

    calls = {}

    async def fake_drill_down_memory(session, **kwargs):
        calls["memory"] = kwargs
        return {"tool": "memo_drill_down_memory", "found": True}

    async def fake_drill_down_scenario(session, **kwargs):
        calls["scenario"] = kwargs
        return {"tool": "memo_drill_down_scenario", "found": True}

    async def fake_scenario_timeline(session, **kwargs):
        calls["scenario_timeline"] = kwargs
        return {"tool": "memo_scenario_timeline", "count": 1}

    async def fake_drill_down_persona(session, **kwargs):
        calls["persona"] = kwargs
        return {"tool": "memo_drill_down_persona", "found": True}

    async def fake_drill_down_event(session, **kwargs):
        calls["event"] = kwargs
        return {"tool": "memo_drill_down_event", "found": True}

    async def fake_drill_down_attachment(session, **kwargs):
        calls["attachment"] = kwargs
        return {"tool": "memo_drill_down_attachment", "found": True}

    monkeypatch.setattr("app.ops.service.drill_down_memory_impl", fake_drill_down_memory)
    monkeypatch.setattr("app.ops.service.drill_down_scenario_impl", fake_drill_down_scenario)
    monkeypatch.setattr("app.ops.service.scenario_timeline_impl", fake_scenario_timeline)
    monkeypatch.setattr("app.ops.service.drill_down_persona_impl", fake_drill_down_persona)
    monkeypatch.setattr("app.ops.service.drill_down_event_impl", fake_drill_down_event)
    monkeypatch.setattr("app.ops.service.drill_down_attachment_impl", fake_drill_down_attachment)
    monkeypatch.setattr(
        "app.ops.service.drill_down_task_node_impl",
        lambda **kwargs: {"tool": "memo_drill_down_task_node", "found": True, "kwargs": kwargs},
    )

    service = MemoOpsService(session_factory=lambda: FakeAsyncSession())
    # 逐个调用所有下钻接口，确保外部调用方只依赖 service 就能拿到完整调试能力。
    await service.drill_down_memory(user_id="u1", memory_id=1)
    await service.drill_down_scenario(user_id="u1", scenario_id=3)
    await service.scenario_timeline(user_id="u1", session_id="s1", scenario_id=3, limit=7)
    await service.drill_down_persona(user_id="u1", persona_id=4)
    await service.drill_down_event(user_id="u1", event_id=10)
    await service.drill_down_attachment(user_id="u1", attachment_id="att-1")
    task_node = await service.drill_down_task_node(user_id="u1", session_id="s1", node_id="node-1", preview_chars=100)

    assert calls["memory"]["memory_id"] == 1
    assert calls["scenario"]["scenario_id"] == 3
    assert calls["scenario_timeline"]["scenario_id"] == 3
    assert calls["scenario_timeline"]["limit"] == 7
    assert calls["persona"]["persona_id"] == 4
    assert calls["event"]["event_id"] == 10
    assert calls["attachment"]["attachment_id"] == "att-1"
    assert task_node["kwargs"]["node_id"] == "node-1"
    assert task_node["kwargs"]["preview_chars"] == 100
