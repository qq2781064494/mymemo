"""MemoHostAdapter 测试：验证外部宿主能通过标准生命周期接入 memo。"""

from types import SimpleNamespace

import pytest

from app.adapters.host_adapter import HostHookPolicy
from app.adapters.host_adapter import HostShutdownFlushReport
from app.adapters.host_adapter import MemoHostAdapter
from app.memo.kernel import CaptureRecord


class FakeKernel:
    """记录 adapter 转发过来的内核事件，避免测试依赖真实数据库。"""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    async def start_turn(self, *, session_id, user_id, turn_id=None):
        self.calls.append(("start_turn", {"session_id": session_id, "user_id": user_id, "turn_id": turn_id}))
        return turn_id or "turn-generated"

    async def finish_turn(self, *, session_id, user_id, turn_id):
        self.calls.append(("finish_turn", {"session_id": session_id, "user_id": user_id, "turn_id": turn_id}))
        return turn_id

    async def capture_event(self, **kwargs):
        self.calls.append(("capture_event", kwargs))
        return CaptureRecord(
            event=SimpleNamespace(
                event_id="evt-system",
                id=1,
                event_type=kwargs.get("event_type"),
                status=kwargs.get("status"),
                content_json=kwargs.get("content_json"),
            ),
            conversation=None,
        )

    async def capture_tool_call(self, **kwargs):
        self.calls.append(("capture_tool_call", kwargs))
        return CaptureRecord(event=SimpleNamespace(event_id="evt-tool-call", id=2, status="done"), conversation=None)

    async def capture_tool_result(self, **kwargs):
        self.calls.append(("capture_tool_result", kwargs))
        return CaptureRecord(event=SimpleNamespace(event_id="evt-tool-result", id=3, status=kwargs.get("status")), conversation=None)

    async def capture_error(self, **kwargs):
        self.calls.append(("capture_error", kwargs))
        return CaptureRecord(event=SimpleNamespace(event_id="evt-error", id=4, status="failed"), conversation=None)


class FakeMemoService:
    """最小 MemoService 替身，验证 HostAdapter 的编排顺序和参数。"""

    def __init__(self):
        self.kernel = FakeKernel()
        self.calls: list[tuple[str, dict]] = []

    async def capture_user_message(self, **kwargs):
        self.calls.append(("capture_user_message", kwargs))
        return CaptureRecord(event=SimpleNamespace(event_id="evt-user", id=10), conversation=SimpleNamespace(id=11))

    async def recall(self, **kwargs):
        self.calls.append(("recall", kwargs))
        # before_model_call 测试只需要最小 recall 输出，重点是确认 adapter 会把
        # recall 结果转成 host context，而不是重复测试 recall 内部算法。
        return SimpleNamespace(
            model_input="[相关长期记忆]\n- 用户偏好中文注释。\n\n[当前用户输入]\n你好",
            recalled_memory_ids=[1],
            recall_route="persona_query",
        )

    async def capture_assistant_message(self, **kwargs):
        self.calls.append(("capture_assistant_message", kwargs))
        return CaptureRecord(event=SimpleNamespace(event_id="evt-assistant", id=12), conversation=SimpleNamespace(id=13))


@pytest.mark.asyncio
async def test_host_adapter_before_and_after_model_call():
    """宿主只需要调用 before/after，就能完成用户 capture、recall 和助手 capture。"""

    service = FakeMemoService()
    adapter = MemoHostAdapter(memo_service=service)

    context = await adapter.before_model_call(
        session_id="s1",
        user_id="u1",
        user_input="你好",
        attachment_refs=[{"attachment_id": "att-1", "file_name": "demo.pdf"}],
        request_id="req-1",
    )
    assistant_record = await adapter.after_model_call(context=context, assistant_output="你好，我会用中文注释。")

    # 宿主只需要 before/after 两个 hook，就能串起 start_turn、用户 capture、recall、
    # 助手 capture 和 finish_turn。
    assert context.turn_id == "turn-generated"
    assert context.model_input.startswith("[相关长期记忆]")
    assert assistant_record.event.event_id == "evt-assistant"
    assert service.calls[0][0] == "capture_user_message"
    assert service.calls[0][1]["dedupe_key"] == "user_input:turn-generated"
    assert service.calls[0][1]["attachment_refs"] == [{"attachment_id": "att-1", "file_name": "demo.pdf"}]
    assert service.calls[1][0] == "recall"
    assert service.calls[1][1]["turn_id"] == "turn-generated"
    assert service.calls[2][0] == "capture_assistant_message"
    assert service.calls[2][1]["dedupe_key"] == "assistant_final:turn-generated"
    # finish_turn 由 adapter 兜底收口，宿主本身不需要再单独管理 turn 生命周期。
    assert service.kernel.calls[-1][0] == "finish_turn"


@pytest.mark.asyncio
async def test_host_adapter_prefers_external_idempotency_keys():
    """外部宿主传入的幂等 key 应优先于 adapter 默认生成值。"""

    service = FakeMemoService()
    adapter = MemoHostAdapter(memo_service=service)

    context = await adapter.before_model_call(
        session_id="s1",
        user_id="u1",
        user_input="你好",
        turn_id="turn-external",
        run_id="run-external",
        request_id="req-user",
        event_id="evt-user-external",
        dedupe_key="user-custom",
    )
    await adapter.after_model_call(
        context=context,
        assistant_output="你好",
        request_id="req-assistant",
        event_id="evt-assistant-external",
        dedupe_key="assistant-custom",
    )

    assert service.calls[0][1]["turn_id"] == "turn-external"
    assert service.calls[0][1]["run_id"] == "run-external"
    assert service.calls[0][1]["request_id"] == "req-user"
    assert service.calls[0][1]["event_id"] == "evt-user-external"
    assert service.calls[0][1]["dedupe_key"] == "user-custom"
    assert service.calls[2][1]["request_id"] == "req-assistant"
    assert service.calls[2][1]["event_id"] == "evt-assistant-external"
    assert service.calls[2][1]["dedupe_key"] == "assistant-custom"


@pytest.mark.asyncio
async def test_host_adapter_passes_external_keys_for_tool_and_error_events():
    """除 user/assistant 外，外部宿主也能为 tool/error 事件提供完整幂等 key。"""

    service = FakeMemoService()
    adapter = MemoHostAdapter(memo_service=service)
    context = await adapter.before_model_call(session_id="s1", user_id="u1", user_input="你好")

    await adapter.on_tool_call(
        context=context,
        tool_name="lookup",
        payload={"query": "memo"},
        tool_run_id="tool-run-1",
        request_id="req-tool",
        event_id="evt-tool-call",
        dedupe_key="tool-call-custom",
    )
    await adapter.on_tool_result(
        context=context,
        tool_name="lookup",
        payload={"result": "ok"},
        tool_run_id="tool-run-1",
        request_id="req-tool",
        event_id="evt-tool-result",
        dedupe_key="tool-result-custom",
    )
    await adapter.on_error(
        session_id="s1",
        user_id="u1",
        turn_id=context.turn_id,
        run_id=context.run_id,
        error_message="boom",
        request_id="req-error",
        event_id="evt-error",
        dedupe_key="error-custom",
    )

    kernel_calls = service.kernel.calls
    assert kernel_calls[1][1]["event_id"] == "evt-tool-call"
    assert kernel_calls[1][1]["dedupe_key"] == "tool-call-custom"
    assert kernel_calls[2][1]["event_id"] == "evt-tool-result"
    assert kernel_calls[2][1]["dedupe_key"] == "tool-result-custom"
    assert kernel_calls[3][1]["event_id"] == "evt-error"
    assert kernel_calls[3][1]["dedupe_key"] == "error-custom"


@pytest.mark.asyncio
async def test_host_adapter_reuses_captured_event_turn_when_request_dedupes():
    """request_id 命中旧事件时，context 应采用旧事件上的 turn/run。"""

    class DedupedMemoService(FakeMemoService):
        async def capture_user_message(self, **kwargs):
            self.calls.append(("capture_user_message", kwargs))
            return CaptureRecord(
                event=SimpleNamespace(event_id="evt-old", id=10, turn_id="turn-old", run_id="run-old"),
                conversation=SimpleNamespace(id=11),
            )

    service = DedupedMemoService()
    adapter = MemoHostAdapter(memo_service=service)

    context = await adapter.before_model_call(
        session_id="s1",
        user_id="u1",
        user_input="你好",
        request_id="req-retry",
    )

    assert context.turn_id == "turn-old"
    assert context.run_id == "run-old"
    assert service.calls[1][0] == "recall"
    assert service.calls[1][1]["turn_id"] == "turn-old"
    assert service.calls[1][1]["run_id"] == "run-old"


@pytest.mark.asyncio
async def test_host_adapter_captures_tool_and_error_events():
    """tool runtime 仍归宿主，adapter 只把 tool_call/tool_result/error 写成 memo 事件。"""

    service = FakeMemoService()
    adapter = MemoHostAdapter(memo_service=service)
    context = await adapter.before_model_call(session_id="s1", user_id="u1", user_input="查一下资料")

    await adapter.on_tool_call(context=context, tool_name="search", payload={"query": "memo"}, tool_run_id="tool-1")
    await adapter.on_tool_result(context=context, tool_name="search", payload={"items": ["result"]}, tool_run_id="tool-1")
    await adapter.on_error(
        session_id="s1",
        user_id="u1",
        turn_id=context.turn_id,
        run_id=context.run_id,
        stage="tool",
        error_message="工具超时",
    )

    tool_call = service.kernel.calls[-3]
    tool_result = service.kernel.calls[-2]
    error_call = service.kernel.calls[-1]

    # tool runtime 仍由宿主管，adapter 只负责把调用和结果写成可追溯事件。
    assert tool_call[0] == "capture_tool_call"
    assert tool_call[1]["dedupe_key"] == "tool_call:tool-1"
    assert tool_result[0] == "capture_tool_result"
    assert tool_result[1]["dedupe_key"] == "tool_result:tool-1"
    assert error_call[0] == "capture_error"
    # error 侧 dedupe_key 带上 turn_id + stage，避免同一轮多个阶段错误互相覆盖。
    assert error_call[1]["dedupe_key"] == f"agent_error:{context.turn_id}:tool"
    assert error_call[1]["content_json"]["stage"] == "tool"


@pytest.mark.asyncio
async def test_host_adapter_records_session_lifecycle_events():
    """session start/end 作为 system_message 事件记录，方便宿主生命周期审计。"""

    service = FakeMemoService()
    adapter = MemoHostAdapter(memo_service=service)

    await adapter.on_session_start(session_id="s1", user_id="u1", run_id="run-1", metadata={"host": "pytest"})
    await adapter.on_session_end(session_id="s1", user_id="u1", run_id="run-1")

    assert service.kernel.calls[0][0] == "capture_event"
    assert service.kernel.calls[0][1]["event_type"] == "system_message"
    assert service.kernel.calls[0][1]["content_json"]["stage"] == "session_start"
    assert service.kernel.calls[1][1]["dedupe_key"] == "session_end:s1:run-1"


@pytest.mark.asyncio
async def test_host_adapter_startup_check_reload_and_shutdown(monkeypatch, tmp_path):
    """HostAdapter 应提供插件式 startup/check/reload_config/shutdown 生命周期。"""

    created_services: list[FakeMemoService] = []

    def fake_service_factory():
        service = FakeMemoService()
        created_services.append(service)
        return service

    monkeypatch.setattr("app.adapters.host_adapter.ensure_sandbox", lambda: tmp_path)
    monkeypatch.setattr("app.adapters.host_adapter.MemoService", fake_service_factory)

    async def fake_inspect_shutdown_flush(self, *, session_id=None, user_id=None, task_limit=200):
        return HostShutdownFlushReport(
            can_shutdown_safely=True,
            session_id=session_id,
            user_id=user_id,
            task_status_counts={},
            active_tasks=[],
            failed_tasks=[],
            pipeline_state=None,
            warnings=[],
            next_actions=["当前范围没有明显未完成任务，可以安全关闭宿主。"],
        )

    monkeypatch.setattr(MemoHostAdapter, "inspect_shutdown_flush", fake_inspect_shutdown_flush)

    service = FakeMemoService()
    adapter = MemoHostAdapter(memo_service=service)

    before_start = await adapter.check()
    startup_status = await adapter.startup()
    reloaded_status = await adapter.reload_config()
    shutdown_status = await adapter.shutdown(session_id="s1", user_id="u1", metadata={"host": "pytest"})

    # startup 前 check 应明确提示“尚未启动”，避免宿主误以为 memo 已可用。
    assert before_start.ok is False
    assert "还没有执行 startup" in before_start.warnings[0]
    assert startup_status.ok is True
    assert startup_status.started is True
    assert startup_status.sandbox_path == str(tmp_path)
    assert "api" not in " ".join(startup_status.config_summary.keys()).lower()
    assert "llm_model" in startup_status.config_summary
    assert reloaded_status.ok is True
    assert created_services
    # shutdown 后 adapter 会进入未启动状态；这里即使 flush 安全，也仍提示需要重新 startup。
    assert shutdown_status.started is False
    assert shutdown_status.ok is False
    assert "shutdown" in shutdown_status.warnings[-1]
    assert shutdown_status.shutdown_flush_report["can_shutdown_safely"] is True
    # shutdown 过程中也会通过 kernel 记一条 session_end 审计事件。
    assert created_services[-1].kernel.calls[-1][0] == "capture_event"
    assert created_services[-1].kernel.calls[-1][1]["content_json"]["stage"] == "session_end"


@pytest.mark.asyncio
async def test_host_adapter_hook_policy_audit_and_skip_modes():
    """宿主可以把部分事件改成审计或跳过，避免 demo/外部 agent 被迫全量 capture。"""

    service = FakeMemoService()
    adapter = MemoHostAdapter(
        memo_service=service,
        hook_policy=HostHookPolicy(
            user_message="audit",
            assistant_message="skip",
            tool_call="skip",
            tool_result="audit",
            error="audit",
            session_lifecycle="audit",
            finish_turn_after_model=False,
        ),
    )

    await adapter.on_session_start(session_id="s1", user_id="u1", run_id="run-1")
    context = await adapter.before_model_call(session_id="s1", user_id="u1", user_input="你好")
    assistant_record = await adapter.after_model_call(context=context, assistant_output="审计模式不写助手消息")
    tool_call_record = await adapter.on_tool_call(context=context, tool_name="search", payload={"query": "memo"}, tool_run_id="tool-1")
    tool_result_record = await adapter.on_tool_result(context=context, tool_name="search", payload={"items": ["r"]}, tool_run_id="tool-1")
    error_record = await adapter.on_error(session_id="s1", user_id="u1", turn_id=context.turn_id, stage="agent", error_message="boom")

    # audit/skip 模式下，真正的用户/助手消息不应走标准 capture_* 路径，只保留审计事件。
    assert service.calls[0][0] == "recall"
    assert not any(call[0] == "capture_user_message" for call in service.calls)
    assert not any(call[0] == "capture_assistant_message" for call in service.calls)
    assert not any(call[0] == "finish_turn" for call in service.kernel.calls)
    assert assistant_record.event.status == "skipped"
    assert tool_call_record.event.status == "skipped"
    assert tool_call_record.event.id is None
    assert tool_result_record.event.status == "skipped"
    assert error_record.event.status == "skipped"

    # audit 事件里要把 hook policy 模式写清楚，方便外部宿主排查“为什么这类事件没入库”。
    audit_calls = [call for call in service.kernel.calls if call[0] == "capture_event"]
    assert audit_calls[0][1]["content_json"]["memo_hook_policy"]["mode"] == "audit"
    assert audit_calls[0][1]["status"] == "skipped"
    assert audit_calls[1][1]["event_type"] == "user_message"
    assert audit_calls[-2][1]["event_type"] == "tool_result"
    assert audit_calls[-1][1]["event_type"] == "agent_error"


def test_host_hook_policy_rejects_invalid_mode():
    """策略拼错要尽早失败，不要静默产生错误的 capture 行为。"""

    with pytest.raises(ValueError):
        HostHookPolicy(tool_result="archive")  # type: ignore[arg-type]


def test_host_adapter_contract_snapshot_documents_external_agent_boundary():
    """HostAdapter 应提供机器可读接入契约，外部 agent 不必从 demo 反推生命周期。"""

    adapter = MemoHostAdapter(
        memo_service=FakeMemoService(),
        hook_policy=HostHookPolicy(tool_call="audit", assistant_message="capture"),
    )

    contract = adapter.contract_snapshot()

    # contract_snapshot 是给外部宿主/网关消费的机器可读契约，不应要求阅读 demo 代码倒推。
    assert contract["contract_version"] == "memo-host-adapter/v1"
    assert "不接管 tool runtime" in contract["role"]
    assert contract["hook_policy"]["tool_call"] == "audit"
    assert {item["hook"] for item in contract["hooks"]} >= {
        "startup",
        "before_model_call",
        "after_model_call",
        "on_tool_call",
        "on_tool_result",
        "on_error",
        "shutdown",
    }
    assert contract["event_contracts"]["user_message"]["default_dedupe_key"] == "user_input:{turn_id}"
    assert contract["event_contracts"]["assistant_message"]["default_dedupe_key"] == "assistant_final:{turn_id}"
    assert contract["event_contracts"]["tool_call"]["default_dedupe_key"] == "tool_call:{tool_run_id}"
    assert contract["event_contracts"]["tool_result"]["default_dedupe_key"] == "tool_result:{tool_run_id}"
    assert contract["event_contracts"]["agent_error"]["default_dedupe_key"] == "agent_error:{turn_id_or_no_turn}:{stage}"
    assert contract["event_contracts"]["tool_result"]["extractable_by_default"] is True
    assert contract["event_contracts"]["tool_call"]["extractable_by_default"] is False
    assert contract["shutdown_contract"]["active_flush"].startswith("显式 active_flush=True")
    assert contract["mode_semantics"]["audit"].startswith("写 status=skipped")


@pytest.mark.asyncio
async def test_host_adapter_shutdown_flush_report_blocks_unsafe_shutdown(monkeypatch):
    """关闭前报告应识别 active task、pending turn 和失败阶段，并给出恢复建议。"""

    adapter = MemoHostAdapter(memo_service=FakeMemoService())

    async def fake_inspect_shutdown_flush(self, *, session_id=None, user_id=None, task_limit=200):
        return HostShutdownFlushReport(
            can_shutdown_safely=False,
            session_id=session_id,
            user_id=user_id,
            task_status_counts={"queued": 1, "running": 1, "failed": 1},
            active_tasks=[
                {"id": 1, "task_type": "extract_l1", "status": "queued"},
                {"id": 2, "task_type": "build_l2", "status": "running"},
            ],
            failed_tasks=[{"id": 3, "task_type": "refresh_persona", "status": "failed"}],
            pipeline_state={
                "pending_conversation_count": 2,
                "last_failed_stage": "build_l2",
            },
            warnings=["仍有 queued/pending/running 后台任务，关闭宿主前建议确认 worker 是否仍在消费。"],
            next_actions=["保持 RQ worker 运行；如果进程刚重启，worker 会执行 recover_interrupted_tasks() 收口旧任务。"],
        )

    monkeypatch.setattr(MemoHostAdapter, "inspect_shutdown_flush", fake_inspect_shutdown_flush)

    status = await adapter.shutdown(session_id="s1", user_id="u1")

    assert status.shutdown_flush_report["can_shutdown_safely"] is False
    assert status.shutdown_flush_report["task_status_counts"]["running"] == 1
    assert status.config_summary["shutdown_flush_report"]["active_tasks"][0]["task_type"] == "extract_l1"
    assert any("queued/pending/running" in warning for warning in status.warnings)
    assert any(
        call[0] == "capture_error"
        and call[1]["dedupe_key"] == "agent_error:no_turn:shutdown_flush"
        and call[1]["content_json"]["flush_report"]["can_shutdown_safely"] is False
        for call in adapter.memo_service.kernel.calls
    )


def test_host_shutdown_flush_report_to_dict():
    """关闭报告是稳定 dict，方便外部宿主直接写日志或展示。"""

    report = HostShutdownFlushReport(
        can_shutdown_safely=False,
        session_id="s1",
        user_id="u1",
        task_status_counts={"queued": 1},
        active_tasks=[{"id": 1}],
        failed_tasks=[],
        pipeline_state={"pending_conversation_count": 1},
        warnings=["有未完成任务"],
        next_actions=["启动 worker"],
        pipeline_stage_status={"stages": {"l1": {"status": "ready"}}},
        task_stage_status={"stages": {"embedding": {"status": "active"}}},
        blocking_summary={"blocking_stage": "embedding", "has_blocker": True},
    )

    data = report.to_dict()

    assert data["session_id"] == "s1"
    assert data["task_status_counts"] == {"queued": 1}
    assert data["pipeline_state"]["pending_conversation_count"] == 1
    assert data["pipeline_stage_status"]["stages"]["l1"]["status"] == "ready"
    assert data["task_stage_status"]["stages"]["embedding"]["status"] == "active"
    assert data["blocking_summary"]["blocking_stage"] == "embedding"
    assert data["actions_executed"] == []
    assert data["wait_result"] is None


@pytest.mark.asyncio
async def test_host_adapter_active_shutdown_flush_runs_recovery_and_idle_scan(monkeypatch):
    """active_flush=True 时，adapter 应主动调用 worker recovery 和 idle scan。"""

    adapter = MemoHostAdapter(memo_service=FakeMemoService())
    calls: list[tuple[str, str, str | None, str | None]] = []

    async def fake_recover_interrupted_tasks(reason, *, user_id=None, session_id=None):
        calls.append(("recover", reason, user_id, session_id))
        return {"recovered_count": 1, "task_ids": [7], "scope": {"user_id": user_id, "session_id": session_id}}

    async def fake_scan_idle_pipeline_states(reason, *, user_id=None, session_id=None):
        calls.append(("idle_scan", reason, user_id, session_id))
        return {"status": "done", "scheduled_count": 1, "scope": {"user_id": user_id, "session_id": session_id}}

    async def fake_inspect_shutdown_flush(self, *, session_id=None, user_id=None, task_limit=200):
        return HostShutdownFlushReport(
            can_shutdown_safely=True,
            session_id=session_id,
            user_id=user_id,
            task_status_counts={"done": 2},
            active_tasks=[],
            failed_tasks=[],
            pipeline_state={"pending_conversation_count": 0},
            warnings=[],
            next_actions=["当前范围没有明显未完成任务，可以安全关闭宿主。"],
        )

    monkeypatch.setattr("app.workers.tasks.recover_interrupted_tasks", fake_recover_interrupted_tasks)
    monkeypatch.setattr("app.workers.tasks.scan_idle_pipeline_states", fake_scan_idle_pipeline_states)
    monkeypatch.setattr(MemoHostAdapter, "inspect_shutdown_flush", fake_inspect_shutdown_flush)

    status = await adapter.shutdown(session_id="s1", user_id="u1", active_flush=True)

    assert calls == [
        ("recover", "host_adapter_shutdown_flush", "u1", "s1"),
        ("idle_scan", "host_adapter_shutdown_flush", "u1", "s1"),
    ]
    assert status.shutdown_flush_report["actions_executed"] == [
        "recover_interrupted_tasks",
        "scan_idle_pipeline_states",
    ]
    assert status.shutdown_flush_report["recovery_result"]["recovered_count"] == 1
    assert status.shutdown_flush_report["recovery_result"]["scope"] == {"user_id": "u1", "session_id": "s1"}
    assert status.shutdown_flush_report["idle_scan_result"]["scheduled_count"] == 1
    assert status.shutdown_flush_report["idle_scan_result"]["scope"] == {"user_id": "u1", "session_id": "s1"}


@pytest.mark.asyncio
async def test_host_adapter_active_shutdown_flush_can_disable_recovery(monkeypatch):
    """宿主可以只做 idle scan，不触发全局任务 recovery。"""

    adapter = MemoHostAdapter(memo_service=FakeMemoService())
    calls: list[str] = []

    async def fake_recover_interrupted_tasks(reason, *, user_id=None, session_id=None):
        calls.append("recover")
        return {}

    async def fake_scan_idle_pipeline_states(reason, *, user_id=None, session_id=None):
        calls.append("idle_scan")
        return {"status": "done", "scheduled_count": 0}

    async def fake_inspect_shutdown_flush(self, *, session_id=None, user_id=None, task_limit=200):
        return HostShutdownFlushReport(
            can_shutdown_safely=True,
            session_id=session_id,
            user_id=user_id,
            task_status_counts={},
            active_tasks=[],
            failed_tasks=[],
            pipeline_state=None,
            warnings=[],
            next_actions=[],
        )

    monkeypatch.setattr("app.workers.tasks.recover_interrupted_tasks", fake_recover_interrupted_tasks)
    monkeypatch.setattr("app.workers.tasks.scan_idle_pipeline_states", fake_scan_idle_pipeline_states)
    monkeypatch.setattr(MemoHostAdapter, "inspect_shutdown_flush", fake_inspect_shutdown_flush)

    status = await adapter.shutdown(session_id="s1", user_id="u1", active_flush=True, recover_tasks=False)

    assert calls == ["idle_scan"]
    assert status.shutdown_flush_report["actions_executed"] == ["scan_idle_pipeline_states"]
    assert status.shutdown_flush_report["recovery_result"] is None


@pytest.mark.asyncio
async def test_host_adapter_active_shutdown_flush_can_wait_until_safe(monkeypatch):
    """宿主可选择等待当前 user/session 的后台任务清空，适合插件安全卸载。"""

    adapter = MemoHostAdapter(memo_service=FakeMemoService())
    inspect_calls: list[int] = []
    sleep_calls: list[float] = []

    async def fake_recover_interrupted_tasks(reason, *, user_id=None, session_id=None):
        return {"recovered_count": 0, "scope": {"user_id": user_id, "session_id": session_id}}

    async def fake_scan_idle_pipeline_states(reason, *, user_id=None, session_id=None):
        return {"scheduled_count": 0, "scope": {"user_id": user_id, "session_id": session_id}}

    async def fake_sleep(seconds):
        sleep_calls.append(seconds)

    async def fake_inspect_shutdown_flush(self, *, session_id=None, user_id=None, task_limit=200):
        inspect_calls.append(len(inspect_calls) + 1)
        safe = len(inspect_calls) >= 2
        return HostShutdownFlushReport(
            can_shutdown_safely=safe,
            session_id=session_id,
            user_id=user_id,
            task_status_counts={} if safe else {"running": 1},
            active_tasks=[] if safe else [{"id": 1, "status": "running"}],
            failed_tasks=[],
            pipeline_state={"pending_conversation_count": 0},
            warnings=[] if safe else ["仍有后台任务。"],
            next_actions=["当前范围没有明显未完成任务，可以安全关闭宿主。"] if safe else ["等待 worker。"],
        )

    monkeypatch.setattr("app.workers.tasks.recover_interrupted_tasks", fake_recover_interrupted_tasks)
    monkeypatch.setattr("app.workers.tasks.scan_idle_pipeline_states", fake_scan_idle_pipeline_states)
    monkeypatch.setattr("app.adapters.host_adapter.asyncio.sleep", fake_sleep)
    monkeypatch.setattr(MemoHostAdapter, "inspect_shutdown_flush", fake_inspect_shutdown_flush)

    status = await adapter.shutdown(
        session_id="s1",
        user_id="u1",
        active_flush=True,
        wait_for_flush=True,
        flush_timeout_seconds=1,
        flush_poll_interval_seconds=0.01,
    )

    assert status.shutdown_flush_report["can_shutdown_safely"] is True
    assert status.shutdown_flush_report["wait_result"]["completed"] is True
    assert status.shutdown_flush_report["wait_result"]["poll_count"] == 1
    assert sleep_calls == [0.05]


@pytest.mark.asyncio
async def test_host_adapter_active_shutdown_flush_wait_timeout(monkeypatch):
    """等待超时后不假装安全关闭，而是把超时原因写进报告。"""

    adapter = MemoHostAdapter(memo_service=FakeMemoService())

    async def fake_recover_interrupted_tasks(reason, *, user_id=None, session_id=None):
        return {"recovered_count": 0}

    async def fake_scan_idle_pipeline_states(reason, *, user_id=None, session_id=None):
        return {"scheduled_count": 0}

    async def fake_inspect_shutdown_flush(self, *, session_id=None, user_id=None, task_limit=200):
        return HostShutdownFlushReport(
            can_shutdown_safely=False,
            session_id=session_id,
            user_id=user_id,
            task_status_counts={"running": 1},
            active_tasks=[{"id": 1, "status": "running"}],
            failed_tasks=[],
            pipeline_state={"pending_conversation_count": 1},
            warnings=["仍有后台任务。"],
            next_actions=["等待 worker。"],
        )

    monkeypatch.setattr("app.workers.tasks.recover_interrupted_tasks", fake_recover_interrupted_tasks)
    monkeypatch.setattr("app.workers.tasks.scan_idle_pipeline_states", fake_scan_idle_pipeline_states)
    monkeypatch.setattr(MemoHostAdapter, "inspect_shutdown_flush", fake_inspect_shutdown_flush)

    status = await adapter.shutdown(
        session_id="s1",
        user_id="u1",
        active_flush=True,
        wait_for_flush=True,
        flush_timeout_seconds=0,
    )

    assert status.shutdown_flush_report["can_shutdown_safely"] is False
    assert status.shutdown_flush_report["wait_result"]["completed"] is False
    assert status.shutdown_flush_report["wait_result"]["poll_count"] == 0
    assert any("等待超时" in warning for warning in status.shutdown_flush_report["warnings"])
    assert any(
        call[0] == "capture_error" and call[1]["content_json"]["stage"] == "shutdown_flush"
        for call in adapter.memo_service.kernel.calls
    )
