"""memo CLI 测试：验证运维入口只做薄封装，不绕过核心服务。"""

import re
from pathlib import Path
from types import SimpleNamespace

from app.ops import cli


def test_operation_docs_only_reference_real_cli_commands():
    """运维文档里的 memo CLI 命令必须真实存在，避免排障手册写成空入口。"""

    parser = cli.build_parser()
    command_choices = set(parser._subparsers._group_actions[0].choices)
    repo_root = Path(__file__).resolve().parents[1]
    docs = [
        repo_root / "README.md",
        repo_root / "OPERATIONS_RUNBOOK.md",
    ]

    referenced_commands: set[str] = set()
    for doc_path in docs:
        text = doc_path.read_text(encoding="utf-8")
        # 文档里统一约定用 `python -m app.ops.cli ...` 的形式引用命令，测试据此
        # 反查所有被写进 runbook/README 的子命令。
        referenced_commands.update(re.findall(r"python -m app\.ops\.cli ([a-z0-9-]+)", text))

    assert referenced_commands
    # 子集关系能防止“文档写了不存在命令”，同时允许 CLI 里保留更多内部命令。
    assert referenced_commands <= command_choices


def test_cli_check_delegates_to_service_checker(monkeypatch):
    """memo check 应调用已有连通性检查脚本，并返回其退出码。"""

    called = []

    def fake_check():
        called.append("check")
        return 7

    monkeypatch.setattr(cli, "_run_check_services", fake_check)

    # CLI 这里只做参数分发，返回码应该原样透传给 shell/脚本调用方。
    assert cli.main(["check"]) == 7
    assert called == ["check"]


def test_cli_worker_delegates_to_worker_entry(monkeypatch):
    """memo worker 应直接启动 worker 入口，不复制 worker 逻辑。"""

    called = []
    monkeypatch.setattr(cli, "run_worker", lambda: called.append("worker"))

    assert cli.main(["worker"]) == 0
    assert called == ["worker"]


def test_cli_config_prints_safe_summary(monkeypatch, capsys):
    """memo config 应输出脱敏配置摘要，不打印真实 API key。"""

    monkeypatch.setattr(
        cli,
        "_build_safe_config_summary",
        lambda: {
            "app": {"name": "memo"},
            "text_models": {"agent_chat": {"api_key_configured": True}},
        },
    )

    assert cli.main(["config"]) == 0
    output = capsys.readouterr().out
    # 配置排障允许暴露“是否已配置”，但不能把真实 key 打出来。
    assert '"api_key_configured": true' in output
    assert "sk-" not in output


def test_cli_migrations_prints_readonly_status(monkeypatch, capsys):
    """memo migrations 只读输出 Alembic 状态，不执行 upgrade。"""

    monkeypatch.setattr(
        cli,
        "_check_alembic_migrations",
        lambda: {"up_to_date": True, "heads": ["h1"], "current_versions": ["h1"], "error": None},
    )

    assert cli.main(["migrations"]) == 0
    output = capsys.readouterr().out
    assert '"up_to_date": true' in output
    assert '"heads"' in output


def test_cli_retrieval_status_prints_readonly_report(monkeypatch, capsys):
    """memo retrieval-status 应只读输出检索后端状态。"""

    monkeypatch.setattr(
        cli,
        "_build_retrieval_status",
        lambda: {
            "strategy": "hybrid",
            "keyword_backend": "like_bm25",
            "readiness": "fallback_keyword_lane",
        },
    )

    assert cli.main(["retrieval-status"]) == 0
    output = capsys.readouterr().out
    assert '"strategy": "hybrid"' in output
    assert '"keyword_backend": "like_bm25"' in output


def test_cli_host_contract_prints_adapter_contract(monkeypatch, capsys):
    """memo host-contract 应输出外部宿主接入契约，方便非 demo agent 对接。"""

    monkeypatch.setattr(
        cli,
        "_build_host_contract",
        lambda: {
            "contract_version": "memo-host-adapter/v1",
            "event_contracts": {
                "user_message": {"default_dedupe_key": "user_input:{turn_id}"},
                "memory_injection": {"default_dedupe_key": "memory_injection:{turn_id}"},
            },
        },
    )

    assert cli.main(["host-contract"]) == 0
    output = capsys.readouterr().out
    assert '"contract_version": "memo-host-adapter/v1"' in output
    assert "user_input:{turn_id}" in output
    assert "memory_injection:{turn_id}" in output


def test_cli_runbook_prints_machine_readable_steps(monkeypatch, capsys):
    """memo runbook 应输出机器可读排障步骤，不连接数据库或执行任务。"""

    fake_settings = SimpleNamespace(TARGET_FILE_SANDBOX="/tmp/memo")
    monkeypatch.setattr(cli, "get_settings", lambda: fake_settings)

    assert cli.main(["runbook", "--issue", "recall-miss", "--user-id", "u1", "--session-id", "s1"]) == 0
    output = capsys.readouterr().out
    # runbook 既要给人看，也要给外部 agent/脚本消费，所以这里锁 JSON 字段和
    # 建议执行命令两类输出。
    assert '"operation": "runbook"' in output
    assert '"recall-miss"' in output
    assert "python -m app.ops.cli retrieval-status" in output
    assert "python -m app.ops.cli reindex --doc-type all --user-id u1 --dry-run" in output
    assert "python -m app.ops.cli preflight --action reindex --doc-type all --user-id u1" in output
    assert '"execute_requires_explicit_flag": true' in output


def test_cli_runbook_host_integration_guides_external_agent_debug(monkeypatch, capsys):
    """host-integration runbook 应覆盖外部宿主契约、gateway 示例和 shutdown 恢复。"""

    fake_settings = SimpleNamespace(TARGET_FILE_SANDBOX="/tmp/memo")
    monkeypatch.setattr(cli, "get_settings", lambda: fake_settings)

    assert cli.main(["runbook", "--issue", "host-integration", "--user-id", "u1", "--session-id", "s1"]) == 0
    output = capsys.readouterr().out
    assert '"host-integration"' in output
    assert "python -m app.ops.cli host-contract" in output
    assert "python examples/host_adapter_gateway.py --host 127.0.0.1 --port 8765" in output
    assert "python -m app.ops.cli preflight --action recover --user-id u1 --session-id s1" in output


def test_cli_preflight_cleanup_reuses_dry_run(monkeypatch, capsys):
    """memo preflight cleanup 应复用 cleanup dry-run，先解释影响面再给 execute 命令。"""

    seen = []

    async def fake_cleanup(args):
        seen.append((args.user_id, args.session_id, args.execute))
        return {
            "dry_run": not args.execute,
            "mysql_counts": {"memory_events": 2, "memories": 1},
            "vector_docs": {"count": 3},
            "sandbox_paths": ["/tmp/memo/a", "/tmp/memo/b"],
            "consistency": {
                "orphan_projection_files": {
                    "scenario_blocks": {"count": 1},
                    "recall_traces": {"count": 0},
                }
            },
            "impact_summary": {
                "affected_layers": ["L0 truth", "Milvus vector index"],
                "affected_mysql_tables": {"memory_events": 2, "memories": 1},
                "vector_doc_count": 3,
                "sandbox_path_count": 2,
                "deletes_mysql_truth": True,
            },
        }

    monkeypatch.setattr(cli, "_run_cleanup", fake_cleanup)

    assert cli.main(["preflight", "--action", "cleanup", "--user-id", "u1", "--session-id", "s1"]) == 0
    output = capsys.readouterr().out
    # preflight 的关键不是执行清理，而是把影响面提升成结构化摘要给前端展示。
    assert seen == [("u1", "s1", False)]
    assert '"operation": "preflight"' in output
    assert '"source": "cleanup_dry_run"' in output
    assert '"risk_level": "danger"' in output
    assert '"affected_layers": [' in output
    assert '"affected_mysql_tables": {' in output
    assert '"memory_events": 2' in output
    assert '"vector_doc_count": 3' in output
    assert '"sandbox_path_count": 2' in output
    assert '"scenario_blocks": 1' in output
    assert "python -m app.ops.cli cleanup --user-id u1 --session-id s1 --execute" in output


def test_cli_preflight_reindex_summary_exposes_candidate_counts(monkeypatch, capsys):
    """reindex preflight 应把候选计数提升到统一 summary，方便 UI 展示。"""

    async def fake_preview(args):
        return {
            "dry_run": True,
            "doc_type": args.doc_type,
            "candidate_counts": {"memory": 3, "scenario": 1},
            "total_candidates": 4,
            "next_action": "确认范围无误后执行 reindex。",
        }

    monkeypatch.setattr(cli, "_preview_reindex", fake_preview)

    assert cli.main(["preflight", "--action", "reindex", "--doc-type", "memory", "--user-id", "u1"]) == 0
    output = capsys.readouterr().out
    assert '"source": "reindex_dry_run"' in output
    assert '"reindex_candidate_counts": {' in output
    assert '"memory": 3' in output
    assert '"scenario": 1' in output
    assert '"risk_level": "safe"' in output


def test_cli_preflight_returns_structured_error_when_preview_fails(monkeypatch, capsys):
    """preflight 遇到数据库等集成异常时，应返回结构化错误而不是直接崩溃。"""

    async def fake_preview(args):
        raise RuntimeError("database down")

    monkeypatch.setattr(cli, "_preview_reindex", fake_preview)

    assert cli.main(["preflight", "--action", "reindex", "--doc-type", "memory", "--user-id", "u1"]) == 0
    output = capsys.readouterr().out
    # 失败也要留在统一 JSON 通道里，否则上层 UI/agent 只能靠 stderr 猜异常类型。
    assert '"operation": "preflight"' in output
    assert '"action": "reindex"' in output
    assert '"status": "failed"' in output
    assert "database down" in output
    assert "app.ops.cli check" in output


def test_cli_preflight_recover_reuses_dry_run(monkeypatch, capsys):
    """recover preflight 应只做 dry-run 检查，并给出 execute --wait 命令。"""

    seen = []

    async def fake_recover(args):
        seen.append((args.user_id, args.session_id, args.execute, args.wait))
        return {"operation": "recover", "dry_run": not args.execute}

    monkeypatch.setattr(cli, "_run_recover", fake_recover)

    assert cli.main(["preflight", "--action", "recover", "--user-id", "u1", "--session-id", "s1"]) == 0
    output = capsys.readouterr().out
    assert seen == [("u1", "s1", False, False)]
    assert '"source": "recover_dry_run"' in output
    assert '"risk_level": "medium"' in output
    assert "memo_tasks" in output
    assert "python -m app.ops.cli recover --user-id u1 --session-id s1 --execute --wait" in output


def test_cli_preflight_pipeline_retry_reuses_stage_preview(monkeypatch, capsys):
    """pipeline-retry preflight 应只预览指定阶段，不直接重新入队。"""

    seen = []

    async def fake_retry(args):
        seen.append((args.user_id, args.session_id, args.stage, args.execute))
        return {"operation": "pipeline_retry", "stage": args.stage, "dry_run": not args.execute}

    monkeypatch.setattr(cli, "_run_pipeline_retry", fake_retry)

    assert cli.main(["preflight", "--action", "pipeline-retry", "--user-id", "u1", "--session-id", "s1", "--stage", "l2"]) == 0
    output = capsys.readouterr().out
    assert seen == [("u1", "s1", "l2", False)]
    assert '"source": "pipeline_retry_dry_run"' in output
    assert '"risk_level": "medium"' in output
    assert "RQ queue" in output
    assert "python -m app.ops.cli pipeline-retry --user-id u1 --session-id s1 --stage l2 --execute" in output


def test_cli_preflight_rollback_outputs_static_risk_without_reading_snapshot(monkeypatch, capsys):
    """snapshot 型 preflight 只输出风险和预览命令，不复制 rollback 业务逻辑。"""

    assert cli.main(
        [
            "preflight",
            "--action",
            "persona-rollback",
            "--user-id",
            "u1",
            "--session-id",
            "s1",
            "--snapshot-path",
            "/tmp/p.json",
        ]
    ) == 0
    output = capsys.readouterr().out
    assert '"mode": "static_snapshot_preflight"' in output
    assert '"affected_layers"' in output
    assert "python -m app.ops.cli persona-rollback --user-id u1 --session-id s1 --snapshot-path /tmp/p.json --execute" in output


def test_build_host_contract_uses_host_adapter(monkeypatch):
    """契约构造应复用 MemoHostAdapter，避免 CLI 自己复制一份字段定义。"""

    class FakeAdapter:
        def contract_snapshot(self):
            return {"contract_version": "fake-contract"}

    monkeypatch.setattr("app.adapters.host_adapter.MemoHostAdapter", lambda: FakeAdapter())

    assert cli._build_host_contract() == {"contract_version": "fake-contract"}


def test_build_safe_config_summary_hides_all_keys(monkeypatch):
    """配置摘要可以展示模型路由，但不能展示真实密钥。"""

    fake_settings = SimpleNamespace(
        APP_NAME="memo",
        APP_ENV="dev",
        DEBUG=True,
        DATABASE_URL="mysql+asyncmy://root:secret@localhost/memo",
        ALEMBIC_DATABASE_URL="mysql+pymysql://root:secret@localhost/memo",
        REDIS_URL="redis://:secret@localhost:6379/8",
        RQ_QUEUE_NAME="memo",
        MILVUS_HOST="127.0.0.1",
        MILVUS_PORT=19530,
        TARGET_FILE_SANDBOX="/tmp/memo",
        EMBEDDING_PROVIDER="mlx",
        EMBEDDING_MODEL="Qwen3",
        EMBEDDING_BASE_URL="http://127.0.0.1:8000/v1",
        EMBEDDING_API_KEY="sk-secret",
        recall_config_snapshot={"strategy": "hybrid"},
    )
    monkeypatch.setattr(cli, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(
        cli,
        "get_all_text_model_configs",
        lambda: {
            "agent_chat": {
                "provider": "openai-compatible",
                "model": "gpt-x",
                "base_url": "https://example.test/v1",
                "api_key": "sk-secret",
                "context_window": 100,
                "output_window": 10,
            }
        },
    )

    summary = cli._build_safe_config_summary()

    assert summary["text_models"]["agent_chat"]["api_key_configured"] is True
    assert summary["embedding"]["api_key_configured"] is True
    assert "sk-secret" not in str(summary)
    assert "root:secret" not in str(summary)


def test_cli_export_diagnostic_uses_existing_exporter(monkeypatch, tmp_path, capsys):
    """memo export-diagnostic 应复用 scripts.export_diagnostic 的能力。"""

    exported: list[object] = []

    def fake_export(args):
        exported.append((args.user_id, args.session_id, args.output_dir, args.limit, args.no_archive))
        return tmp_path / "diagnostic.tar.gz"

    monkeypatch.setattr(cli, "_run_export_diagnostic", fake_export)

    assert cli.main(["export-diagnostic", "--user-id", "u1", "--session-id", "s1", "--limit", "10", "--no-archive"]) == 0
    assert exported == [("u1", "s1", None, 10, True)]
    assert "diagnostic.tar.gz" in capsys.readouterr().out


def test_cli_reindex_enqueues_task(monkeypatch, capsys):
    """memo reindex 只应入队重建任务，不直接改 MySQL 真源。"""

    async def fake_enqueue(args):
        assert args.doc_type == "memory"
        assert args.user_id == "u1"
        assert args.session_id == "s1"
        return "job-reindex"

    monkeypatch.setattr(cli, "_enqueue_reindex", fake_enqueue)

    assert cli.main(["reindex", "--doc-type", "memory", "--user-id", "u1", "--session-id", "s1"]) == 0
    output = capsys.readouterr().out
    assert '"task_type": "reindex_vectors"' in output
    assert '"rq_job_id": "job-reindex"' in output


def test_cli_reindex_dry_run_previews_without_enqueue(monkeypatch, capsys):
    """memo reindex --dry-run 应只解释影响范围，不创建 RQ 任务。"""

    called = []

    async def fake_preview(args):
        called.append(("preview", args.doc_type, args.user_id, args.session_id))
        return {
            "dry_run": True,
            "doc_type": args.doc_type,
            "candidate_counts": {"memory": 3},
            "next_action": "确认范围无误后，去掉 --dry-run 重新执行 memo reindex 入队。",
        }

    async def fake_enqueue(args):
        called.append(("enqueue", args.doc_type, args.user_id, args.session_id))
        return "job-should-not-run"

    monkeypatch.setattr(cli, "_preview_reindex", fake_preview)
    monkeypatch.setattr(cli, "_enqueue_reindex", fake_enqueue)

    assert cli.main(["reindex", "--doc-type", "memory", "--user-id", "u1", "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert called == [("preview", "memory", "u1", None)]
    assert '"dry_run": true' in output
    assert '"memory": 3' in output
    assert "job-should-not-run" not in output


def test_cli_cleanup_defaults_to_dry_run(monkeypatch, capsys):
    """memo cleanup 默认必须 dry-run，只有 --execute 才真正执行删除。"""

    seen = []

    async def fake_cleanup(args):
        seen.append((args.user_id, args.session_id, args.execute))
        return {"dry_run": not args.execute, "user_id": args.user_id}

    monkeypatch.setattr(cli, "_run_cleanup", fake_cleanup)

    assert cli.main(["cleanup", "--user-id", "u1"]) == 0
    assert seen == [("u1", None, False)]
    assert '"dry_run": true' in capsys.readouterr().out


def test_cli_cleanup_execute_is_explicit(monkeypatch, capsys):
    """带 --execute 时 cleanup 才进入真实执行模式。"""

    async def fake_cleanup(args):
        return {"dry_run": not args.execute, "session_id": args.session_id}

    monkeypatch.setattr(cli, "_run_cleanup", fake_cleanup)

    assert cli.main(["cleanup", "--user-id", "u1", "--session-id", "s1", "--execute"]) == 0
    output = capsys.readouterr().out
    assert '"dry_run": false' in output
    assert '"session_id": "s1"' in output


def test_cli_cleanup_orphans_defaults_to_dry_run(monkeypatch, capsys):
    """cleanup-orphans 默认只预览孤儿副本，不删除 MySQL 真源或文件。"""
    seen = []

    async def fake_cleanup_orphans(args):
        seen.append((args.user_id, args.session_id, args.execute))
        return {"operation": "cleanup_orphans", "dry_run": not args.execute, "user_id": args.user_id}

    monkeypatch.setattr(cli, "_run_cleanup_orphans", fake_cleanup_orphans)

    assert cli.main(["cleanup-orphans", "--user-id", "u1"]) == 0
    output = capsys.readouterr().out

    assert seen == [("u1", None, False)]
    assert '"operation": "cleanup_orphans"' in output
    assert '"dry_run": true' in output


def test_cli_cleanup_orphans_execute_is_explicit(monkeypatch, capsys):
    """cleanup-orphans 带 --execute 时才执行孤儿副本清理。"""

    async def fake_cleanup_orphans(args):
        return {"operation": "cleanup_orphans", "dry_run": not args.execute, "session_id": args.session_id}

    monkeypatch.setattr(cli, "_run_cleanup_orphans", fake_cleanup_orphans)

    assert cli.main(["cleanup-orphans", "--user-id", "u1", "--session-id", "s1", "--execute"]) == 0
    output = capsys.readouterr().out

    assert '"dry_run": false' in output
    assert '"session_id": "s1"' in output


def test_cli_archive_requires_session_and_defaults_to_dry_run(monkeypatch, capsys):
    """archive 是 session 级热索引归档，默认也只 dry-run。"""

    async def fake_archive(args):
        return {"dry_run": not args.execute, "session_id": args.session_id}

    monkeypatch.setattr(cli, "_run_archive", fake_archive)

    assert cli.main(["archive", "--user-id", "u1", "--session-id", "s1"]) == 0
    output = capsys.readouterr().out
    assert '"dry_run": true' in output
    assert '"session_id": "s1"' in output


def test_cli_persona_rollback_defaults_to_dry_run(monkeypatch, tmp_path, capsys):
    """persona-rollback 默认只预览，不应直接恢复旧画像。"""

    snapshot_path = tmp_path / "persona.json"

    async def fake_rollback(args):
        return {
            "dry_run": not args.execute,
            "operation": "persona_rollback",
            "user_id": args.user_id,
            "session_id": args.session_id,
            "snapshot_path": args.snapshot_path,
        }

    monkeypatch.setattr(cli, "_run_persona_rollback", fake_rollback)

    assert cli.main(["persona-rollback", "--user-id", "u1", "--snapshot-path", str(snapshot_path)]) == 0
    output = capsys.readouterr().out
    assert '"dry_run": true' in output
    assert '"operation": "persona_rollback"' in output


def test_cli_scenario_rollback_defaults_to_dry_run(monkeypatch, tmp_path, capsys):
    """scenario-rollback 默认只预览，不应直接恢复 L2 场景块。"""

    snapshot_path = tmp_path / "scenario.json"

    async def fake_rollback(args):
        return {
            "dry_run": not args.execute,
            "operation": "scenario_rollback",
            "user_id": args.user_id,
            "session_id": args.session_id,
            "snapshot_path": args.snapshot_path,
        }

    monkeypatch.setattr(cli, "_run_scenario_rollback", fake_rollback)

    assert cli.main(["scenario-rollback", "--user-id", "u1", "--snapshot-path", str(snapshot_path)]) == 0
    output = capsys.readouterr().out
    assert '"dry_run": true' in output
    assert '"operation": "scenario_rollback"' in output


def test_cli_pipeline_retry_defaults_to_dry_run(monkeypatch, capsys):
    """pipeline-retry 默认只预览，不应直接重新入队。"""

    seen = []

    async def fake_pipeline_retry(args):
        seen.append((args.user_id, args.session_id, args.stage, args.execute))
        return {
            "dry_run": not args.execute,
            "operation": "pipeline_retry",
            "stage": args.stage,
            "job_would_enqueue": True,
        }

    monkeypatch.setattr(cli, "_run_pipeline_retry", fake_pipeline_retry)

    assert cli.main(["pipeline-retry", "--user-id", "u1", "--session-id", "s1", "--stage", "l2"]) == 0
    output = capsys.readouterr().out
    assert seen == [("u1", "s1", "l2", False)]
    assert '"dry_run": true' in output
    assert '"operation": "pipeline_retry"' in output


def test_cli_pipeline_status_is_read_only(monkeypatch, capsys):
    """pipeline-status 只读输出 checkpoint 状态，不需要 --execute。"""

    seen = []

    async def fake_pipeline_status(args):
        seen.append((args.user_id, args.session_id))
        return {
            "operation": "pipeline_status",
            "user_id": args.user_id,
            "session_id": args.session_id,
            "pipeline_status": {"needs_attention": True},
        }

    monkeypatch.setattr(cli, "_run_pipeline_status", fake_pipeline_status)

    assert cli.main(["pipeline-status", "--user-id", "u1", "--session-id", "s1"]) == 0
    output = capsys.readouterr().out
    assert seen == [("u1", "s1")]
    assert '"operation": "pipeline_status"' in output
    assert '"needs_attention": true' in output


def test_cli_pipeline_retry_execute_is_explicit(monkeypatch, capsys):
    """带 --execute 时 pipeline-retry 才真正重新入队对应阶段。"""

    seen = []

    async def fake_pipeline_retry(args):
        seen.append((args.user_id, args.session_id, args.stage, args.execute))
        return {"dry_run": not args.execute, "status": "queued", "rq_job_id": "job-l1"}

    monkeypatch.setattr(cli, "_run_pipeline_retry", fake_pipeline_retry)

    assert cli.main(["pipeline-retry", "--user-id", "u1", "--session-id", "s1", "--stage", "l1", "--execute"]) == 0
    output = capsys.readouterr().out
    assert seen == [("u1", "s1", "l1", True)]
    assert '"dry_run": false' in output
    assert '"rq_job_id": "job-l1"' in output


def test_cli_recover_defaults_to_dry_run(monkeypatch, capsys):
    """memo recover 默认只做 shutdown flush 检查，不主动改任务状态。"""

    seen = []

    async def fake_recover(args):
        seen.append((args.user_id, args.session_id, args.execute, args.wait))
        return {"dry_run": not args.execute, "operation": "recover", "user_id": args.user_id}

    monkeypatch.setattr(cli, "_run_recover", fake_recover)

    assert cli.main(["recover", "--user-id", "u1"]) == 0
    output = capsys.readouterr().out
    assert seen == [("u1", None, False, False)]
    assert '"dry_run": true' in output
    assert '"operation": "recover"' in output


def test_cli_recover_execute_can_wait_and_scope(monkeypatch, capsys):
    """带 --execute 时 recover 才触发 active flush，并保留 user/session 范围。"""

    seen = []

    async def fake_recover(args):
        seen.append(
            {
                "user_id": args.user_id,
                "session_id": args.session_id,
                "execute": args.execute,
                "wait": args.wait,
                "timeout": args.timeout,
                "poll_interval": args.poll_interval,
                "no_scan_idle": args.no_scan_idle,
            }
        )
        return {"dry_run": not args.execute, "report": {"can_shutdown_safely": True}}

    monkeypatch.setattr(cli, "_run_recover", fake_recover)

    assert (
        cli.main(
            [
                "recover",
                "--user-id",
                "u1",
                "--session-id",
                "s1",
                "--execute",
                "--wait",
                "--timeout",
                "1.5",
                "--poll-interval",
                "0.1",
                "--no-scan-idle",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert seen == [
        {
            "user_id": "u1",
            "session_id": "s1",
            "execute": True,
            "wait": True,
            "timeout": 1.5,
            "poll_interval": 0.1,
            "no_scan_idle": True,
        }
    ]
    assert '"dry_run": false' in output
    assert '"can_shutdown_safely": true' in output


def test_cli_reconcile_running_defaults_to_dry_run(monkeypatch, capsys):
    """reconcile-running 默认只预览候选，不直接改任务状态。"""

    seen = []

    async def fake_reconcile(args):
        seen.append((args.user_id, args.session_id, args.execute))
        return {"operation": "reconcile_running", "dry_run": not args.execute, "candidate_count": 2}

    monkeypatch.setattr(cli, "_run_reconcile_running", fake_reconcile)

    assert cli.main(["reconcile-running", "--user-id", "u1", "--session-id", "s1"]) == 0
    output = capsys.readouterr().out
    assert seen == [("u1", "s1", False)]
    assert '"operation": "reconcile_running"' in output
    assert '"dry_run": true' in output
    assert '"candidate_count": 2' in output


def test_cli_reconcile_running_execute_is_explicit(monkeypatch, capsys):
    """带 --execute 时 reconcile-running 才真正执行收口。"""

    seen = []

    async def fake_reconcile(args):
        seen.append((args.user_id, args.session_id, args.execute))
        return {"operation": "reconcile_running", "dry_run": not args.execute, "reconciled_count": 1}

    monkeypatch.setattr(cli, "_run_reconcile_running", fake_reconcile)

    assert cli.main(["reconcile-running", "--user-id", "u1", "--session-id", "s1", "--execute"]) == 0
    output = capsys.readouterr().out
    assert seen == [("u1", "s1", True)]
    assert '"dry_run": false' in output
    assert '"reconciled_count": 1' in output


def test_cli_playback_defaults_to_dry_run_and_writes_history(monkeypatch, capsys, tmp_path):
    """memo playback 默认 dry-run，并把质量摘要写入历史账本。"""

    history_path = tmp_path / "playback_history.jsonl"

    def fake_build_dry_run_report(*, user_id, session_id):
        return {
            "mode": "dry_run",
            "user_id": user_id,
            "session_id": session_id,
            "quality_summary": {"quality_gate": {"status": "not_evaluated"}},
        }

    async def fake_run_playback(**kwargs):
        raise AssertionError("dry-run should not call run_playback")

    def fake_append_playback_history(report, path):
        path.write_text("history\n", encoding="utf-8")
        assert report["mode"] == "dry_run"
        return path

    monkeypatch.setattr("scripts.run_memory_playback.build_dry_run_report", fake_build_dry_run_report)
    monkeypatch.setattr("scripts.run_memory_playback.run_playback", fake_run_playback)
    monkeypatch.setattr("scripts.run_memory_playback.append_playback_history", fake_append_playback_history)

    assert (
        cli.main(
            [
                "playback",
                "--user-id",
                "u1",
                "--session-id",
                "s1",
                "--history-path",
                str(history_path),
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert '"mode": "dry_run"' in output
    assert f'"history_path": "{history_path}"' in output
    assert history_path.read_text(encoding="utf-8") == "history\n"


def test_cli_playback_execute_can_skip_history(monkeypatch, capsys):
    """memo playback --execute --no-history 应执行真实回放但不写历史。"""

    calls = []

    def fake_build_dry_run_report(**kwargs):
        raise AssertionError("execute should not call dry-run report")

    async def fake_run_playback(*, user_id, session_id, message_limit):
        calls.append((user_id, session_id, message_limit))
        return {
            "mode": "execute",
            "user_id": user_id,
            "session_id": session_id,
            "quality_summary": {"quality_gate": {"status": "pass"}},
        }

    def fake_append_playback_history(report, path):
        raise AssertionError("--no-history should skip append")

    monkeypatch.setattr("scripts.run_memory_playback.build_dry_run_report", fake_build_dry_run_report)
    monkeypatch.setattr("scripts.run_memory_playback.run_playback", fake_run_playback)
    monkeypatch.setattr("scripts.run_memory_playback.append_playback_history", fake_append_playback_history)

    assert cli.main(["playback", "--user-id", "u1", "--session-id", "s1", "--message-limit", "7", "--execute", "--no-history"]) == 0
    output = capsys.readouterr().out
    assert calls == [("u1", "s1", 7)]
    assert '"mode": "execute"' in output
    assert "history_path" not in output


def test_cli_playback_history_prints_readonly_summary(monkeypatch, capsys, tmp_path):
    """memo playback-history 只读展示回放趋势，不执行真实回放。"""

    history_path = tmp_path / "playback_history.jsonl"
    seen = []

    def fake_load_playback_history(path, *, limit):
        seen.append((path, limit))
        return [{"session_id": "s1", "quality_gate_status": "pass"}]

    def fake_summarize_playback_history(records):
        return {"available": True, "record_count": len(records), "status_counts": {"pass": 1}}

    monkeypatch.setattr("scripts.run_memory_playback.load_playback_history", fake_load_playback_history)
    monkeypatch.setattr("scripts.run_memory_playback.summarize_playback_history", fake_summarize_playback_history)

    assert cli.main(["playback-history", "--history-path", str(history_path), "--limit", "3"]) == 0
    output = capsys.readouterr().out

    assert seen == [(history_path, 3)]
    assert '"operation": "playback_history"' in output
    assert f'"history_path": "{history_path}"' in output
    assert '"record_count": 1' in output
    assert '"pass": 1' in output


def test_cli_persona_status_prints_drift_report(monkeypatch, capsys):
    """memo persona-status 应只读输出 L3 稳定性报告。"""

    class FakeService:
        async def get_persona_status(self, *, user_id, limit=5):
            return {
                "operation": "persona_status",
                "user_id": user_id,
                "status": "needs_review",
                "limit_seen": limit,
            }

    monkeypatch.setattr(cli, "MemoOpsService", lambda: FakeService())

    assert cli.main(["persona-status", "--user-id", "u1", "--limit", "2"]) == 0
    output = capsys.readouterr().out

    assert '"operation": "persona_status"' in output
    assert '"user_id": "u1"' in output
    assert '"status": "needs_review"' in output
    assert '"limit_seen": 2' in output


def test_cli_persona_review_defaults_to_dry_run(monkeypatch, tmp_path, capsys):
    """memo persona-review 默认只预览，不直接接受或拒绝候选画像。"""

    snapshot_path = tmp_path / "persona-review.json"
    snapshot_path.write_text("{}", encoding="utf-8")
    captured = []

    async def fake_review(args):
        captured.append((args.user_id, args.snapshot_path, args.action, args.execute))
        return {
            "operation": "persona_review_accept",
            "dry_run": not args.execute,
            "snapshot_path": args.snapshot_path,
        }

    monkeypatch.setattr(cli, "_run_persona_review", fake_review)

    assert cli.main(["persona-review", "--user-id", "u1", "--snapshot-path", str(snapshot_path), "--action", "accept"]) == 0
    output = capsys.readouterr().out

    assert captured == [("u1", str(snapshot_path), "accept", False)]
    assert '"operation": "persona_review_accept"' in output
    assert '"dry_run": true' in output


def test_cli_persona_review_list_prints_pending_reviews(monkeypatch, capsys):
    """memo persona-review-list 应只读输出待处理 review 候选。"""

    class FakeService:
        def list_persona_reviews(self, *, user_id, limit=20):
            return {
                "operation": "persona_review_list",
                "user_id": user_id,
                "limit": limit,
                "count": 1,
                "items": [{"snapshot_path": "/tmp/review.json", "persona_drift": {"drift_level": "high"}}],
            }

    monkeypatch.setattr(cli, "MemoOpsService", lambda: FakeService())

    assert cli.main(["persona-review-list", "--user-id", "u1", "--limit", "3"]) == 0
    output = capsys.readouterr().out

    assert '"operation": "persona_review_list"' in output
    assert '"count": 1' in output
    assert '"limit": 3' in output
    assert '"drift_level": "high"' in output


def test_run_recover_returns_structured_error_when_database_is_not_ready(monkeypatch):
    """recover 遇到迁移缺失等集成异常时，应给出结构化下一步建议。"""

    class FakeAdapter:
        async def inspect_shutdown_flush(self, **kwargs):
            raise RuntimeError("missing column")

    monkeypatch.setattr("app.adapters.host_adapter.MemoHostAdapter", lambda: FakeAdapter())
    args = cli.build_parser().parse_args(["recover", "--user-id", "u1"])

    result = cli.asyncio.run(cli._run_recover(args))

    assert result["status"] == "failed"
    assert result["dry_run"] is True
    assert "missing column" in result["error"]
    assert "alembic upgrade head" in result["next_action"]


def test_cli_export_diagnostic_default_output_path(monkeypatch, tmp_path):
    """默认诊断输出目录应落到 TARGET_FILE_SANDBOX/diagnostics 下。"""

    class FakeSettings:
        TARGET_FILE_SANDBOX = str(tmp_path)

    captured = []

    def fake_export_diagnostic(**kwargs):
        captured.append(kwargs)
        return Path(kwargs["output_dir"])

    monkeypatch.setattr(cli, "get_settings", lambda: FakeSettings())
    monkeypatch.setattr("scripts.export_diagnostic.export_diagnostic", fake_export_diagnostic)
    monkeypatch.setattr("scripts.export_diagnostic._now_stamp", lambda: "20260706-000000")

    args = cli.build_parser().parse_args(["export-diagnostic", "--user-id", "u1", "--session-id", "s1"])
    result = cli._run_export_diagnostic(args)

    assert result == tmp_path / "diagnostics" / "u1-s1-20260706-000000"
    assert captured[0]["make_archive"] is True
