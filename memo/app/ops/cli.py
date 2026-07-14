"""memo 运维命令行入口。

这个 CLI 对齐 TencentDB-Agent-Memory 的“可安装、可检查、可诊断、可维护”
发布形态。它只是薄封装：真正的业务逻辑仍然留在 MemoService、worker、
diagnostic export 和 lifecycle 模块里，避免命令行入口变成第二套内核。

注意：CLI 属于 ops 层，不是 L0/L1/L2/L3 主链代码。
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.integrations.llm import get_all_text_model_configs
from app.memo.service import MemoService
from app.ops.retrieval_ops import build_retrieval_backend_report
from app.ops.service import MemoOpsService
from app.workers.worker import run_worker


def _json_default(value: Any) -> str:
    """把 CLI 结果里少量非 JSON 对象转成字符串。"""

    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _print_json(payload: Any) -> None:
    """稳定打印 JSON，方便外部脚本读取 memo CLI 输出。"""

    print(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default))


def _configured(value: str | None) -> bool:
    """只暴露配置是否存在，不把密钥值打印到 CLI。"""

    return bool(value and str(value).strip())


def _build_safe_config_summary() -> dict[str, Any]:
    """生成不会泄露密钥的配置摘要。

    TencentDB-Agent-Memory 的插件形态很强调“启动前可检查”。这个摘要用于
    `memo config`：展示模型路由、数据库/队列/sandbox/Milvus 等关键信息，
    但 API key 只显示 configured 布尔值。
    """

    settings = get_settings()
    # text_models 单独展开是为了让人一眼看出 extract/scenario/persona
    # 是否真的走了不同模型，而不是只看到一个笼统的全局 llm 配置。
    text_models = {
        task: {
            "provider": config.get("provider"),
            "model": config.get("model"),
            "base_url": config.get("base_url"),
            "context_window": config.get("context_window"),
            "output_window": config.get("output_window"),
            "api_key_configured": _configured(config.get("api_key")),
        }
        for task, config in get_all_text_model_configs().items()
    }
    return {
        "app": {
            "name": settings.APP_NAME,
            "env": settings.APP_ENV,
            "debug": settings.DEBUG,
        },
        "database": {
            "async_driver": "asyncmy",
            "alembic_driver": "pymysql",
            "url_configured": _configured(settings.DATABASE_URL),
            "alembic_url_configured": _configured(settings.ALEMBIC_DATABASE_URL),
        },
        "redis": {
            "url_configured": _configured(settings.REDIS_URL),
            "queue_name": settings.RQ_QUEUE_NAME,
        },
        "milvus": {
            "host": settings.MILVUS_HOST,
            "port": settings.MILVUS_PORT,
        },
        "sandbox": {
            "path": settings.TARGET_FILE_SANDBOX,
        },
        "embedding": {
            "provider": settings.EMBEDDING_PROVIDER,
            "model": settings.EMBEDDING_MODEL,
            "base_url": settings.EMBEDDING_BASE_URL,
            "api_key_configured": _configured(settings.EMBEDDING_API_KEY),
        },
        "text_models": text_models,
        "recall": settings.recall_config_snapshot,
    }


def _check_alembic_migrations() -> dict[str, Any]:
    """检查数据库 Alembic 版本是否追上代码 head。

    这里不执行迁移，只读 `alembic_version` 和本地 versions 目录。这样
    `memo migrations` 可以作为安全的上线前检查：发现不一致时提示用户
    自己运行 `alembic upgrade head`。
    """

    from alembic.config import Config
    from alembic.script import ScriptDirectory
    from sqlalchemy import create_engine
    from sqlalchemy import text

    settings = get_settings()
    alembic_ini = Path(__file__).resolve().parents[2] / "alembic.ini"
    config = Config(str(alembic_ini))
    script = ScriptDirectory.from_config(config)
    heads = sorted(script.get_heads())

    current_versions: list[str] = []
    error: str | None = None
    try:
        # 这里只做版本比对，不执行升级；CLI 的职责是“发现问题并给出下一步”，
        # 不是在用户没确认时直接改数据库状态。
        engine = create_engine(settings.database_url_sync, future=True)
        with engine.connect() as connection:
            result = connection.execute(text("SELECT version_num FROM alembic_version"))
            current_versions = sorted(str(row[0]) for row in result)
        engine.dispose()
    except Exception as exc:  # pragma: no cover - 真实数据库异常由 CLI 输出承载
        error = f"{type(exc).__name__}: {exc}"

    up_to_date = bool(heads) and current_versions == heads and error is None
    return {
        "up_to_date": up_to_date,
        "heads": heads,
        "current_versions": current_versions,
        "alembic_ini": str(alembic_ini),
        "error": error,
        "next_action": (
            "数据库迁移已是最新。"
            if up_to_date
            else "如果 error 为空且 current_versions != heads，请运行：alembic upgrade head"
        ),
    }


def _run_check_services() -> int:
    """执行已有连通性检查脚本。

    保持延迟导入，避免普通 `memo --help` 也加载 httpx/redis/sqlalchemy 连接逻辑。
    """

    from scripts.check_services import main as check_services_main

    return int(check_services_main())


def _build_retrieval_status() -> dict[str, Any]:
    """只读输出 recall 检索后端状态。

    这个命令对齐 TencentDB-Agent-Memory 的 hybrid retrieval 运维视角：
    用户可以直接看到当前是 Milvus、关键词、还是混合召回；也能看到关键词
    lane 是否仍是 LIKE/BM25 兜底，避免把 demo 级实现误认为正式 FTS。
    """

    return build_retrieval_backend_report()


def _run_export_diagnostic(args: argparse.Namespace) -> Path:
    """调用已有 diagnostic export 能力。"""

    from scripts.export_diagnostic import export_diagnostic
    from scripts.export_diagnostic import _now_stamp

    default_root = Path(get_settings().TARGET_FILE_SANDBOX) / "diagnostics"
    session_part = args.session_id or "all-sessions"
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else default_root / f"{args.user_id}-{session_part}-{_now_stamp()}"
    )
    return export_diagnostic(
        user_id=args.user_id,
        session_id=args.session_id,
        output_dir=output_dir,
        limit=args.limit,
        make_archive=not args.no_archive,
    )


async def _enqueue_reindex(args: argparse.Namespace) -> str:
    """把 reindex_vectors 任务送进 RQ。"""

    service = MemoService()
    # 真正执行 reindex 时只负责入队，后续重建由 worker 完成；
    # 这样 CLI 不会自己承担长时间向量重建任务。
    return await service.enqueue_reindex_vectors(
        doc_type=args.doc_type,
        user_id=args.user_id,
        session_id=args.session_id,
    )


async def _preview_reindex(args: argparse.Namespace) -> dict[str, object]:
    """预览 reindex 影响范围，不创建 RQ 任务。"""

    service = MemoOpsService()
    return await service.preview_reindex_vectors(
        doc_type=args.doc_type,
        user_id=args.user_id,
        session_id=args.session_id,
    )


async def _run_cleanup(args: argparse.Namespace) -> dict[str, object]:
    """执行或预演 cleanup；默认 dry-run，必须显式 --execute 才真删。"""

    service = MemoOpsService()
    # CLI 默认 dry-run 的目的是把危险动作显式化：
    # 用户必须自己追加 --execute，才会真的删除真源和索引。
    return await service.cleanup_user_data(
        user_id=args.user_id,
        session_id=args.session_id,
        dry_run=not args.execute,
    )


async def _run_cleanup_orphans(args: argparse.Namespace) -> dict[str, object]:
    """执行或预演孤儿副本清理；不删除 MySQL 真源。"""

    service = MemoOpsService()
    # 这个命令只清理由索引/文件副本漂移造成的孤儿对象，真源记录仍然保留。
    return await service.cleanup_orphan_artifacts(
        user_id=args.user_id,
        session_id=args.session_id,
        dry_run=not args.execute,
    )


async def _run_archive(args: argparse.Namespace) -> dict[str, object]:
    """执行或预演 archive；只移除热向量索引，不删除 MySQL 真源。"""

    service = MemoOpsService()
    # archive 和 cleanup 的边界要非常清楚：
    # archive 只是减热索引体积，后续仍可通过 reindex 从真源恢复。
    return await service.archive_session_vectors(
        user_id=args.user_id,
        session_id=args.session_id,
        dry_run=not args.execute,
    )


async def _run_persona_rollback(args: argparse.Namespace) -> dict[str, object]:
    """从 persona snapshot 回滚 L3 画像；默认 dry-run。"""

    service = MemoOpsService()
    return await service.rollback_persona(
        user_id=args.user_id,
        snapshot_path=args.snapshot_path,
        dry_run=not args.execute,
        session_id=args.session_id,
    )


async def _run_persona_status(args: argparse.Namespace) -> dict[str, object]:
    """只读查看 L3 persona 稳定性和漂移信号。"""

    service = MemoOpsService()
    # status 是观察命令，不触发重算；适合先确认是否真的需要 review 或 rollback。
    return await service.get_persona_status(user_id=args.user_id, limit=args.limit)


async def _run_persona_review(args: argparse.Namespace) -> dict[str, object]:
    """人工接受或拒绝 high-drift persona review；默认 dry-run。"""

    service = MemoOpsService()
    # 默认 dry-run 是为了让操作者先看影响范围，避免误把候选画像直接设为 active。
    return await service.review_persona(
        user_id=args.user_id,
        snapshot_path=args.snapshot_path,
        action=args.action,
        dry_run=not args.execute,
        session_id=args.session_id,
    )


def _run_persona_review_list(args: argparse.Namespace) -> dict[str, object]:
    """只读列出 high-drift persona review 候选。"""

    service = MemoOpsService()
    return service.list_persona_reviews(user_id=args.user_id, limit=args.limit)


async def _run_scenario_rollback(args: argparse.Namespace) -> dict[str, object]:
    """从 scenario snapshot 回滚 L2 场景块；默认 dry-run。"""

    service = MemoOpsService()
    # 场景回滚会影响后续 persona 和 recall，因此保持与 persona rollback 一样的安全默认值。
    return await service.rollback_scenario(
        user_id=args.user_id,
        snapshot_path=args.snapshot_path,
        dry_run=not args.execute,
        session_id=args.session_id,
    )


async def _run_pipeline_retry(args: argparse.Namespace) -> dict[str, object]:
    """按 L1/L2/L3 阶段重试 pipeline；默认 dry-run。

    这不是重新发起整个记忆流水线，而是给卡住的 session 一个“从指定阶段
    重新入队”的维护入口，方便对齐 Tencent 风格的 checkpoint recovery。
    """

    service = MemoOpsService()
    return await service.retry_pipeline_stage(
        user_id=args.user_id,
        session_id=args.session_id,
        stage=args.stage,
        dry_run=not args.execute,
    )


async def _run_pipeline_status(args: argparse.Namespace) -> dict[str, object]:
    """只读查看某个 session 的 L1/L2/L3 checkpoint 状态机。

    这个命令不入队、不改数据库，只回答“现在卡在哪层、下一步建议是什么”。
    它和 `pipeline-retry` 配合使用：先 status 看清楚，再决定是否 retry。
    """

    service = MemoOpsService()
    return await service.get_pipeline_status(user_id=args.user_id, session_id=args.session_id)


async def _run_recover(args: argparse.Namespace) -> dict[str, object]:
    """检查或执行宿主关闭前的 pipeline 恢复。

    这个命令是 HostAdapter shutdown flush 的 CLI 形态：
    - 默认 dry-run，只读检查 queued/pending/running 任务和 pipeline checkpoint。
    - 显式 `--execute` 才调用 worker recovery / idle scan。

    这样外部宿主或本地调试时不需要打开 Streamlit，也能完成 Tencent 风格的
    “关闭前检查 / 恢复 / 等待收口”流程。
    """

    from app.adapters.host_adapter import MemoHostAdapter

    adapter = MemoHostAdapter()
    try:
        if args.execute:
            report = await adapter.run_shutdown_flush(
                session_id=args.session_id,
                user_id=args.user_id,
                recover_tasks=not args.no_recover_tasks,
                scan_idle=not args.no_scan_idle,
                wait_for_flush=args.wait,
                flush_timeout_seconds=args.timeout,
                flush_poll_interval_seconds=args.poll_interval,
            )
            return {
                "dry_run": False,
                "operation": "recover",
                "session_id": args.session_id,
                "user_id": args.user_id,
                "report": report.to_dict(),
                "next_action": (
                    "恢复动作已执行；如果 can_shutdown_safely=false，请保持 worker 运行后再次执行 recover。"
                ),
            }

        report = await adapter.inspect_shutdown_flush(session_id=args.session_id, user_id=args.user_id)
        return {
            "dry_run": True,
            "operation": "recover",
            "session_id": args.session_id,
            "user_id": args.user_id,
            "report": report.to_dict(),
            "next_action": "确认范围无误后，追加 --execute 执行 active flush；需要等待收口可再加 --wait。",
        }
    except Exception as exc:  # pragma: no cover - 集成环境异常由 CLI 结构化输出承载
        return {
            "dry_run": not args.execute,
            "operation": "recover",
            "status": "failed",
            "session_id": args.session_id,
            "user_id": args.user_id,
            "error": f"{type(exc).__name__}: {exc}",
            "next_action": "先运行 `python -m app.ops.cli migrations` 检查迁移状态；如未追上 head，请执行 `alembic upgrade head` 后重试 recover。",
        }


async def _run_reconcile_running(args: argparse.Namespace) -> dict[str, object]:
    """检查或执行 running 任务与 RQ 实际状态的对账收口。"""

    from app.workers.tasks import reconcile_running_tasks

    return await reconcile_running_tasks(
        reason="cli_reconcile_running",
        user_id=args.user_id,
        session_id=args.session_id,
        dry_run=not args.execute,
        record_audit_event=bool(args.execute),
    )


async def _run_playback(args: argparse.Namespace) -> dict[str, object]:
    """运行固定回放评测；默认 dry-run，显式 --execute 才触发真实链路。

    这是 `scripts/run_memory_playback.py` 的 CLI 统一入口，让用户不必记两套命令。
    默认把质量摘要追加到 sandbox/playback/playback_history.jsonl，诊断导出会读取
    这个账本生成 Playback Quality Trend。
    """

    from scripts.run_memory_playback import append_playback_history
    from scripts.run_memory_playback import build_dry_run_report
    from scripts.run_memory_playback import run_playback

    if args.execute:
        # execute 才真正触发回放链路，便于把“看计划”和“跑评测”两种场景分开。
        payload = await run_playback(
            user_id=args.user_id,
            session_id=args.session_id,
            message_limit=args.message_limit,
        )
    else:
        payload = build_dry_run_report(user_id=args.user_id, session_id=args.session_id)

    if args.no_history:
        # 某些 CI 或临时调试只想拿本次结果，不想把样本写进长期趋势账本。
        return payload

    history_path = (
        Path(args.history_path).expanduser()
        if args.history_path
        else Path(get_settings().TARGET_FILE_SANDBOX) / "playback" / "playback_history.jsonl"
    )
    append_playback_history(payload, history_path)
    payload["history_path"] = str(history_path)
    return payload


def _run_playback_history(args: argparse.Namespace) -> dict[str, object]:
    """只读查看固定回放质量历史。

    `memo playback` 负责生成历史；这个命令负责快速查看趋势，避免每次都
    打开完整诊断包。它不连接 MySQL，不触发模型，也不会修改任何状态。
    """

    from scripts.run_memory_playback import load_playback_history
    from scripts.run_memory_playback import summarize_playback_history

    history_path = (
        Path(args.history_path).expanduser()
        if args.history_path
        else Path(get_settings().TARGET_FILE_SANDBOX) / "playback" / "playback_history.jsonl"
    )
    records = load_playback_history(history_path, limit=args.limit)
    return {
        "operation": "playback_history",
        "history_path": str(history_path),
        "summary": summarize_playback_history(records),
    }


def _build_host_contract() -> dict[str, object]:
    """输出外部宿主接入 memo 时需要遵守的事件契约。

    这个命令只构造 `MemoHostAdapter` 并读取静态契约，不连接数据库、不入队、
    不触发模型。它给外部 agent / sidecar / 非 Python 宿主一个稳定的
    “能力发现”入口，避免接入方只能去翻源码猜字段。
    """

    from app.adapters.host_adapter import MemoHostAdapter

    # contract_snapshot 是静态能力描述，适合外部宿主启动期探测，不要求任何运行态上下文。
    return MemoHostAdapter().contract_snapshot()


def _runbook_command(
    command: str,
    *,
    purpose: str,
    safe_by_default: bool = True,
    execute_variant: str | None = None,
    preflight_variant: str | None = None,
) -> dict[str, object]:
    """构造一条 runbook 步骤。

    runbook 是机器可读的排障流程，不负责真正执行命令。这里把命令、目的、
    是否默认安全、可选预检版和可选执行版分开，方便外部 sidecar 或脚本读取后
    自己决定是否展示、复制或执行。
    """

    return {
        "command": command,
        "purpose": purpose,
        "safe_by_default": safe_by_default,
        "preflight_variant": preflight_variant,
        "execute_variant": execute_variant,
    }


def _build_runbook(args: argparse.Namespace) -> dict[str, object]:
    """生成机器可读排障流程。

    Markdown runbook 适合人读；这个 JSON runbook 适合脚本读。它对齐
    TencentDB-Agent-Memory 的运维思路：出问题时先按阶段定位，再做
    diagnostic / retry / recover / rollback，而不是盲目全量重跑。
    """

    user_id = args.user_id or "demo-user"
    session_id = args.session_id or "demo-session"
    scenario_snapshot = args.scenario_snapshot or f"{get_settings().TARGET_FILE_SANDBOX}/snapshots/scenarios/{user_id}/xxx.json"
    persona_snapshot = args.persona_snapshot or f"{get_settings().TARGET_FILE_SANDBOX}/snapshots/personas/{user_id}/xxx.json"
    persona_review_snapshot = args.persona_review_snapshot or f"{get_settings().TARGET_FILE_SANDBOX}/snapshots/personas/{user_id}/review.json"

    common_prefix = [
        _runbook_command("python -m app.ops.cli check", purpose="检查 MySQL / Redis / Milvus / LLM / Embedding 基础连通性。"),
        _runbook_command("python -m app.ops.cli config", purpose="查看脱敏配置摘要，确认模型路由和 sandbox 路径。"),
        _runbook_command("python -m app.ops.cli migrations", purpose="确认 Alembic 版本追上代码 head。"),
    ]
    issue_steps: dict[str, list[dict[str, object]]] = {
        "memory-not-extracted": [
            _runbook_command(
                f"python -m app.ops.cli pipeline-status --user-id {user_id} --session-id {session_id}",
                purpose="先看 L1/L2/L3 checkpoint，判断是哪一层没推进。",
            ),
            _runbook_command(
                f"python -m app.ops.cli export-diagnostic --user-id {user_id} --session-id {session_id} --no-archive",
                purpose="导出 L0/L1/L2/L3、任务和 pipeline 现场。",
            ),
            _runbook_command(
                f"python -m app.ops.cli recover --user-id {user_id} --session-id {session_id}",
                purpose="dry-run 检查是否有 queued/running/pending 任务需要恢复。",
                preflight_variant=f"python -m app.ops.cli preflight --action recover --user-id {user_id} --session-id {session_id}",
                execute_variant=f"python -m app.ops.cli recover --user-id {user_id} --session-id {session_id} --execute --wait",
            ),
            _runbook_command(
                f"python -m app.ops.cli pipeline-retry --user-id {user_id} --session-id {session_id} --stage l1",
                purpose="只预览 L1 阶段重试范围，不直接重跑全链路。",
                preflight_variant=f"python -m app.ops.cli preflight --action pipeline-retry --user-id {user_id} --session-id {session_id} --stage l1",
                execute_variant=f"python -m app.ops.cli pipeline-retry --user-id {user_id} --session-id {session_id} --stage l1 --execute",
            ),
        ],
        "recall-miss": [
            _runbook_command("python -m app.ops.cli retrieval-status", purpose="查看当前 recall 策略、keyword lane、RRF 和后端可用性。"),
            _runbook_command(
                f"python -m app.ops.cli export-diagnostic --user-id {user_id} --session-id {session_id} --no-archive",
                purpose="查看 recall trace、fallback reason、cut reason 和最终注入文本。",
            ),
            _runbook_command(
                f"python -m app.ops.cli reindex --doc-type all --user-id {user_id} --dry-run",
                purpose="预览需要重建的向量副本数量。",
                preflight_variant=f"python -m app.ops.cli preflight --action reindex --doc-type all --user-id {user_id}",
                execute_variant=f"python -m app.ops.cli reindex --doc-type all --user-id {user_id}",
            ),
        ],
        "scenario-duplicated": [
            _runbook_command(
                f"python -m app.ops.cli export-diagnostic --user-id {user_id} --session-id {session_id} --no-archive",
                purpose="查看 scene_index、scenario_operations、scene_hint 分组和 L2 膨胀诊断。",
            ),
            _runbook_command(
                f"python -m app.ops.cli scenario-rollback --user-id {user_id} --session-id {session_id} --snapshot-path {scenario_snapshot}",
                purpose="预览从 L2 snapshot 恢复场景块的影响。",
                preflight_variant=f"python -m app.ops.cli preflight --action scenario-rollback --user-id {user_id} --session-id {session_id} --snapshot-path {scenario_snapshot}",
                execute_variant=f"python -m app.ops.cli scenario-rollback --user-id {user_id} --session-id {session_id} --snapshot-path {scenario_snapshot} --execute",
            ),
        ],
        "persona-drift": [
            _runbook_command(f"python -m app.ops.cli persona-status --user-id {user_id}", purpose="查看当前 active persona、漂移信号和最近版本。"),
            _runbook_command(f"python -m app.ops.cli persona-review-list --user-id {user_id}", purpose="列出 high-drift persona review 候选。"),
            _runbook_command(
                f"python -m app.ops.cli persona-review --user-id {user_id} --snapshot-path {persona_review_snapshot} --action accept",
                purpose="预览接受 review 候选后的影响。",
                preflight_variant=f"python -m app.ops.cli preflight --action persona-review --user-id {user_id} --session-id {session_id} --snapshot-path {persona_review_snapshot} --review-action accept",
                execute_variant=f"python -m app.ops.cli persona-review --user-id {user_id} --snapshot-path {persona_review_snapshot} --action accept --execute",
            ),
            _runbook_command(
                f"python -m app.ops.cli persona-rollback --user-id {user_id} --session-id {session_id} --snapshot-path {persona_snapshot}",
                purpose="预览从旧 persona snapshot 恢复的影响。",
                preflight_variant=f"python -m app.ops.cli preflight --action persona-rollback --user-id {user_id} --session-id {session_id} --snapshot-path {persona_snapshot}",
                execute_variant=f"python -m app.ops.cli persona-rollback --user-id {user_id} --session-id {session_id} --snapshot-path {persona_snapshot} --execute",
            ),
        ],
        "tool-context-pollution": [
            _runbook_command(
                f"python -m app.ops.cli export-diagnostic --user-id {user_id} --session-id {session_id} --no-archive",
                purpose="查看 task_context、L1.5 gate、refs、JSONL、Mermaid 和 source_refs。",
            ),
            _runbook_command(
                f"python -m app.ops.cli pipeline-status --user-id {user_id} --session-id {session_id}",
                purpose="确认短期 offload 是否延迟了长期 L1 提取。",
            ),
        ],
        "host-integration": [
            _runbook_command(
                "python -m app.ops.cli host-contract",
                purpose="先看外部宿主应遵守的 operation、事件字段、默认 dedupe_key 和生命周期契约。",
            ),
            _runbook_command(
                f"python -m app.ops.cli pipeline-status --user-id {user_id} --session-id {session_id}",
                purpose="确认外部宿主 after_turn 后是否推进了 capture、extract、L2/L3 checkpoint。",
            ),
            _runbook_command(
                f"python -m app.ops.cli export-diagnostic --user-id {user_id} --session-id {session_id} --no-archive",
                purpose="导出外部宿主本轮事件流、memory_injection、tool/error 事件和任务状态。",
            ),
            _runbook_command(
                f"python examples/host_adapter_gateway.py --host 127.0.0.1 --port 8765",
                purpose="如果宿主不是 Python 进程，用最小 JSON gateway 验证 contract/startup/before_model_call/after_model_call 流程。",
            ),
            _runbook_command(
                f"python -m app.ops.cli recover --user-id {user_id} --session-id {session_id}",
                purpose="宿主退出前或异常后，dry-run 检查是否有 shutdown flush / queued / running 任务需要恢复。",
                preflight_variant=f"python -m app.ops.cli preflight --action recover --user-id {user_id} --session-id {session_id}",
                execute_variant=f"python -m app.ops.cli recover --user-id {user_id} --session-id {session_id} --execute --wait",
            ),
        ],
        "cleanup": [
            _runbook_command(
                f"python -m app.ops.cli cleanup --user-id {user_id}",
                purpose="预览清理用户真源、语义层、索引和文件副本的影响。",
                preflight_variant=f"python -m app.ops.cli preflight --action cleanup --user-id {user_id}",
                execute_variant=f"python -m app.ops.cli cleanup --user-id {user_id} --execute",
            ),
            _runbook_command(
                f"python -m app.ops.cli cleanup-orphans --user-id {user_id} --session-id {session_id}",
                purpose="预览孤儿向量、孤儿附件文件和孤儿投影，不删除 MySQL 真源。",
                preflight_variant=f"python -m app.ops.cli preflight --action cleanup-orphans --user-id {user_id} --session-id {session_id}",
                execute_variant=f"python -m app.ops.cli cleanup-orphans --user-id {user_id} --session-id {session_id} --execute",
            ),
            _runbook_command(
                f"python -m app.ops.cli archive --user-id {user_id} --session-id {session_id}",
                purpose="预览归档 session 热向量索引，MySQL 真源保留。",
                preflight_variant=f"python -m app.ops.cli preflight --action archive --user-id {user_id} --session-id {session_id}",
                execute_variant=f"python -m app.ops.cli archive --user-id {user_id} --session-id {session_id} --execute",
            ),
        ],
        "quality-regression": [
            _runbook_command(
                f"python -m app.ops.cli playback --user-id {user_id} --session-id {session_id}",
                purpose="dry-run 查看固定回放脚本和质量指标。",
                execute_variant=f"python -m app.ops.cli playback --user-id {user_id} --session-id {session_id} --execute",
            ),
            _runbook_command("python -m app.ops.cli playback-history", purpose="查看长期回放质量趋势。"),
        ],
    }

    selected_issues = list(issue_steps) if args.issue == "all" else [args.issue]
    return {
        "operation": "runbook",
        "runbook_version": "memo-runbook/v1",
        "user_id": user_id,
        "session_id": session_id,
        "issue": args.issue,
        "readable_doc": "OPERATIONS_RUNBOOK.md",
        "common_prefix": common_prefix,
        "sections": {issue: issue_steps[issue] for issue in selected_issues},
        "safety": {
            "default_mode": "dry_run_first",
            "execute_requires_explicit_flag": True,
            "mysql_truth_first": True,
            "milvus_and_projection_can_be_rebuilt": True,
        },
    }


def _preflight_command(command: str, *, execute_command: str | None = None) -> dict[str, object]:
    """构造 preflight 里的建议命令。

    preflight 只负责解释影响面，不执行高风险动作。这里把预览命令和真正执行
    命令分开，方便 UI 或外部脚本强制要求用户二次确认。
    """

    return {
        "preview": command,
        "execute": execute_command,
    }


def _static_high_risk_preflight(args: argparse.Namespace) -> dict[str, object]:
    """生成无法安全 dry-run 读取时的静态高风险说明。

    rollback/review 这类操作通常依赖 snapshot 文件。`preflight` 的职责是先告诉
    用户风险和应该跑什么预览命令；真正读取 snapshot 的逻辑仍由原命令负责，
    避免 preflight 自己复制 L2/L3 回滚逻辑。
    """

    user_id = args.user_id or "demo-user"
    session_id = args.session_id or "demo-session"
    snapshot_path = args.snapshot_path or "/tmp/memo/snapshots/xxx.json"
    review_action = args.review_action or "accept"
    if args.action == "scenario-rollback":
        preview = f"python -m app.ops.cli scenario-rollback --user-id {user_id} --session-id {session_id} --snapshot-path {snapshot_path}"
        execute = f"{preview} --execute"
        layers = ["L2 scenario", "scenario_blocks projection", "scene_index projection", "rollback audit event"]
        risk = "medium"
    elif args.action == "persona-rollback":
        preview = f"python -m app.ops.cli persona-rollback --user-id {user_id} --session-id {session_id} --snapshot-path {snapshot_path}"
        execute = f"{preview} --execute"
        layers = ["L3 persona", "persona projection", "rollback audit event"]
        risk = "medium"
    else:
        preview = f"python -m app.ops.cli persona-review --user-id {user_id} --session-id {session_id} --snapshot-path {snapshot_path} --action {review_action}"
        execute = f"{preview} --execute"
        layers = ["L3 persona review", "persona projection", "review audit event"]
        risk = "medium" if review_action == "accept" else "low"

    return {
        "operation": "preflight",
        "action": args.action,
        "mode": "static_snapshot_preflight",
        "user_id": user_id,
        "session_id": session_id,
        "snapshot_path": snapshot_path,
        "risk_level": risk,
        "affected_layers": layers,
        "mysql_truth_preserved": True,
        "requires_execute_flag": True,
        "commands": _preflight_command(preview, execute_command=execute),
        "before_execute_checklist": [
            "先确认 snapshot_path 是否属于当前 user/session。",
            "先执行 preview 命令查看字段 diff、来源 ids 和风险说明。",
            "确认无误后再追加 --execute；如果不确定，先 export-diagnostic 留档。",
        ],
    }


def _summarize_preflight_result(*, action: str, preview: dict[str, Any], source: str) -> dict[str, object]:
    """把不同命令的 dry-run 结果收敛成统一 preflight 摘要。

    cleanup、archive、reindex、recover、pipeline-retry 的返回结构各不相同。
    这一层不改变原始 preview，只额外提供 UI/sidecar 更容易消费的字段：
    风险等级、影响层、是否会改 MySQL 真源、下一步建议。
    """

    impact = preview.get("impact_summary") if isinstance(preview.get("impact_summary"), dict) else {}
    affected_layers = list(impact.get("affected_layers") or [])
    if not affected_layers and action == "reindex":
        affected_layers = ["Milvus vector index"]
    if not affected_layers and action in {"recover", "pipeline-retry"}:
        affected_layers = ["memo_tasks", "memo_pipeline_states", "RQ queue"]
    deletes_mysql_truth = bool(impact.get("deletes_mysql_truth", False))
    risk_level = str(impact.get("safety_level") or ("danger" if deletes_mysql_truth else "safe"))
    if action in {"recover", "pipeline-retry"}:
        risk_level = "medium"
    if action == "reindex":
        risk_level = "safe"

    warnings = list(impact.get("warnings") or preview.get("warnings") or [])
    next_action = (
        str(impact.get("next_action"))
        if impact.get("next_action")
        else str(preview.get("next_action") or "先检查 preview 内容，确认范围无误后再执行 execute 命令。")
    )
    mysql_counts = preview.get("mysql_counts") if isinstance(preview.get("mysql_counts"), dict) else {}
    affected_mysql_tables = dict(impact.get("affected_mysql_tables") or {key: value for key, value in mysql_counts.items() if value})
    vector_doc_count = int(impact.get("vector_doc_count") or 0)
    if not vector_doc_count:
        vector_payload = preview.get("vector_docs") or preview.get("archived_vector_docs") or {}
        if isinstance(vector_payload, dict):
            vector_doc_count = int(vector_payload.get("count") or 0)
    sandbox_path_count = int(impact.get("sandbox_path_count") or 0)
    if not sandbox_path_count and isinstance(preview.get("sandbox_paths"), list):
        sandbox_path_count = len(preview["sandbox_paths"])
    reindex_candidate_counts = dict(preview.get("candidate_counts") or {}) if action == "reindex" else {}
    projection_impact: dict[str, object] = {}
    consistency = preview.get("consistency") if isinstance(preview.get("consistency"), dict) else {}
    orphan_projection_files = consistency.get("orphan_projection_files") if isinstance(consistency.get("orphan_projection_files"), dict) else {}
    if orphan_projection_files:
        projection_impact = {
            key: value.get("count", 0)
            for key, value in orphan_projection_files.items()
            if isinstance(value, dict)
        }
    return {
        "source": source,
        "risk_level": risk_level,
        "affected_layers": affected_layers,
        "affected_mysql_tables": affected_mysql_tables,
        "vector_doc_count": vector_doc_count,
        "sandbox_path_count": sandbox_path_count,
        "reindex_candidate_counts": reindex_candidate_counts,
        "projection_impact": projection_impact,
        "deletes_mysql_truth": deletes_mysql_truth,
        "mysql_truth_preserved": bool(impact.get("mysql_truth_preserved", True)),
        "requires_execute_flag": True,
        "warnings": warnings,
        "next_action": next_action,
    }


def _preflight_payload(
    *,
    action: str,
    source: str,
    preview: dict[str, Any],
    commands: dict[str, object],
) -> dict[str, object]:
    """生成统一的 preflight 输出结构，保留原始 preview 细节。"""

    return {
        "operation": "preflight",
        "action": action,
        "source": source,
        "summary": _summarize_preflight_result(action=action, preview=preview, source=source),
        "preview": preview,
        "commands": commands,
    }


def _preflight_failure(*, action: str, source: str, exc: Exception) -> dict[str, object]:
    """把 preflight 里的集成异常转成结构化输出。

    preflight 经常在“服务不健康”时被调用；如果这里直接抛栈，用户反而拿不到
    下一步建议。这里保留错误类型，同时提醒先检查迁移和基础服务。
    """

    preview = {
        "status": "failed",
        "error": f"{type(exc).__name__}: {exc}",
        "next_action": "先运行 `python -m app.ops.cli check` 和 `python -m app.ops.cli migrations`，确认 MySQL/Redis/Milvus 与迁移状态后再重试 preflight。",
    }
    return _preflight_payload(
        action=action,
        source=source,
        preview=preview,
        commands=_preflight_command(f"python -m app.ops.cli preflight --action {action}"),
    )


async def _run_preflight(args: argparse.Namespace) -> dict[str, object]:
    """统一生成高风险命令的执行前影响预览。

    这是机器可读 runbook 的下一步：脚本不仅知道要跑哪个命令，还能先拿到
    该命令会影响哪些层。能复用现有 dry-run 的操作就直接复用；snapshot
    型操作只输出安全预览命令和风险说明。
    """

    if args.action == "cleanup":
        try:
            # 优先复用原命令的 dry-run 结果，避免 preflight 维护第二套 cleanup 逻辑。
            result = await _run_cleanup(argparse.Namespace(user_id=args.user_id, session_id=args.session_id, execute=False))
        except Exception as exc:  # pragma: no cover - 真实集成异常由结构化输出承载
            return _preflight_failure(action="cleanup", source="cleanup_dry_run", exc=exc)
        return _preflight_payload(
            action="cleanup",
            source="cleanup_dry_run",
            preview=result,
            commands=_preflight_command(
                f"python -m app.ops.cli cleanup --user-id {args.user_id}"
                + (f" --session-id {args.session_id}" if args.session_id else ""),
                execute_command=(
                    f"python -m app.ops.cli cleanup --user-id {args.user_id}"
                    + (f" --session-id {args.session_id}" if args.session_id else "")
                    + " --execute"
                ),
            ),
        )
    if args.action == "recover":
        try:
            # recover 的 preflight 只做检查，不等待、不执行真实恢复动作。
            result = await _run_recover(
                argparse.Namespace(
                    user_id=args.user_id,
                    session_id=args.session_id,
                    execute=False,
                    wait=False,
                    timeout=5.0,
                    poll_interval=0.5,
                    no_recover_tasks=False,
                    no_scan_idle=False,
                )
            )
        except Exception as exc:  # pragma: no cover - 真实集成异常由结构化输出承载
            return _preflight_failure(action="recover", source="recover_dry_run", exc=exc)
        preview = "python -m app.ops.cli recover"
        if args.user_id:
            preview += f" --user-id {args.user_id}"
        if args.session_id:
            preview += f" --session-id {args.session_id}"
        return _preflight_payload(
            action="recover",
            source="recover_dry_run",
            preview=result,
            commands=_preflight_command(preview, execute_command=f"{preview} --execute --wait"),
        )
    if args.action == "pipeline-retry":
        try:
            result = await _run_pipeline_retry(
                argparse.Namespace(
                    user_id=args.user_id,
                    session_id=args.session_id,
                    stage=args.stage,
                    execute=False,
                )
            )
        except Exception as exc:  # pragma: no cover - 真实集成异常由结构化输出承载
            return _preflight_failure(action="pipeline-retry", source="pipeline_retry_dry_run", exc=exc)
        # pipeline-retry 的 preview 要显式带 stage，避免用户误以为会整条流水线重跑。
        preview = f"python -m app.ops.cli pipeline-retry --user-id {args.user_id} --session-id {args.session_id} --stage {args.stage}"
        return _preflight_payload(
            action="pipeline-retry",
            source="pipeline_retry_dry_run",
            preview=result,
            commands=_preflight_command(preview, execute_command=f"{preview} --execute"),
        )
    if args.action == "cleanup-orphans":
        try:
            result = await _run_cleanup_orphans(argparse.Namespace(user_id=args.user_id, session_id=args.session_id, execute=False))
        except Exception as exc:  # pragma: no cover - 真实集成异常由结构化输出承载
            return _preflight_failure(action="cleanup-orphans", source="cleanup_orphans_dry_run", exc=exc)
        return _preflight_payload(
            action="cleanup-orphans",
            source="cleanup_orphans_dry_run",
            preview=result,
            commands=_preflight_command(
                f"python -m app.ops.cli cleanup-orphans --user-id {args.user_id}"
                + (f" --session-id {args.session_id}" if args.session_id else ""),
                execute_command=(
                    f"python -m app.ops.cli cleanup-orphans --user-id {args.user_id}"
                    + (f" --session-id {args.session_id}" if args.session_id else "")
                    + " --execute"
                ),
            ),
        )
    if args.action == "archive":
        if not args.session_id:
            # archive 是 session 级操作；缺少 session_id 时给出结构化错误，而不是静默降级。
            return {
                "operation": "preflight",
                "action": "archive",
                "valid": False,
                "error": "archive preflight 需要 --session-id，因为 archive 是 session 级热索引归档。",
            }
        try:
            result = await _run_archive(argparse.Namespace(user_id=args.user_id, session_id=args.session_id, execute=False))
        except Exception as exc:  # pragma: no cover - 真实集成异常由结构化输出承载
            return _preflight_failure(action="archive", source="archive_dry_run", exc=exc)
        preview = f"python -m app.ops.cli archive --user-id {args.user_id} --session-id {args.session_id}"
        return _preflight_payload(
            action="archive",
            source="archive_dry_run",
            preview=result,
            commands=_preflight_command(preview, execute_command=f"{preview} --execute"),
        )
    if args.action == "reindex":
        try:
            result = await _preview_reindex(argparse.Namespace(doc_type=args.doc_type, user_id=args.user_id, session_id=args.session_id))
        except Exception as exc:  # pragma: no cover - 真实集成异常由结构化输出承载
            return _preflight_failure(action="reindex", source="reindex_dry_run", exc=exc)
        preview = f"python -m app.ops.cli reindex --doc-type {args.doc_type}"
        if args.user_id:
            preview += f" --user-id {args.user_id}"
        if args.session_id:
            preview += f" --session-id {args.session_id}"
        return _preflight_payload(
            action="reindex",
            source="reindex_dry_run",
            preview=result,
            commands=_preflight_command(f"{preview} --dry-run", execute_command=preview),
        )
    # 其余 snapshot 类高风险动作统一退回静态 preflight，避免 preflight 本身复制 rollback/review 业务。
    return _static_high_risk_preflight(args)


def build_parser() -> argparse.ArgumentParser:
    """构造 memo CLI 参数解析器。"""

    parser = argparse.ArgumentParser(prog="memo", description="memo 记忆系统运维入口。")
    subparsers = parser.add_subparsers(dest="command", required=True)
    # 顶层 parser 只负责把命令分流到 ops 入口；真正业务逻辑仍在 service/worker 层。

    subparsers.add_parser("check", help="检查 MySQL / Redis / Milvus / LLM / Embedding 连通性。")
    subparsers.add_parser("config", help="输出脱敏配置摘要，不泄露 API key。")
    subparsers.add_parser("migrations", help="检查 Alembic 当前版本是否追上 head；不执行迁移。")
    subparsers.add_parser("retrieval-status", help="查看 recall 检索后端、keyword lane 和 RRF 融合状态；只读。")
    subparsers.add_parser("host-contract", help="输出 HostAdapter 外部接入契约；只读，不连接数据库。")
    subparsers.add_parser("worker", help="启动 RQ worker，并执行启动恢复扫描。")

    runbook_parser = subparsers.add_parser("runbook", help="输出机器可读排障流程；只读，不连接数据库。")
    runbook_parser.add_argument(
        "--issue",
        default="all",
        choices=[
            "all",
            "memory-not-extracted",
            "recall-miss",
            "scenario-duplicated",
            "persona-drift",
            "tool-context-pollution",
            "host-integration",
            "cleanup",
            "quality-regression",
        ],
        help="要生成哪类问题的排障步骤。",
    )
    runbook_parser.add_argument("--user-id", default=None, help="用于填充命令模板的 user_id。")
    runbook_parser.add_argument("--session-id", default=None, help="用于填充命令模板的 session_id。")
    runbook_parser.add_argument("--scenario-snapshot", default=None, help="用于 L2 rollback 模板的 snapshot 路径。")
    runbook_parser.add_argument("--persona-snapshot", default=None, help="用于 L3 rollback 模板的 snapshot 路径。")
    runbook_parser.add_argument("--persona-review-snapshot", default=None, help="用于 persona-review 模板的 snapshot 路径。")

    preflight_parser = subparsers.add_parser("preflight", help="输出高风险运维命令的执行前影响面；默认只读。")
    preflight_parser.add_argument(
        "--action",
        required=True,
        choices=[
            "cleanup",
            "cleanup-orphans",
            "archive",
            "reindex",
            "recover",
            "pipeline-retry",
            "scenario-rollback",
            "persona-rollback",
            "persona-review",
        ],
        help="要预检的高风险操作。",
    )
    preflight_parser.add_argument("--user-id", default=None, help="预检范围 user_id；cleanup / cleanup-orphans 必填。")
    preflight_parser.add_argument("--session-id", default=None, help="预检范围 session_id。")
    preflight_parser.add_argument("--doc-type", default="all", help="reindex 的 doc_type。")
    preflight_parser.add_argument(
        "--stage",
        default="l1",
        choices=["l1", "l2", "l3", "extract_l1", "build_l2", "refresh_persona", "scenario", "persona"],
        help="pipeline-retry 的阶段。",
    )
    preflight_parser.add_argument("--snapshot-path", default=None, help="rollback/review 的 snapshot 路径。")
    preflight_parser.add_argument("--review-action", choices=["accept", "reject"], default=None, help="persona-review 的 accept/reject。")

    export_parser = subparsers.add_parser("export-diagnostic", help="导出某个 user/session 的诊断包。")
    export_parser.add_argument("--user-id", required=True)
    export_parser.add_argument("--session-id", default=None)
    export_parser.add_argument("--output-dir", default=None)
    export_parser.add_argument("--limit", type=int, default=500)
    export_parser.add_argument("--no-archive", action="store_true", help="只保留目录，不生成 tar.gz。")

    reindex_parser = subparsers.add_parser("reindex", help="重建 Milvus 向量检索副本。")
    reindex_parser.add_argument("--doc-type", default="all", help="all / conversation_chunk / conversation_summary / memory / scenario / persona")
    reindex_parser.add_argument("--user-id", default=None)
    reindex_parser.add_argument("--session-id", default=None)
    reindex_parser.add_argument("--dry-run", action="store_true", help="只统计将要重建的向量文档数量，不入队。")

    cleanup_parser = subparsers.add_parser("cleanup", help="清理用户或会话数据；默认 dry-run。")
    cleanup_parser.add_argument("--user-id", required=True)
    cleanup_parser.add_argument("--session-id", default=None)
    cleanup_parser.add_argument("--execute", action="store_true", help="真正执行删除；不加时只 dry-run。")

    cleanup_orphans_parser = subparsers.add_parser("cleanup-orphans", help="清理孤儿向量、孤儿附件文件和孤儿投影；默认 dry-run。")
    cleanup_orphans_parser.add_argument("--user-id", required=True)
    cleanup_orphans_parser.add_argument("--session-id", default=None)
    cleanup_orphans_parser.add_argument("--execute", action="store_true", help="真正执行孤儿副本清理；不加时只 dry-run。")

    archive_parser = subparsers.add_parser("archive", help="归档某个 session 的热向量索引；默认 dry-run。")
    archive_parser.add_argument("--user-id", required=True)
    archive_parser.add_argument("--session-id", required=True)
    archive_parser.add_argument("--execute", action="store_true", help="真正执行归档；不加时只 dry-run。")

    persona_rollback_parser = subparsers.add_parser("persona-rollback", help="从 persona snapshot 恢复一个新的 active persona 版本；默认 dry-run。")
    persona_rollback_parser.add_argument("--user-id", required=True)
    persona_rollback_parser.add_argument("--session-id", default=None, help="可选：把回滚审计事件挂到指定 session。")
    persona_rollback_parser.add_argument("--snapshot-path", required=True)
    persona_rollback_parser.add_argument("--execute", action="store_true", help="真正执行回滚；不加时只预览。")

    persona_status_parser = subparsers.add_parser("persona-status", help="只读查看 L3 persona 当前版本和漂移信号。")
    persona_status_parser.add_argument("--user-id", required=True)
    persona_status_parser.add_argument("--limit", type=int, default=5, help="读取最近多少个 persona 版本用于对比。")

    persona_review_parser = subparsers.add_parser("persona-review", help="接受或拒绝 high-drift persona review；默认 dry-run。")
    persona_review_parser.add_argument("--user-id", required=True)
    persona_review_parser.add_argument("--session-id", default=None, help="可选：把 review 审计事件挂到指定 session。")
    persona_review_parser.add_argument("--snapshot-path", required=True)
    persona_review_parser.add_argument("--action", required=True, choices=["accept", "reject"])
    persona_review_parser.add_argument("--execute", action="store_true", help="真正执行 review 决策；不加时只预览。")

    persona_review_list_parser = subparsers.add_parser("persona-review-list", help="只读列出待处理 high-drift persona review 候选。")
    persona_review_list_parser.add_argument("--user-id", required=True)
    persona_review_list_parser.add_argument("--limit", type=int, default=20, help="最多列出多少个待处理 review snapshot。")

    scenario_rollback_parser = subparsers.add_parser("scenario-rollback", help="从 scenario snapshot 恢复 L2 场景块；默认 dry-run。")
    scenario_rollback_parser.add_argument("--user-id", required=True)
    scenario_rollback_parser.add_argument("--session-id", default=None, help="可选：把回滚审计事件挂到指定 session。")
    scenario_rollback_parser.add_argument("--snapshot-path", required=True)
    scenario_rollback_parser.add_argument("--execute", action="store_true", help="真正执行回滚；不加时只预览。")

    pipeline_status_parser = subparsers.add_parser("pipeline-status", help="查看某个 session 的 L1/L2/L3 checkpoint；只读。")
    pipeline_status_parser.add_argument("--user-id", required=True)
    pipeline_status_parser.add_argument("--session-id", required=True)

    pipeline_retry_parser = subparsers.add_parser("pipeline-retry", help="按 L1/L2/L3 阶段重新入队；默认 dry-run。")
    pipeline_retry_parser.add_argument("--user-id", required=True)
    pipeline_retry_parser.add_argument("--session-id", required=True)
    pipeline_retry_parser.add_argument(
        "--stage",
        required=True,
        choices=["l1", "l2", "l3", "extract_l1", "build_l2", "refresh_persona", "scenario", "persona"],
        help="要重试的 pipeline 阶段。",
    )
    pipeline_retry_parser.add_argument("--execute", action="store_true", help="真正重新入队；不加时只预览。")

    recover_parser = subparsers.add_parser("recover", help="检查或执行 shutdown flush / pipeline recovery；默认 dry-run。")
    recover_parser.add_argument("--user-id", default=None, help="限定到某个用户；不传则检查全部任务。")
    recover_parser.add_argument("--session-id", default=None, help="限定到某个 session。")
    recover_parser.add_argument("--execute", action="store_true", help="真正执行 recovery / idle scan；不加时只检查。")
    recover_parser.add_argument("--wait", action="store_true", help="执行恢复后等待当前范围任务收口。")
    recover_parser.add_argument("--timeout", type=float, default=5.0, help="--wait 的最长等待秒数。")
    recover_parser.add_argument("--poll-interval", type=float, default=0.5, help="--wait 的轮询间隔秒数。")
    recover_parser.add_argument("--no-recover-tasks", action="store_true", help="执行模式下不调用 recover_interrupted_tasks。")
    recover_parser.add_argument("--no-scan-idle", action="store_true", help="执行模式下不调用 scan_idle_pipeline_states。")

    reconcile_running_parser = subparsers.add_parser("reconcile-running", help="检查或收口僵尸 running 任务；默认 dry-run。")
    reconcile_running_parser.add_argument("--user-id", default=None, help="限定到某个用户；不传则检查全部 running 任务。")
    reconcile_running_parser.add_argument("--session-id", default=None, help="限定到某个 session。")
    reconcile_running_parser.add_argument("--execute", action="store_true", help="真正把僵尸 running 标记为 failed；不加时只预览。")

    playback_parser = subparsers.add_parser("playback", help="运行固定回放评测；默认 dry-run，并写入质量历史。")
    playback_parser.add_argument("--user-id", default="playback-user", help="回放使用的 user_id。")
    playback_parser.add_argument("--session-id", default="playback-session", help="回放使用的 session_id。")
    playback_parser.add_argument("--execute", action="store_true", help="真实执行回放；不加时只输出 dry-run 脚本。")
    playback_parser.add_argument("--message-limit", type=int, default=12, help="每次 L1 提取读取的最近事件数量。")
    playback_parser.add_argument("--history-path", default=None, help="质量历史 JSONL 路径；默认写入 sandbox/playback/playback_history.jsonl。")
    playback_parser.add_argument("--no-history", action="store_true", help="不追加质量历史账本。")

    playback_history_parser = subparsers.add_parser("playback-history", help="查看固定回放质量历史趋势；只读。")
    playback_history_parser.add_argument("--history-path", default=None, help="质量历史 JSONL 路径；默认读取 sandbox/playback/playback_history.jsonl。")
    playback_history_parser.add_argument("--limit", type=int, default=20, help="最多读取最近多少条历史记录。")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI 主入口，返回进程退出码。"""

    parser = build_parser()
    args = parser.parse_args(argv)

    # 这里故意保持“命令 -> 对应 handler”的平铺分发，便于后续新增 ops 命令时快速定位入口。
    if args.command == "check":
        return _run_check_services()
    if args.command == "config":
        _print_json(_build_safe_config_summary())
        return 0
    if args.command == "migrations":
        _print_json(_check_alembic_migrations())
        return 0
    if args.command == "retrieval-status":
        _print_json(_build_retrieval_status())
        return 0
    if args.command == "host-contract":
        _print_json(_build_host_contract())
        return 0
    if args.command == "runbook":
        _print_json(_build_runbook(args))
        return 0
    if args.command == "preflight":
        if args.action in {"cleanup", "cleanup-orphans", "archive", "reindex"} and not args.user_id:
            parser.error(f"{args.action} preflight 需要 --user-id")
        if args.action in {"pipeline-retry"} and (not args.user_id or not args.session_id):
            parser.error("pipeline-retry preflight 需要 --user-id 和 --session-id")
        if args.action in {"scenario-rollback", "persona-rollback", "persona-review"} and not args.user_id:
            parser.error(f"{args.action} preflight 需要 --user-id")
        # 参数校验尽量在 parser 层就报清楚，避免真正进入 handler 后再给出晦涩异常。
        _print_json(asyncio.run(_run_preflight(args)))
        return 0
    if args.command == "worker":
        run_worker()
        return 0
    if args.command == "export-diagnostic":
        result = _run_export_diagnostic(args)
        print(f"诊断数据已导出: {result}")
        return 0
    if args.command == "reindex":
        if args.dry_run:
            _print_json(asyncio.run(_preview_reindex(args)))
            return 0
        job_id = asyncio.run(_enqueue_reindex(args))
        _print_json({"status": "queued", "task_type": "reindex_vectors", "rq_job_id": job_id})
        return 0
    if args.command == "cleanup":
        _print_json(asyncio.run(_run_cleanup(args)))
        return 0
    if args.command == "cleanup-orphans":
        _print_json(asyncio.run(_run_cleanup_orphans(args)))
        return 0
    if args.command == "archive":
        _print_json(asyncio.run(_run_archive(args)))
        return 0
    if args.command == "persona-rollback":
        _print_json(asyncio.run(_run_persona_rollback(args)))
        return 0
    if args.command == "persona-status":
        _print_json(asyncio.run(_run_persona_status(args)))
        return 0
    if args.command == "persona-review":
        _print_json(asyncio.run(_run_persona_review(args)))
        return 0
    if args.command == "persona-review-list":
        _print_json(_run_persona_review_list(args))
        return 0
    if args.command == "scenario-rollback":
        _print_json(asyncio.run(_run_scenario_rollback(args)))
        return 0
    if args.command == "pipeline-status":
        _print_json(asyncio.run(_run_pipeline_status(args)))
        return 0
    if args.command == "pipeline-retry":
        _print_json(asyncio.run(_run_pipeline_retry(args)))
        return 0
    if args.command == "recover":
        _print_json(asyncio.run(_run_recover(args)))
        return 0
    if args.command == "reconcile-running":
        _print_json(asyncio.run(_run_reconcile_running(args)))
        return 0
    if args.command == "playback":
        _print_json(asyncio.run(_run_playback(args)))
        return 0
    if args.command == "playback-history":
        _print_json(_run_playback_history(args))
        return 0

    parser.error(f"未知命令: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
