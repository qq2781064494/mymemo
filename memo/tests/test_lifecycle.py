"""生命周期清理测试：覆盖 sandbox 范围计算和 dry-run 行为。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.ops import lifecycle as lifecycle_module
from app.ops.lifecycle import _delete_sandbox_paths
from app.ops.lifecycle import _sandbox_paths_for_cleanup
from app.ops.lifecycle import archive_session_vectors
from app.ops.lifecycle import build_retention_policy_snapshot
from app.ops.lifecycle import build_lifecycle_impact_summary
from app.ops.lifecycle import cleanup_orphan_artifacts
from app.ops.lifecycle import preview_reindex_vectors


def test_sandbox_paths_for_session_cleanup_are_scoped(monkeypatch, tmp_path):
    """session 级清理只应触碰当前会话目录，不能误删用户级 persona/scenario 投影。"""
    monkeypatch.setattr(lifecycle_module, "get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))

    paths = _sandbox_paths_for_cleanup(user_id="u1", session_id="s1")
    path_text = [str(path) for path in paths]

    # session 清理只能碰会话级目录，不能误删用户共享的 persona/scenario 投影。
    assert str(tmp_path / "attachments" / "u1" / "s1") in path_text
    assert str(tmp_path / "recall_traces" / "u1" / "s1") in path_text
    assert all("scenario_blocks" not in item for item in path_text)
    assert all("persona" not in item for item in path_text)


def test_sandbox_paths_for_user_cleanup_include_user_level_projection(monkeypatch, tmp_path):
    """user 级清理才会包含 persona、scenario 和 snapshot 这类用户级投影。"""
    monkeypatch.setattr(lifecycle_module, "get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))

    paths = _sandbox_paths_for_cleanup(user_id="u1", session_id=None)
    path_text = [str(path) for path in paths]

    assert str(tmp_path / "scenario_blocks" / "u1") in path_text
    assert str(tmp_path / "persona" / "u1") in path_text
    assert str(tmp_path / "snapshots" / "scenarios" / "u1") in path_text


def test_delete_sandbox_paths_respects_dry_run(tmp_path):
    """dry-run 只返回将要删除的路径，真正执行时才删除文件。"""
    target = tmp_path / "attachments" / "u1" / "s1"
    target.mkdir(parents=True)
    (target / "a.txt").write_text("hello", encoding="utf-8")

    preview = _delete_sandbox_paths([target], dry_run=True)
    # dry-run 必须只回报将删路径，不产生任何副作用。
    assert preview == [str(target)]
    assert target.exists()

    deleted = _delete_sandbox_paths([target], dry_run=False)
    assert deleted == [str(target)]
    assert not target.exists()


def test_build_lifecycle_impact_summary_distinguishes_cleanup_and_archive():
    """影响摘要要明确区分“删除真源”和“只归档索引”。"""
    mysql_counts = {
        "memory_events": 3,
        "attachments": 1,
        "event_chunks": 2,
        "memories": 4,
        "scenarios": 1,
        "personas": 0,
    }
    vector_result = {"count": 5}

    cleanup_summary = build_lifecycle_impact_summary(
        operation="cleanup",
        mysql_counts=mysql_counts,
        vector_result=vector_result,
        sandbox_paths=["/tmp/memo/attachments/u1/s1"],
        session_id="s1",
        dry_run=False,
    )
    cleanup_dry_run_summary = build_lifecycle_impact_summary(
        operation="cleanup",
        mysql_counts=mysql_counts,
        vector_result=vector_result,
        sandbox_paths=["/tmp/memo/attachments/u1/s1"],
        session_id="s1",
        dry_run=True,
    )
    archive_summary = build_lifecycle_impact_summary(
        operation="archive",
        mysql_counts=mysql_counts,
        vector_result=vector_result,
        sandbox_paths=[],
        session_id="s1",
        dry_run=False,
    )

    # cleanup 和 archive 的本质区别是：前者删真源，后者只处理热索引副本。
    assert cleanup_summary["scope"] == "session"
    assert cleanup_summary["deletes_mysql_truth"] is True
    assert cleanup_summary["safety_level"] == "danger"
    assert cleanup_summary["requires_confirmation"] is True
    assert "彻底删除" in cleanup_summary["operation_intent"]
    assert "不可直接恢复" in cleanup_summary["reversibility"]
    assert "L0 truth" in cleanup_summary["affected_layers"]
    assert "L1/L2/L3 memory" in cleanup_summary["affected_layers"]
    assert cleanup_summary["sandbox_path_count"] == 1
    assert any("export-diagnostic" in item for item in cleanup_summary["before_execute_checklist"])
    assert "已按当前 dry_run=false 执行" in cleanup_summary["next_action"]
    assert "--execute" in cleanup_dry_run_summary["next_action"]
    assert archive_summary["deletes_mysql_truth"] is False
    assert archive_summary["safety_level"] == "safe"
    assert archive_summary["mysql_truth_preserved"] is True
    assert "可恢复" in archive_summary["reversibility"]
    assert archive_summary["requires_confirmation"] is False
    assert "Milvus vector index" in archive_summary["affected_layers"]


def test_build_retention_policy_snapshot_explains_truth_derived_and_index_layers():
    """生命周期策略快照应清楚区分真源、派生表示和热索引。"""
    snapshot = build_retention_policy_snapshot()

    # 策略快照要能直接回答“哪层是真源、哪层是派生、哪层只是热索引”。
    assert "memory_events" in snapshot["truth_sources"]
    assert "event_chunks" in snapshot["derived_representations"]
    assert "milvus_vectors" in snapshot["hot_indexes"]
    assert "cleanup" in snapshot["operations"]
    assert any("archive" in item for item in snapshot["recommended_flow"])


@pytest.mark.asyncio
async def test_preview_reindex_vectors_rejects_invalid_doc_type_without_touching_db():
    """reindex dry-run 遇到非法 doc_type 应直接返回解释，不访问数据库。"""
    result = await preview_reindex_vectors(object(), doc_type="bad_type", user_id="u1", session_id="s1")

    # 非法 doc_type 应在参数校验阶段拦下，而不是先打数据库再失败。
    assert result["dry_run"] is True
    assert result["valid"] is False
    assert result["total_candidates"] == 0
    assert "bad_type" in result["warnings"][0]
    assert "conversation_chunk" in result["warnings"][0]


def test_build_lifecycle_impact_summary_warns_for_user_cleanup_and_vector_error():
    """user 级清理和 Milvus 错误都要在 warnings 中显式提醒。"""
    summary = build_lifecycle_impact_summary(
        operation="cleanup",
        mysql_counts={"memory_events": 1},
        vector_result={"count": 0, "error": "MilvusDown"},
        sandbox_paths=[],
        session_id=None,
        dry_run=True,
    )

    assert summary["scope"] == "user"
    assert summary["deletes_mysql_truth"] is True
    assert any("user 级清理" in warning for warning in summary["warnings"])
    assert any("Milvus" in warning for warning in summary["warnings"])


def test_build_lifecycle_impact_summary_warns_for_orphan_consistency_issues():
    """dry-run 发现孤儿向量、附件或投影时，应在影响摘要里明确提醒。"""
    summary = build_lifecycle_impact_summary(
        operation="cleanup",
        mysql_counts={"memory_events": 1},
        vector_result={"count": 0},
        sandbox_paths=[],
        session_id="s1",
        dry_run=True,
        consistency={
            "orphan_vector_docs": {"count": 1, "items": [{"doc_id": "memory:999"}]},
            "orphan_attachment_files": {"count": 1, "items": ["/tmp/memo/attachments/u1/s1/a.txt"]},
            "orphan_projection_files": {
                "scenario_blocks": {"count": 1, "items": ["/tmp/memo/scenario_blocks/u1/999-old.md"]},
                "persona": {"count": 0, "items": []},
                "recall_traces": {"count": 0, "items": []},
            },
        },
    )

    assert any("孤立 Milvus" in warning for warning in summary["warnings"])
    assert any("sandbox 附件文件" in warning for warning in summary["warnings"])
    assert any("白盒投影文件" in warning for warning in summary["warnings"])


@pytest.mark.asyncio
async def test_archive_session_vectors_only_archives_vector_docs(monkeypatch):
    """归档会话只删除 Milvus 检索副本，MySQL 真源通过统计结果保留。"""
    deleted_doc_ids: list[str] = []

    class FakeIndex:
        def list_documents(self, *, user_id, session_id=None, limit=10000):
            assert user_id == "u1"
            assert session_id == "s1"
            return [{"doc_id": "event_chunk:1:0"}, {"doc_id": "memory:1"}]

        def delete_documents(self, doc_ids):
            deleted_doc_ids.extend(doc_ids)

    async def fake_count_rows(session, *, user_id, session_id):
        return {"memory_events": 2, "memories": 1}

    monkeypatch.setattr(lifecycle_module, "get_milvus_index", lambda: FakeIndex())
    monkeypatch.setattr(lifecycle_module, "_count_rows", fake_count_rows)
    monkeypatch.setattr(
        lifecycle_module,
        "_cleanup_keyword_docs",
        lambda **kwargs: {"count": 1, "doc_ids": ["memory:1"], "dry_run": kwargs["dry_run"]},
    )

    preview = await archive_session_vectors(object(), user_id="u1", session_id="s1", dry_run=True)
    # 预览阶段只能统计，不应真的删 Milvus 文档。
    assert preview["mysql_preserved"] is True
    assert preview["archived_vector_docs"]["count"] == 2
    assert preview["impact_summary"]["mysql_truth_preserved"] is True
    assert preview["impact_summary"]["vector_doc_count"] == 2
    assert preview["impact_summary"]["keyword_doc_count"] == 1
    assert preview["archived_keyword_docs"]["count"] == 1
    assert deleted_doc_ids == []

    result = await archive_session_vectors(object(), user_id="u1", session_id="s1", dry_run=False)
    # 真执行时也只删向量副本，MySQL 真源通过统计结果证明仍然保留。
    assert result["mysql_counts"] == {"memory_events": 2, "memories": 1}
    assert result["impact_summary"]["mysql_truth_preserved"] is True
    assert result["archived_keyword_docs"]["count"] == 1
    assert deleted_doc_ids == ["event_chunk:1:0", "memory:1"]


@pytest.mark.asyncio
async def test_cleanup_user_data_returns_consistency_preview(monkeypatch):
    """cleanup dry-run 应返回孤儿副本检查结果，方便 Demo/CLI 在删除前解释风险。"""

    async def fake_count_rows(session, *, user_id, session_id):
        return {"memory_events": 1, "attachments": 1}

    async def fake_inspect(session, *, user_id, session_id):
        return {
            "orphan_vector_docs": {"count": 1, "items": [{"doc_id": "memory:404"}]},
            "orphan_attachment_files": {"count": 0, "items": []},
            "orphan_projection_files": {},
        }

    monkeypatch.setattr(lifecycle_module, "_count_rows", fake_count_rows)
    monkeypatch.setattr(lifecycle_module, "_inspect_lifecycle_consistency", fake_inspect)
    monkeypatch.setattr(lifecycle_module, "_cleanup_vector_docs", lambda **kwargs: {"count": 0, "doc_ids": []})
    monkeypatch.setattr(lifecycle_module, "_cleanup_keyword_docs", lambda **kwargs: {"count": 0, "doc_ids": []})
    monkeypatch.setattr(lifecycle_module, "_sandbox_paths_for_cleanup", lambda **kwargs: [])

    result = await lifecycle_module.cleanup_user_data(object(), user_id="u1", session_id="s1", dry_run=True)

    # cleanup dry-run 需要顺带把一致性诊断带回来，给删除前确认页面做风险解释。
    assert result["consistency"]["orphan_vector_docs"]["count"] == 1
    assert any("孤立 Milvus" in warning for warning in result["impact_summary"]["warnings"])


@pytest.mark.asyncio
async def test_preview_reindex_vectors_warns_about_orphan_vector_docs(monkeypatch):
    """reindex dry-run 发现孤儿向量时要提醒：重建不会自动删除旧孤儿索引。"""

    class EmptyResult:
        def all(self):
            return []

        def scalars(self):
            return []

    class EmptySession:
        async def execute(self, _statement):
            return EmptyResult()

    async def fake_inspect(session, *, user_id, session_id):
        return {
            "orphan_vector_docs": {"count": 1, "items": [{"doc_id": "event_chunk:999:0"}]},
            "orphan_attachment_files": {"count": 0, "items": []},
            "orphan_projection_files": {},
        }

    monkeypatch.setattr(lifecycle_module, "_inspect_lifecycle_consistency", fake_inspect)

    result = await preview_reindex_vectors(EmptySession(), doc_type="memory", user_id="u1", session_id="s1")

    assert result["consistency"]["orphan_vector_docs"]["count"] == 1
    assert any("孤立向量文档" in warning for warning in result["warnings"])


@pytest.mark.asyncio
async def test_cleanup_orphan_artifacts_deletes_only_orphan_side_effects(monkeypatch, tmp_path):
    """孤儿清理只删除孤儿向量和孤儿文件，不触碰 MySQL 真源。"""
    attachment_file = tmp_path / "attachments" / "u1" / "s1" / "orphan.txt"
    projection_file = tmp_path / "scenario_blocks" / "u1" / "999-old.md"
    attachment_file.parent.mkdir(parents=True)
    projection_file.parent.mkdir(parents=True)
    attachment_file.write_text("orphan attachment", encoding="utf-8")
    projection_file.write_text("# orphan projection", encoding="utf-8")
    deleted_doc_ids: list[str] = []

    class FakeIndex:
        def delete_documents(self, doc_ids):
            deleted_doc_ids.extend(doc_ids)

    async def fake_inspect(session, *, user_id, session_id):
        return {
            "orphan_vector_docs": {"count": 1, "items": [{"doc_id": "memory:404"}]},
            "orphan_attachment_files": {"count": 1, "items": [str(attachment_file)]},
            "missing_attachment_files": {"count": 0, "items": []},
            "orphan_projection_files": {
                "scenario_blocks": {"count": 1, "items": [str(projection_file)]},
                "persona": {"count": 0, "items": []},
                "recall_traces": {"count": 0, "items": []},
            },
        }

    monkeypatch.setattr(lifecycle_module, "_inspect_lifecycle_consistency", fake_inspect)
    monkeypatch.setattr(lifecycle_module, "get_milvus_index", lambda: FakeIndex())

    preview = await cleanup_orphan_artifacts(object(), user_id="u1", session_id="s1", dry_run=True)
    assert preview["deleted"]["vector_doc_ids"] == ["memory:404"]
    assert attachment_file.exists()
    assert projection_file.exists()
    assert deleted_doc_ids == []

    result = await cleanup_orphan_artifacts(object(), user_id="u1", session_id="s1", dry_run=False)
    assert result["deleted"]["vector_doc_ids"] == ["memory:404"]
    assert result["deleted"]["attachment_files"] == [str(attachment_file)]
    assert result["deleted"]["projection_files"] == [str(projection_file)]
    assert deleted_doc_ids == ["memory:404"]
    assert not attachment_file.exists()
    assert not projection_file.exists()
