"""固定回放脚本：用于观察 memo 的 L1/L2/L3 与 recall 是否稳定。

这个脚本对齐 TencentDB-Agent-Memory 的 seed/reporter 思路，但先保持轻量：
- 回放数据直接内置在脚本里，避免再散一个 fixtures 目录
- 默认 dry-run，只输出脚本和检查点，不触发真实 LLM / MySQL / Milvus
- 显式传 `--execute` 时才会真实调用 MemoService 主链

用法示例：
    python scripts/run_memory_playback.py
    python scripts/run_memory_playback.py --execute --user-id playback-user --session-id playback-session
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from dataclasses import asdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

@dataclass(frozen=True)
class PlaybackTurn:
    """一轮回放输入，assistant_text 用于稳定 capture，不依赖真实聊天模型。"""

    user_text: str
    assistant_text: str
    expected_topics: tuple[str, ...]


@dataclass(frozen=True)
class PlaybackCase:
    """一组用于观察记忆沉淀质量的固定回放场景。"""

    case_id: str
    description: str
    turns: tuple[PlaybackTurn, ...]
    recall_queries: tuple[str, ...]


PLAYBACK_CASES: tuple[PlaybackCase, ...] = (
    PlaybackCase(
        case_id="collaboration_preferences",
        description="验证中文注释、解释简洁等协作偏好能沉淀为 L1/L2/L3。",
        turns=(
            PlaybackTurn(
                user_text="以后和我合作时，请优先使用中文注释，解释保持简洁。",
                assistant_text="好的，后续我会优先使用中文注释，并尽量用简洁说明配合你。",
                expected_topics=("中文注释", "解释简洁"),
            ),
            PlaybackTurn(
                user_text="如果你要改代码，先直接做，不要只给我空计划。",
                assistant_text="明白，后续明确要实现时我会优先落代码，并保留必要说明。",
                expected_topics=("直接实现", "少空计划"),
            ),
        ),
        recall_queries=(
            "你记得我的协作偏好吗？",
            "以后写代码时你应该怎么配合我？",
        ),
    ),
    PlaybackCase(
        case_id="memo_project_constraints",
        description="验证 memo 项目约束能形成场景块，并避免重复塞 L1。",
        turns=(
            PlaybackTurn(
                user_text="这个 memo 项目继续保留 MySQL、Redis 和 Milvus，不要切 SQLite。",
                assistant_text="收到，memo 项目继续按 MySQL、Redis、Milvus 的架构推进。",
                expected_topics=("MySQL", "Redis", "Milvus", "不切 SQLite"),
            ),
            PlaybackTurn(
                user_text="原始对话和附件真源要能回表，向量库只做索引副本。",
                assistant_text="明白，MySQL 和附件文件是真源，Milvus 只作为可重建的检索副本。",
                expected_topics=("真源", "向量索引副本"),
            ),
        ),
        recall_queries=(
            "这个项目当前的存储和索引约束是什么？",
            "如果召回命中向量，最后应该回到哪里取证据？",
        ),
    ),
    PlaybackCase(
        case_id="scenario_persona_drift",
        description="验证多轮相近偏好不会让 scenario/persona 反复漂移。",
        turns=(
            PlaybackTurn(
                user_text="解释的时候请直接一点，不要写太长。",
                assistant_text="好的，我会保持解释直接、简洁。",
                expected_topics=("解释简洁",),
            ),
            PlaybackTurn(
                user_text="总结时也一样，先讲重点，再讲必要细节。",
                assistant_text="明白，总结时我会先给重点，再补必要细节。",
                expected_topics=("先讲重点", "必要细节"),
            ),
        ),
        recall_queries=(
            "我的表达风格偏好是什么？",
        ),
    ),
)


def build_dry_run_report(*, user_id: str, session_id: str) -> dict[str, Any]:
    """生成 dry-run 报告，让用户先确认固定回放会做什么。"""
    report = {
        "mode": "dry_run",
        "user_id": user_id,
        "session_id": session_id,
        "case_count": len(PLAYBACK_CASES),
        "cases": [
            {
                "case_id": case.case_id,
                "description": case.description,
                "turn_count": len(case.turns),
                "recall_queries": list(case.recall_queries),
                "expected_topics": sorted({topic for turn in case.turns for topic in turn.expected_topics}),
            }
            for case in PLAYBACK_CASES
        ],
    }
    report["quality_summary"] = summarize_playback_report(report)
    return report


def _expected_topics_by_case() -> dict[str, set[str]]:
    """按 case 汇总期望主题，作为 playback 质量评估的稳定基准。"""
    return {
        case.case_id: {topic for turn in case.turns for topic in turn.expected_topics}
        for case in PLAYBACK_CASES
    }


def _topic_is_covered(topic: str, texts: list[str]) -> bool:
    """用轻量关键词覆盖判断主题是否被 recall / 画像 / 场景提到。

    这里故意不用 LLM 评分，保证回放报告稳定、便宜、可在 CI 中直接跑。
    """
    normalized_topic = topic.lower()
    return any(normalized_topic in text.lower() for text in texts if text)


def _normalize_quality_text(text: str) -> str:
    """把场景标题/persona 文本归一化，用于稳定检测重复和漂移。"""
    lowered = text.lower().strip()
    lowered = re.sub(r"[\s，。,.、:：;；!！?？（）()\[\]【】\"'`]+", "", lowered)
    return lowered


def _duplicate_text_count(texts: list[str]) -> int:
    """统计归一化后重复的文本数量，主要用于发现 L2 场景膨胀。"""
    seen: set[str] = set()
    duplicate_count = 0
    for text in texts:
        normalized = _normalize_quality_text(text)
        if not normalized:
            continue
        if normalized in seen:
            duplicate_count += 1
        seen.add(normalized)
    return duplicate_count


def _extract_scenario_titles(payload: dict[str, Any]) -> list[str]:
    """兼容多种报告形态提取 scenario 标题。

    当前真实 `ScenarioBuildResult` 主要返回 ids；后续如果 run_playback 或诊断
    把场景标题也带出来，这里就能立刻纳入重复率评估，不需要再改汇总主链。
    """
    titles: list[str] = []
    for key in ("scenario_titles", "titles"):
        values = payload.get(key)
        if isinstance(values, list):
            titles.extend(str(item) for item in values if item)
    scenarios = payload.get("scenarios")
    if isinstance(scenarios, list):
        for item in scenarios:
            if isinstance(item, dict) and item.get("title"):
                titles.append(str(item["title"]))
    return titles


def _extract_persona_content(payload: dict[str, Any]) -> str:
    """从 persona 报告中读取画像正文，用于漂移检测。"""
    content = payload.get("content") or payload.get("persona_content")
    return str(content or "")


def _token_set(text: str) -> set[str]:
    """把中英文混合文本粗切成 token set，避免引入额外分词依赖。"""
    normalized = text.lower()
    return set(re.findall(r"[A-Za-z0-9_]{2,}|[\u4e00-\u9fff]{2,}", normalized))


def _overlap_ratio(left: str, right: str) -> float:
    """计算两个 persona 文本的轻量重叠率，用来发现明显漂移。"""
    left_tokens = _token_set(left)
    right_tokens = _token_set(right)
    if not left_tokens or not right_tokens:
        return 1.0
    return len(left_tokens & right_tokens) / max(1, len(left_tokens | right_tokens))


def build_quality_gate(summary: dict[str, Any]) -> dict[str, Any]:
    """把回放质量指标转成 pass/warn/fail 结论。

    TencentDB-Agent-Memory 的价值不只是能跑 pipeline，还要能持续发现
    场景重复、persona 漂移、召回空洞这些质量退化。这里先用确定性规则
    做轻量门禁，保证每次固定回放后都能直接看到“哪里需要修 prompt/召回”。
    """
    if not summary.get("executed"):
        return {
            "status": "not_evaluated",
            "reasons": ["dry-run 不执行真实 L1/L2/L3/recall，因此不做质量判定。"],
            "thresholds": {
                "min_topic_coverage_rate": 0.75,
                "max_empty_recall_count": 0,
                "max_scenario_duplicate_title_count": 0,
                "max_persona_drift_warning_count": 0,
                "max_recall_trace_missing_count": 0,
                "min_scene_hint_coverage_rate": 0.8,
            },
        }

    reasons: list[str] = []
    warnings: list[str] = []
    topic_coverage_rate = float(summary.get("topic_coverage_rate") or 0)
    if topic_coverage_rate < 0.75:
        reasons.append(f"主题覆盖率过低：{topic_coverage_rate:.2f} < 0.75。")
    if int(summary.get("empty_recall_count") or 0) > 0:
        reasons.append(f"存在空召回：{summary.get('empty_recall_count')} 次。")
    if int(summary.get("l1_inserted_count") or 0) == 0:
        reasons.append("L1 没有插入任何长期记忆。")
    if int(summary.get("scenario_duplicate_title_count") or 0) > 0:
        warnings.append(f"存在重复 L2 场景标题：{summary.get('scenario_duplicate_title_count')} 个。")
    if int(summary.get("persona_drift_warning_count") or 0) > 0:
        warnings.append(f"存在 persona 漂移信号：{summary.get('persona_drift_warning_count')} 次。")
    if int(summary.get("weak_recall_count") or 0) > 0:
        warnings.append(f"存在弱召回：{summary.get('weak_recall_count')} 次。")
    if int(summary.get("fallback_recall_count") or 0) > 0:
        warnings.append(f"触发 fallback 召回：{summary.get('fallback_recall_count')} 次。")
    if int(summary.get("recall_trace_missing_count") or 0) > 0:
        warnings.append(f"存在缺失 recall trace：{summary.get('recall_trace_missing_count')} 次。")
    scene_hint_coverage_rate = summary.get("scene_hint_coverage_rate")
    if scene_hint_coverage_rate is not None and float(scene_hint_coverage_rate) < 0.8:
        warnings.append(f"L1 scene_hint 覆盖率偏低：{float(scene_hint_coverage_rate):.2f} < 0.80。")

    status = "fail" if reasons else "warn" if warnings else "pass"
    return {
        "status": status,
        "reasons": reasons,
        "warnings": warnings,
        "thresholds": {
            "min_topic_coverage_rate": 0.75,
            "max_empty_recall_count": 0,
            "max_scenario_duplicate_title_count": 0,
            "max_persona_drift_warning_count": 0,
            "max_recall_trace_missing_count": 0,
            "min_scene_hint_coverage_rate": 0.8,
        },
    }


def build_playback_history_record(report: dict[str, Any]) -> dict[str, Any]:
    """把一次回放报告压成适合长期 JSONL 追踪的质量记录。

    完整 report 可能很大，也可能包含具体会话内容；历史账本只保留质量摘要、
    gate 结论和范围信息，方便长期观察 prompt / recall / L2/L3 是否退化。
    """
    summary = report.get("quality_summary") if isinstance(report.get("quality_summary"), dict) else summarize_playback_report(report)
    gate = summary.get("quality_gate") if isinstance(summary.get("quality_gate"), dict) else build_quality_gate(summary)
    return {
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
        "mode": report.get("mode"),
        "user_id": report.get("user_id"),
        "session_id": report.get("session_id"),
        "case_count": summary.get("case_count"),
        "topic_coverage_rate": summary.get("topic_coverage_rate"),
        "weak_recall_count": summary.get("weak_recall_count"),
        "empty_recall_count": summary.get("empty_recall_count"),
        "fallback_recall_count": summary.get("fallback_recall_count"),
        "recall_trace_available_count": summary.get("recall_trace_available_count"),
        "recall_trace_missing_count": summary.get("recall_trace_missing_count"),
        "l1_inserted_count": summary.get("l1_inserted_count"),
        "l1_duplicate_skipped_count": summary.get("l1_duplicate_skipped_count"),
        "l1_filtered_count": summary.get("l1_filtered_count"),
        "scene_hint_present_count": summary.get("scene_hint_present_count"),
        "scene_hint_missing_count": summary.get("scene_hint_missing_count"),
        "scene_hint_coverage_rate": summary.get("scene_hint_coverage_rate"),
        "scenario_duplicate_title_count": summary.get("scenario_duplicate_title_count"),
        "persona_drift_warning_count": summary.get("persona_drift_warning_count"),
        "persona_version_count": summary.get("persona_version_count"),
        "quality_gate_status": gate.get("status"),
        "quality_gate_reasons": gate.get("reasons", []),
        "quality_gate_warnings": gate.get("warnings", []),
    }


def append_playback_history(report: dict[str, Any], history_path: Path) -> Path:
    """追加一条回放质量历史记录，供后续趋势分析使用。"""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    record = build_playback_history_record(report)
    with history_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return history_path


def load_playback_history(history_path: Path, *, limit: int = 20) -> list[dict[str, Any]]:
    """读取固定回放质量历史 JSONL。

    这份历史不是业务真源，而是 memo 自己的质量账本。把读取逻辑放在
    playback 脚本里，可以让 CLI 和诊断导出共用同一套趋势解释口径。
    """

    if not history_path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in history_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            records.append(payload)
    return records[-limit:]


def summarize_playback_history(records: list[dict[str, Any]]) -> dict[str, Any]:
    """把多次回放历史压成质量趋势摘要。

    这里保留最新记录、状态分布、最近失败和最近 warning，方便你快速判断
    最近一次改 prompt / recall / L2/L3 后，记忆系统是在变好还是变坏。
    """

    if not records:
        return {
            "available": False,
            "record_count": 0,
            "latest": None,
            "status_counts": {},
            "recall_trace_missing_total": 0,
            "recall_trace_available_total": 0,
            "scene_hint_missing_total": 0,
            "scene_hint_present_total": 0,
            "recent_failures": [],
            "recent_warnings": [],
        }

    status_counts: dict[str, int] = {}
    recall_trace_missing_total = 0
    recall_trace_available_total = 0
    scene_hint_missing_total = 0
    scene_hint_present_total = 0
    for record in records:
        status = str(record.get("quality_gate_status") or "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1
        # recall trace 是回放评测的白盒证据。这里把历史账本中的 trace
        # 可用性也聚合起来，诊断包才能判断“质量变差”是否伴随解释链断裂。
        recall_trace_missing_total += int(record.get("recall_trace_missing_count") or 0)
        recall_trace_available_total += int(record.get("recall_trace_available_count") or 0)
        # scene_hint 是 L1 -> L2 的路标。历史趋势里保留它，方便观察 prompt
        # 调整后，L1 是否持续给场景层提供足够线索。
        scene_hint_missing_total += int(record.get("scene_hint_missing_count") or 0)
        scene_hint_present_total += int(record.get("scene_hint_present_count") or 0)

    latest = records[-1]
    return {
        "available": True,
        "record_count": len(records),
        "latest": latest,
        "status_counts": status_counts,
        "recall_trace_missing_total": recall_trace_missing_total,
        "recall_trace_available_total": recall_trace_available_total,
        "scene_hint_missing_total": scene_hint_missing_total,
        "scene_hint_present_total": scene_hint_present_total,
        "latest_recall_trace_missing_count": latest.get("recall_trace_missing_count"),
        "latest_recall_trace_available_count": latest.get("recall_trace_available_count"),
        "latest_scene_hint_missing_count": latest.get("scene_hint_missing_count"),
        "latest_scene_hint_coverage_rate": latest.get("scene_hint_coverage_rate"),
        "recent_failures": [
            {
                "created_at": record.get("created_at") or record.get("recorded_at"),
                "session_id": record.get("session_id"),
                "status": record.get("quality_gate_status"),
                "reasons": record.get("quality_gate_reasons", []),
            }
            for record in records
            if record.get("quality_gate_status") == "fail"
        ][-5:],
        "recent_warnings": [
            {
                "created_at": record.get("created_at") or record.get("recorded_at"),
                "session_id": record.get("session_id"),
                "warnings": record.get("quality_gate_warnings", []),
            }
            for record in records
            if record.get("quality_gate_warnings")
        ][-5:],
    }


def summarize_playback_report(report: dict[str, Any]) -> dict[str, Any]:
    """从回放结果中提取质量指标，便于长期观察 persona/scenario 是否漂移。

    dry-run 时只汇总期望覆盖面；execute 时会进一步统计 recall 质量和主题命中。
    """
    expected_by_case = _expected_topics_by_case()
    total_expected_topics = sum(len(topics) for topics in expected_by_case.values())
    summary: dict[str, Any] = {
        "case_count": len(expected_by_case),
        "total_expected_topics": total_expected_topics,
        "executed": report.get("mode") == "execute",
        "case_metrics": [],
    }
    if report.get("mode") != "execute":
        summary.update(
            {
                "topic_coverage_rate": None,
                "weak_recall_count": None,
                "empty_recall_count": None,
                "fallback_recall_count": None,
                "recall_trace_available_count": None,
                "recall_trace_missing_count": None,
                "l1_inserted_count": None,
                "l1_duplicate_skipped_count": None,
                "l1_filtered_count": None,
                "scene_hint_present_count": None,
                "scene_hint_missing_count": None,
                "scene_hint_coverage_rate": None,
                "scenario_duplicate_title_count": None,
                "persona_drift_warning_count": None,
                "persona_version_count": None,
            }
        )
        summary["quality_gate"] = build_quality_gate(summary)
        return summary

    covered_total = 0
    weak_recall_count = 0
    empty_recall_count = 0
    fallback_recall_count = 0
    recall_trace_available_count = 0
    recall_trace_missing_count = 0
    l1_inserted_count = 0
    l1_duplicate_skipped_count = 0
    l1_filtered_count = 0
    scene_hint_present_count = 0
    scene_hint_missing_count = 0
    scenario_titles: list[str] = []
    persona_versions: set[int] = set()
    persona_contents: list[str] = []
    for case_report in report.get("cases", []):
        case_id = str(case_report.get("case_id"))
        expected_topics = expected_by_case.get(case_id, set())
        recall_texts: list[str] = []
        for recall in case_report.get("recalls", []):
            quality = recall.get("quality")
            if quality == "weak":
                weak_recall_count += 1
            if quality == "empty":
                empty_recall_count += 1
            if recall.get("used_fallback"):
                fallback_recall_count += 1
            # recall trace 是白盒排障链路的关键产物：没有 trace 时，虽然回答可能
            # 正常，但后续很难解释“为什么这样回答、哪些候选被裁掉”。
            if recall.get("recall_trace_path"):
                recall_trace_available_count += 1
            else:
                recall_trace_missing_count += 1
            recall_texts.extend(str(topic) for topic in recall.get("covered_topics", []))
            recall_texts.extend(str(item) for item in recall.get("memory_ids", []))
            recall_texts.extend(str(item) for item in recall.get("scenario_ids", []))
            recall_texts.extend(str(item) for item in recall.get("persona_ids", []))

        # 真实报告里 recall 目前主要返回 covered_topics 和 ids；extract/scenario/persona
        # 统计也一并纳入，方便后续扩展成更严格的内容级评估。
        extract_payload = case_report.get("extract") or {}
        scenario_payload = case_report.get("scenario") or {}
        persona_payload = case_report.get("persona") or {}
        extract_metrics = extract_payload.get("quality_metrics") if isinstance(extract_payload.get("quality_metrics"), dict) else {}
        l1_inserted_count += int(extract_payload.get("inserted_count") or extract_metrics.get("inserted_count") or 0)
        l1_duplicate_skipped_count += int(extract_metrics.get("duplicate_skipped_count") or 0)
        l1_filtered_count += int(extract_metrics.get("short_lived_filtered_count") or 0)
        l1_filtered_count += int(extract_metrics.get("low_long_lived_score_filtered_count") or 0)
        l1_filtered_count += int(extract_metrics.get("within_run_dropped_count") or 0)
        scene_hint_summary = extract_metrics.get("scene_hint_summary") if isinstance(extract_metrics.get("scene_hint_summary"), dict) else {}
        # scene_hint 是 L1 给 L2 的“场景归属线索”。这里不只看插入数，还要看
        # L1 是否真的产出了可供场景层归并的 hint，避免退化成平铺 memory。
        scene_hint_present_count += int(scene_hint_summary.get("present_count") or 0)
        scene_hint_missing_count += int(scene_hint_summary.get("missing_count") or 0)

        scenario_titles.extend(_extract_scenario_titles(scenario_payload))
        persona_content = _extract_persona_content(persona_payload)
        if persona_content:
            persona_contents.append(persona_content)
        persona_version = persona_payload.get("version")
        if isinstance(persona_version, int):
            persona_versions.add(persona_version)

        recall_texts.append(json.dumps(extract_payload, ensure_ascii=False))
        recall_texts.append(json.dumps(scenario_payload, ensure_ascii=False))
        recall_texts.append(json.dumps(persona_payload, ensure_ascii=False))

        covered_topics = sorted(topic for topic in expected_topics if _topic_is_covered(topic, recall_texts))
        missing_topics = sorted(expected_topics - set(covered_topics))
        covered_total += len(covered_topics)
        summary["case_metrics"].append(
            {
                "case_id": case_id,
                "expected_topic_count": len(expected_topics),
                "covered_topics": covered_topics,
                "missing_topics": missing_topics,
                "inserted_count": extract_payload.get("inserted_count"),
                "built_count": scenario_payload.get("built_count"),
                "persona_version": persona_payload.get("version"),
                "duplicate_skipped_count": extract_metrics.get("duplicate_skipped_count"),
                "filtered_count": (
                    int(extract_metrics.get("short_lived_filtered_count") or 0)
                    + int(extract_metrics.get("low_long_lived_score_filtered_count") or 0)
                    + int(extract_metrics.get("within_run_dropped_count") or 0)
                ),
                "scene_hint_summary": scene_hint_summary,
                "recall_trace_available_count": sum(1 for recall in case_report.get("recalls", []) if recall.get("recall_trace_path")),
                "recall_trace_missing_count": sum(1 for recall in case_report.get("recalls", []) if not recall.get("recall_trace_path")),
            }
        )

    persona_drift_warning_count = 0
    for previous, current in zip(persona_contents, persona_contents[1:], strict=False):
        # 低重叠不一定等于错误，但在固定回放里它是 persona 漂移的强信号。
        if _overlap_ratio(previous, current) < 0.35:
            persona_drift_warning_count += 1

    summary.update(
        {
            "topic_coverage_rate": round(covered_total / total_expected_topics, 4) if total_expected_topics else 1.0,
            "weak_recall_count": weak_recall_count,
            "empty_recall_count": empty_recall_count,
            "fallback_recall_count": fallback_recall_count,
            "recall_trace_available_count": recall_trace_available_count,
            "recall_trace_missing_count": recall_trace_missing_count,
            "l1_inserted_count": l1_inserted_count,
            "l1_duplicate_skipped_count": l1_duplicate_skipped_count,
            "l1_filtered_count": l1_filtered_count,
            "scene_hint_present_count": scene_hint_present_count,
            "scene_hint_missing_count": scene_hint_missing_count,
            "scene_hint_coverage_rate": (
                round(scene_hint_present_count / (scene_hint_present_count + scene_hint_missing_count), 4)
                if scene_hint_present_count + scene_hint_missing_count
                else None
            ),
            "scenario_duplicate_title_count": _duplicate_text_count(scenario_titles),
            "persona_drift_warning_count": persona_drift_warning_count,
            "persona_version_count": len(persona_versions),
        }
    )
    summary["quality_gate"] = build_quality_gate(summary)
    return summary


async def run_playback(*, user_id: str, session_id: str, message_limit: int = 12) -> dict[str, Any]:
    """真实执行固定回放，返回 L1/L2/L3 和 recall 的行为级报告。

    注意：这会调用真实 MemoService，因此会使用当前 .env 的数据库、队列和模型。
    """
    # 只有真实执行时才导入 MemoService，确保默认 dry-run 不依赖 .env / MySQL / Redis。
    from app.memo import MemoService

    service = MemoService()
    report: dict[str, Any] = {
        "mode": "execute",
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "user_id": user_id,
        "session_id": session_id,
        "cases": [],
    }

    for case in PLAYBACK_CASES:
        case_report: dict[str, Any] = {
            "case_id": case.case_id,
            "description": case.description,
            "turns": [],
            "extract": None,
            "scenario": None,
            "persona": None,
            "recalls": [],
        }
        for index, turn in enumerate(case.turns, start=1):
            turn_id = f"{case.case_id}-turn-{index}"
            user_record = await service.capture_user_message(
                session_id=session_id,
                user_id=user_id,
                turn_id=turn_id,
                content=turn.user_text,
                dedupe_key=f"playback_user:{turn_id}",
            )
            assistant_record = await service.capture_assistant_message(
                session_id=session_id,
                user_id=user_id,
                turn_id=turn_id,
                content=turn.assistant_text,
                dedupe_key=f"playback_assistant:{turn_id}",
            )
            case_report["turns"].append(
                {
                    "turn_id": turn_id,
                    "user_event_id": user_record.event.id,
                    "assistant_event_id": assistant_record.event.id,
                    "expected_topics": list(turn.expected_topics),
                }
            )

        extract_result = await service.extract_l1(session_id=session_id, user_id=user_id, message_limit=message_limit)
        scenario_result = await service.build_l2(user_id=user_id, session_id=session_id)
        persona_result = await service.refresh_persona(user_id=user_id)

        case_report["extract"] = asdict(extract_result)
        case_report["scenario"] = asdict(scenario_result)
        case_report["persona"] = asdict(persona_result)

        for query in case.recall_queries:
            recall_result = await service.recall(session_id=session_id, user_id=user_id, query=query)
            case_report["recalls"].append(
                {
                    "query": query,
                    "route": recall_result.recall_route,
                    "quality": recall_result.recall_quality,
                    "used_fallback": recall_result.used_fallback,
                    "memory_ids": recall_result.recalled_memory_ids,
                    "scenario_ids": recall_result.recalled_scenario_ids,
                    "persona_ids": recall_result.recalled_persona_ids,
                    "covered_topics": recall_result.covered_topics,
                    "recall_trace_path": recall_result.recall_trace_path,
                }
            )
        report["cases"].append(case_report)

    report["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report["quality_summary"] = summarize_playback_report(report)
    return report


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="运行 memo 固定回放，用于观察 L1/L2/L3 与 recall 稳定性。")
    parser.add_argument("--user-id", default="playback-user", help="回放使用的 user_id。")
    parser.add_argument("--session-id", default="playback-session", help="回放使用的 session_id。")
    parser.add_argument("--execute", action="store_true", help="真实执行回放；默认只 dry-run。")
    parser.add_argument("--message-limit", type=int, default=12, help="每次 L1 提取读取的最近事件数量。")
    parser.add_argument("--history-path", default=None, help="可选，把本次质量摘要追加到 JSONL 历史账本。")
    return parser.parse_args()


def main() -> None:
    """脚本入口。"""
    args = parse_args()
    if not args.execute:
        payload = build_dry_run_report(user_id=args.user_id, session_id=args.session_id)
    else:
        payload = asyncio.run(
            run_playback(user_id=args.user_id, session_id=args.session_id, message_limit=args.message_limit)
        )
    if args.history_path:
        history_path = append_playback_history(payload, Path(args.history_path).expanduser())
        payload["history_path"] = str(history_path)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
