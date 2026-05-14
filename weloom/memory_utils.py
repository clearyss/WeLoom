from __future__ import annotations

import json
from typing import Any

from .config import env_int
from .contacts import ContactMemory, mask_sensitive_text, volume_label
from .ranking import QueryFeatures, compact_query, relevance_reason
from .report_store import ReportSelection
from .retrieval import ReplyExample, RetrievedMessage
from .utils import compact_json, normalize_text


MEMORY_MAIN_BUDGET_CONTACT = env_int("WELOOM_MEMORY_MAIN_BUDGET_CONTACT", 3200, minimum=0)
MEMORY_MAIN_BUDGET_STYLE = env_int("WELOOM_MEMORY_MAIN_BUDGET_STYLE", 1600, minimum=0)
MEMORY_MAIN_BUDGET_SELF = env_int("WELOOM_MEMORY_MAIN_BUDGET_SELF", 5200, minimum=0)
MEMORY_MAIN_BUDGET_DEFAULT = env_int("WELOOM_MEMORY_MAIN_BUDGET_DEFAULT", 2600, minimum=0)
MEMORY_PERSONA_BUDGET_STYLE = env_int("WELOOM_MEMORY_PERSONA_BUDGET_STYLE", 7600, minimum=0)
MEMORY_PERSONA_BUDGET_CONTACT = env_int("WELOOM_MEMORY_PERSONA_BUDGET_CONTACT", 8200, minimum=0)
MEMORY_PERSONA_BUDGET_CASUAL = env_int("WELOOM_MEMORY_PERSONA_BUDGET_CASUAL", 4200, minimum=0)
MEMORY_PERSONA_BUDGET_DEFAULT = env_int("WELOOM_MEMORY_PERSONA_BUDGET_DEFAULT", 6800, minimum=0)
MEMORY_PERSON_BUDGET_CONTACT = env_int("WELOOM_MEMORY_PERSON_BUDGET_CONTACT", 9500, minimum=0)
MEMORY_PERSON_BUDGET_SELF = env_int("WELOOM_MEMORY_PERSON_BUDGET_SELF", 5200, minimum=0)
MEMORY_PERSON_BUDGET_DEFAULT = env_int("WELOOM_MEMORY_PERSON_BUDGET_DEFAULT", 3600, minimum=0)
MEMORY_REPORT_CHUNK_LIMIT_CONTACT = env_int("WELOOM_MEMORY_REPORT_CHUNK_LIMIT_CONTACT", 8, minimum=0)
MEMORY_REPORT_CHUNK_LIMIT_DEFAULT = env_int("WELOOM_MEMORY_REPORT_CHUNK_LIMIT_DEFAULT", 8, minimum=0)
MEMORY_TRIM_REPORT_PAYLOAD_CHARS = env_int("WELOOM_MEMORY_TRIM_REPORT_PAYLOAD_CHARS", 2500, minimum=1)
MEMORY_EXAMPLE_PREVIEW_CHARS = env_int("WELOOM_MEMORY_EXAMPLE_PREVIEW_CHARS", 80, minimum=1)
MEMORY_EXAMPLE_TEXT_PREVIEW_CHARS = env_int("WELOOM_MEMORY_EXAMPLE_TEXT_PREVIEW_CHARS", 100, minimum=1)
MEMORY_EXAMPLE_KEY_CHARS = env_int("WELOOM_MEMORY_EXAMPLE_KEY_CHARS", 160, minimum=1)
MEMORY_PREVIEW_LINE_CHARS = env_int("WELOOM_MEMORY_PREVIEW_LINE_CHARS", 90, minimum=1)
MEMORY_PAYLOAD_CONTENT_CHARS = env_int("WELOOM_MEMORY_PAYLOAD_CONTENT_CHARS", 180, minimum=1)
MEMORY_PAYLOAD_SCENE_CHARS = env_int("WELOOM_MEMORY_PAYLOAD_SCENE_CHARS", 160, minimum=1)
MEMORY_PAYLOAD_REPLY_CHARS = env_int("WELOOM_MEMORY_PAYLOAD_REPLY_CHARS", 160, minimum=1)
MEMORY_REPORT_PREVIEW_CHARS = env_int("WELOOM_MEMORY_REPORT_PREVIEW_CHARS", 80, minimum=1)


def related_contact_queries(
    contacts: list[ContactMemory],
    fallback: list[str],
    source_query: str = "",
) -> list[str]:
    out: list[str] = []
    compact_source = compact_query(source_query)
    for item in contacts:
        names = [item.display_name]
        display_compact = compact_query(item.display_name)
        if not display_compact or display_compact not in compact_source:
            names.extend(item.aliases[:2])
        else:
            names.extend(alias for alias in item.aliases[:2] if compact_query(alias) in compact_source)
        for query in names:
            if query and query not in out:
                out.append(query)
    for query in fallback:
        if query and query not in out:
            out.append(query)
    return out


def report_main_budget(intent: QueryFeatures) -> int:
    if intent.is_realtime_query or intent.is_casual_query:
        return 0
    if intent.is_contact_query:
        return MEMORY_MAIN_BUDGET_CONTACT
    if intent.is_style_query:
        return MEMORY_MAIN_BUDGET_STYLE
    if intent.is_self_query or intent.is_memory_query:
        return MEMORY_MAIN_BUDGET_SELF
    return MEMORY_MAIN_BUDGET_DEFAULT


def report_persona_budget(intent: QueryFeatures) -> int:
    if intent.is_realtime_query:
        return 0
    if intent.is_style_query:
        return MEMORY_PERSONA_BUDGET_STYLE
    if intent.is_contact_query:
        return MEMORY_PERSONA_BUDGET_CONTACT
    if intent.is_casual_query:
        return MEMORY_PERSONA_BUDGET_CASUAL
    return MEMORY_PERSONA_BUDGET_DEFAULT


def report_person_budget(intent: QueryFeatures) -> int | None:
    if intent.is_realtime_query or intent.is_casual_query:
        return 0
    if intent.is_contact_query:
        return MEMORY_PERSON_BUDGET_CONTACT
    if intent.is_memory_query or intent.is_self_query:
        return MEMORY_PERSON_BUDGET_SELF
    return MEMORY_PERSON_BUDGET_DEFAULT


def report_chunk_budget(intent: QueryFeatures) -> int:
    if intent.is_realtime_query or intent.is_casual_query:
        return 0
    if intent.is_contact_query or intent.is_self_query:
        return MEMORY_REPORT_CHUNK_LIMIT_CONTACT
    return MEMORY_REPORT_CHUNK_LIMIT_DEFAULT


def clamp_int(value: Any, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = minimum
    return max(minimum, min(maximum, parsed))


def as_example_preview(item: ReplyExample | str) -> str:
    if hasattr(item, "as_prompt_block"):
        return item.as_prompt_block(max_chars=MEMORY_EXAMPLE_PREVIEW_CHARS)
    return normalize_text(str(item), max_chars=MEMORY_EXAMPLE_TEXT_PREVIEW_CHARS)


def example_key(item: ReplyExample | str) -> str:
    if isinstance(item, ReplyExample):
        return item.turn_id
    return normalize_text(item, max_chars=MEMORY_EXAMPLE_KEY_CHARS)


def memory_preview(item: RetrievedMessage, query: str) -> str:
    return f"{item.as_prompt_line(max_chars=MEMORY_PREVIEW_LINE_CHARS)}｜{relevance_reason(query, item.content, item.session_name, item.speaker_name)}"


def memory_item_payload(item: RetrievedMessage, query: str) -> dict[str, Any]:
    return {
        "time": item.time_text,
        "session": mask_sensitive_text(item.session_name),
        "speaker": "星渊清梦" if item.speaker_role == "self" else mask_sensitive_text(item.speaker_name or "对方"),
        "content": mask_sensitive_text(normalize_text(item.content, max_chars=MEMORY_PAYLOAD_CONTENT_CHARS)),
        "relevance": round(item.score, 3),
        "reason": relevance_reason(query, item.content, item.session_name, item.speaker_name),
    }


def style_item_payload(item: ReplyExample | str, query: str) -> dict[str, Any]:
    if isinstance(item, ReplyExample):
        return {
            "session": mask_sensitive_text(item.session_name),
            "time": item.time_text,
            "scene": mask_sensitive_text(normalize_text(item.prompt_text, max_chars=MEMORY_PAYLOAD_SCENE_CHARS)),
            "reply": mask_sensitive_text(normalize_text(item.response_text, max_chars=MEMORY_PAYLOAD_REPLY_CHARS)),
            "style_use": relevance_reason(query, item.prompt_text, item.response_text, item.context_text),
        }
    return {
        "reply": mask_sensitive_text(normalize_text(str(item), max_chars=MEMORY_PAYLOAD_REPLY_CHARS)),
        "style_use": "兜底本人短句样本，只模仿语气，不当事实证据",
    }


def contact_preview(item: ContactMemory) -> str:
    return f"{item.display_name}｜{volume_label(item.total_messages, item.cleaned_messages)}｜{item.relationship_hint}"


def contact_item_payload(item: ContactMemory) -> dict[str, Any]:
    return {
        "display_name": mask_sensitive_text(item.display_name),
        "aliases": [mask_sensitive_text(v) for v in item.aliases[:5]],
        "relationship_hint": item.relationship_hint,
        "chat_intensity": volume_label(item.total_messages, item.cleaned_messages),
        "time_range": f"{item.time_start} 至 {item.time_end}",
        "recent_self": [mask_sensitive_text(v) for v in item.recent_self],
        "recent_other": [mask_sensitive_text(v) for v in item.recent_other],
    }


def report_hit_count(selection: ReportSelection | None) -> int:
    if selection is None:
        return 0
    return len(selection.person_reports) + len(selection.report_chunks or [])


def report_preview(selection: ReportSelection | None) -> list[str]:
    if selection is None:
        return []
    values = [
        f"{item.display_name or '长期报告'}｜{item.title or item.report_kind}"
        for item in (selection.report_chunks or [])[:5]
    ]
    if len(values) < 3:
        values.extend(item.get("display_name", "") for item in selection.person_reports[:3])
    return [mask_sensitive_text(normalize_text(value, max_chars=MEMORY_REPORT_PREVIEW_CHARS)) for value in values if value]


def merge_report_payloads(current: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    out = dict(current)
    for key in ["人物档案", "主报告"]:
        value = incoming.get(key)
        old = out.get(key)
        if isinstance(value, str) and value and not value.startswith("未找到"):
            if not isinstance(old, str) or old.startswith("未找到") or len(value) > len(old):
                out[key] = value
    for key in ["命中人物报告", "精准命中报告切块", "命中联系人"]:
        out[key] = merge_list(out.get(key), incoming.get(key))
    return out


def merge_list(left: Any, right: Any) -> list[Any]:
    out: list[Any] = []
    for value in [left, right]:
        if isinstance(value, list):
            for item in value:
                marker = json.dumps(item, ensure_ascii=False, sort_keys=True) if isinstance(item, dict) else str(item)
                if marker and all(marker != (json.dumps(old, ensure_ascii=False, sort_keys=True) if isinstance(old, dict) else str(old)) for old in out):
                    out.append(item)
    if any(isinstance(item, dict) for item in out):
        out = [item for item in out if not (isinstance(item, str) and item.startswith("未命中"))]
    return out


def trim_report_payload(payload: dict[str, Any]) -> dict[str, Any]:
    text = compact_json(payload, max_chars=MEMORY_TRIM_REPORT_PAYLOAD_CHARS)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {"摘要": text}
    return data if isinstance(data, dict) else {"摘要": text}
