from __future__ import annotations

import re
from statistics import median
from typing import Any

from .config import env_int
from .ranking import QueryFeatures, analyze_query
from .retrieval import ReplyExample
from .utils import normalize_text


META_PREFIX_RE = re.compile(
    r"^\s*(?:星渊清梦|我|回复)\s*[:：]\s*|^\s*(?:根据|从|结合)(?:你给的)?(?:资料|记录|数据库|检索结果|报告)(?:来看|显示|里看)?[，,:：\s]*"
)
FORBIDDEN_SOURCE_RE = re.compile(
    r"(?:根据|从|结合)(?:你给的)?(?:资料|记录|数据库|检索结果|报告)(?:来看|显示|里看)?[，,:：\s]*"
)
FENCE_RE = re.compile(r"^```(?:text|json|markdown)?\s*|\s*```$", re.I)
CHAT_TOKENS_REALTIME = env_int("WELOOM_CHAT_TOKENS_REALTIME", 1200, minimum=1)
CHAT_TOKENS_CONTACT = env_int("WELOOM_CHAT_TOKENS_CONTACT", 1600, minimum=1)
CHAT_TOKENS_STYLE = env_int("WELOOM_CHAT_TOKENS_STYLE", 1800, minimum=1)
CHAT_TOKENS_MEMORY = env_int("WELOOM_CHAT_TOKENS_MEMORY", 1800, minimum=1)
CHAT_TOKENS_DEFAULT = env_int("WELOOM_CHAT_TOKENS_DEFAULT", 1400, minimum=1)
RESPONSE_STYLE_EXAMPLE_CHARS = env_int("WELOOM_RESPONSE_STYLE_EXAMPLE_CHARS", 300, minimum=1)


def build_output_plan(
    profile: dict[str, Any] | None,
    user_text: str,
    examples: list[Any] | None = None,
) -> dict[str, Any]:
    intent = analyze_query(user_text)
    return {
        "当前意图": intent_labels(intent),
        "回复长度": length_guidance(intent),
        "材料使用": material_guidance(intent),
        "口吻校准": tone_guidance(profile or {}, examples or []),
        "最终自检": final_checks(intent),
    }


def completion_token_budget(user_text: str) -> int:
    intent = analyze_query(user_text)
    if intent.is_realtime_query or intent.is_casual_query:
        return CHAT_TOKENS_REALTIME
    if intent.is_contact_query:
        return CHAT_TOKENS_CONTACT
    if intent.is_style_query:
        return CHAT_TOKENS_STYLE
    if intent.is_self_query or intent.is_memory_query:
        return CHAT_TOKENS_MEMORY
    return CHAT_TOKENS_DEFAULT


def sanitize_final_reply(text: str) -> str:
    value = normalize_text(text)
    if not value:
        return ""
    value = FENCE_RE.sub("", value).strip()
    for _ in range(3):
        updated = META_PREFIX_RE.sub("", value).strip()
        if updated == value:
            break
        value = updated
    value = FORBIDDEN_SOURCE_RE.sub("", value)
    value = re.sub(r"\b(?:retrieved_context|公开检索轨迹|工具调用|系统提示词)\b[:：]?", "", value)
    return normalize_text(value)


def intent_labels(intent: QueryFeatures) -> list[str]:
    labels: list[str] = []
    if intent.is_realtime_query:
        labels.append("即时状态/寒暄")
    if intent.is_casual_query:
        labels.append("日常闲聊")
    if intent.is_contact_query:
        labels.append("联系人/关系")
    if intent.is_self_query:
        labels.append("本人事实/偏好")
    if intent.is_memory_query:
        labels.append("历史记忆")
    if intent.is_style_query:
        labels.append("说话风格")
    return labels or ["普通对话"]


def length_guidance(intent: QueryFeatures) -> str:
    if intent.is_realtime_query:
        return "像即时通讯短消息，1-2个短句即可；不要从历史记录编造当前地点、行为或身体状态。"
    if intent.is_casual_query:
        return "优先1-2个短句；不要为了展示记忆而展开。"
    if intent.is_contact_query:
        return "先一句自然关系感，再补1-2个关键线索；用户没要求详细时不要长篇。"
    if intent.is_style_query:
        return "可以用自述口吻短解释，但避免报告标题和清单腔。"
    if intent.is_self_query or intent.is_memory_query:
        return "先给结论，再补最关键的一两点；证据不足时自然说不确定。"
    return "保持口语化短段落。"


def material_guidance(intent: QueryFeatures) -> list[str]:
    if intent.is_realtime_query:
        return [
            "相似对话只用于学语气和节奏。",
            "历史记忆、报告、旧样本都不能当作此刻正在发生的事实。",
            "可以用低承诺回答，例如“没干嘛”“刚在看消息”“还行吧”这类短口吻。",
        ]
    if intent.is_casual_query:
        return [
            "优先使用相似回复样本的节奏。",
            "除非用户主动问记忆，否则不展开长期报告。",
        ]
    return [
        "事实优先使用原始片段和精准报告切块。",
        "人物档案负责路由和风格，不替代原始证据。",
        "相似回复样本只决定怎么说，不决定说什么。",
    ]


def tone_guidance(profile: dict[str, Any], examples: list[Any]) -> dict[str, Any]:
    fingerprint = profile.get("style_fingerprint", {}) if isinstance(profile, dict) else {}
    length_percentiles = fingerprint.get("length_percentiles", {}) if isinstance(fingerprint, dict) else {}
    example_lengths = [len(example_response(item)) for item in examples if example_response(item)]
    data: dict[str, Any] = {
        "历史句长": {
            "p50": length_percentiles.get("p50"),
            "p80": length_percentiles.get("p80"),
            "短句占比": fingerprint.get("short_message_ratio_15"),
        },
        "常见短回复": [item.get("text") for item in profile.get("common_phrases", [])[:8] if isinstance(item, dict) and item.get("text")] if isinstance(profile, dict) else [],
    }
    if example_lengths:
        data["本轮样本句长"] = {
            "中位数": int(median(example_lengths)),
            "最短": min(example_lengths),
            "最长": max(example_lengths),
        }
    return data


def final_checks(intent: QueryFeatures) -> list[str]:
    checks = [
        "最终只输出要发出去的话。",
        "不要出现资料、记录、报告、检索、证据链等来源词。",
        "不要把低置信推断说死。",
    ]
    if intent.is_realtime_query:
        checks.append("没有本轮上下文支持时，不要回答具体正在做什么。")
    return checks


def example_response(item: Any) -> str:
    if isinstance(item, ReplyExample):
        return normalize_text(item.response_text, max_chars=RESPONSE_STYLE_EXAMPLE_CHARS)
    return normalize_text(str(item), max_chars=RESPONSE_STYLE_EXAMPLE_CHARS)
