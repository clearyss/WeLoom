from __future__ import annotations

import re

from .config import env_int
from .ranking import QueryFeatures, analyze_query, compact_query, split_query_terms
from .utils import normalize_text


QUERY_EXPANSION_LIMIT = env_int("WELOOM_QUERY_EXPANSION_LIMIT", 5, minimum=1)
QUERY_EXPANSION_INPUT_MAX_CHARS = env_int("WELOOM_QUERY_EXPANSION_INPUT_MAX_CHARS", 300, minimum=1)
QUESTION_TAIL_RE = re.compile(r"(吗|呢|呀|吧|么|？|\?)$")
LEADING_MEMORY_RE = re.compile(
    r"^(我|你|他|她|它|对方)?"
    r"(以前|之前|最近|现在|当时|曾经|原来|早就)?"
    r"(有没有|是否|是不是|有无)?"
    r"(记得|知道|想知道|说过|聊过|提过|提到过|问过|讲过)?"
)


def expand_search_queries(query: str, limit: int = QUERY_EXPANSION_LIMIT) -> list[str]:
    original = normalize_text(query, max_chars=QUERY_EXPANSION_INPUT_MAX_CHARS)
    if not original:
        return []
    intent = analyze_query(original)
    candidates = [original, distilled_query(original), intent.focus]
    candidates.extend(intent_synonyms(intent))
    candidates.extend(core_term_queries(original))
    return unique_queries(candidates, limit)


def distilled_query(query: str) -> str:
    focus = compact_query(query)
    if not focus:
        return ""
    value = QUESTION_TAIL_RE.sub("", focus)
    value = LEADING_MEMORY_RE.sub("", value)
    value = re.sub(r"^想(?=考|去|做|吃|玩|买|见|学|找|要)", "", value)
    if len(value) >= 2 and value != focus:
        return value
    return focus


def core_term_queries(query: str) -> list[str]:
    terms = [
        term
        for term in split_query_terms(query, limit=20)
        if not low_value_term(term)
    ]
    out: list[str] = []
    for size in (4, 3, 2):
        value = " ".join(terms[:size])
        if value:
            out.append(value)
    out.extend(terms[:6])
    return out


def intent_synonyms(intent: QueryFeatures) -> list[str]:
    text = intent.original
    out: list[str] = []
    if intent.is_style_query:
        out.extend(
            [
                "说话风格 回复策略 口头禅 默认聊天 反报告腔",
                "句长 语气词 亲疏差异 低能量回复",
            ]
        )
    if intent.is_self_query and re.search(r"喜欢|爱好|兴趣|偏好|常玩|常吃", text):
        out.extend(["兴趣 偏好 喜欢 爱好 常玩 常吃", "我方长期事实 兴趣 偏好"])
    if intent.is_self_query and re.search(r"本科|复学|学校|学业|考试|高考|专科", text):
        out.extend(["本科 复学 学业 学校 目标", "考上本科 继续学业"])
    if intent.is_memory_query and re.search(r"承诺|约定|答应|计划", text):
        out.append("承诺 约定 计划 后续")
    return out


def low_value_term(term: str) -> bool:
    value = compact_query(term)
    if len(value) < 2:
        return True
    if value in {
        "我以",
        "你以",
        "他以",
        "她以",
        "以前",
        "之前",
        "最近",
        "现在",
        "当时",
        "说过",
        "聊过",
        "问过",
        "记得",
        "知道",
        "有没有",
        "是不是",
        "什么",
        "为什么",
    }:
        return True
    return bool(re.fullmatch(r"[我你他她它对方]*(以?前|之前|最近|现在|当时|曾经|原来|为?什么|说|说过|聊过|问过|记得|知道|有没有|是不是|吗|呢|呀|吧|么|想|过)+", value))


def unique_queries(values: list[str], limit: int) -> list[str]:
    out: list[str] = []
    for value in values:
        text = normalize_text(value, max_chars=160)
        if not text or text in out:
            continue
        out.append(text)
        if len(out) >= limit:
            break
    return out
