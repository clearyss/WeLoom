from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from .config import env_float, env_int
from .utils import normalize_text


NOISE_RE = re.compile(
    r"(是谁|是啥|是什么|为什么|什么关系|什么|关系|好友|朋友|联系人|会话|平台|聊天记录|聊天|记录|"
    r"知道|记得|提到|关于|告诉我|帮我|一下|吗|呢|呀|吧|？|\?)"
)
PUNCT_RE = re.compile(r"[\s，。,.!！:：；;\"'“”‘’（）()\[\]【】/\\_\-—~～…]+")
CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+\-.]{1,}|[0-9]{2,}")

STOP_TERMS = {
    "这个",
    "那个",
    "我以",
    "你以",
    "他以",
    "她以",
    "就是",
    "不是",
    "什么",
    "为什么",
    "关系",
    "好友",
    "朋友",
    "联系人",
    "会话",
    "平台",
    "聊天",
    "记录",
    "知道",
    "记得",
    "一下",
    "现在",
    "以前",
    "之前",
    "最近",
    "当时",
    "说过",
    "聊过",
    "问过",
    "记得",
    "说话",
    "风格",
}
RANKING_QUERY_MAX_CHARS = env_int("WELOOM_RANKING_QUERY_MAX_CHARS", 500, minimum=1)
RANKING_TERM_LIMIT = env_int("WELOOM_RANKING_TERM_LIMIT", 12, minimum=1)
RANKING_CASUAL_MAX_CHARS = env_int("WELOOM_RANKING_CASUAL_MAX_CHARS", 28, minimum=1)
RANKING_EXACT_FOCUS_SCORE = env_float("WELOOM_RANKING_EXACT_FOCUS_SCORE", 55.0)
RANKING_FIELD_FOCUS_SCORE = env_float("WELOOM_RANKING_FIELD_FOCUS_SCORE", 18.0)
RANKING_TERM_BASE_SCORE = env_float("WELOOM_RANKING_TERM_BASE_SCORE", 7.0)
RANKING_COVERAGE_SCORE = env_float("WELOOM_RANKING_COVERAGE_SCORE", 25.0)

LOW_VALUE_REPORT_TITLE_RE = re.compile(
    r"(覆盖完整性清单|输入覆盖清单|融合报告概要|本轮输入覆盖|原始分析纪律|"
    r"缓存前缀|免责声明|材料来源|逐项核对)"
)
LOW_VALUE_TERM_RE = re.compile(r"^(我|你|他|她|它|对方)?(以?前|之前|最近|现在|当时|曾经|原来|为?什么|说|说过|聊过|问过|记得|知道|有没有|是不是|吗|呢|呀|吧|么|想|过)+$")
STYLE_TITLE_RE = re.compile(r"(说话风格|表达风格|回复策略|风格控制器|常用措辞|口头禅)")
PERSON_TITLE_RE = re.compile(r"(联系人概要|人物索引|后续聊天可用提醒|关系时间线|关系假设|长期记忆)")
FACT_TITLE_RE = re.compile(r"(长期事实|长期背景|我方长期记忆|关键事实|关键事件|偏好|计划)")
RELATION_ANALYSIS_TITLE_RE = re.compile(r"(关系结构|关系假设|互动风险|保护性信号|关键证据|重要关系|人物索引)")


@dataclass(frozen=True)
class QueryFeatures:
    original: str
    focus: str
    terms: tuple[str, ...]
    is_style_query: bool
    is_contact_query: bool
    is_self_query: bool
    is_memory_query: bool
    is_realtime_query: bool
    is_casual_query: bool


def analyze_query(query: str) -> QueryFeatures:
    original = normalize_text(query, max_chars=RANKING_QUERY_MAX_CHARS)
    focus = compact_query(original)
    terms = tuple(split_query_terms(original, limit=env_int("WELOOM_RANKING_ANALYZE_TERM_LIMIT", 14, minimum=1)))
    style = bool(re.search(r"说话风格|语气|口头禅|口癖|怎么说话|像我|模仿|回复风格|本人表达", original))
    relationship_emotion = bool(re.search(r"后悔|遗憾|分别|分开|断了|断联|安全感|在乎|舍不得|难过", original))
    relationship_target = bool(re.search(r"(?:和|与|跟|同).{1,32}(?:后悔|遗憾|分别|分开|断了|断联|安全感|在乎|舍不得|难过)", original))
    contact = bool(re.search(r"是谁|什么关系|好友|朋友|联系人|会话|备注|昵称|认识|和我", original)) or relationship_target
    self_query = bool(re.search(r"我(?:喜欢|讨厌|叫|是|在|住|想|要|会|不会|以前|之前|最近|性格|习惯|口头禅|风格)", original))
    memory = bool(re.search(r"记得|聊过|说过|发生|当时|以前|之前|最近|什么时候|为什么|怎么回事|有没有", original)) or relationship_emotion
    realtime = bool(
        re.search(
            r"(你)?(现在)?在?干嘛|干嘛呢|忙吗|忙不忙|睡了吗|醒了吗|起床了吗|吃了吗|吃饭了吗|到哪了|到家了吗|"
            r"现在怎么样|今天怎么样|今天咋样|还好吗|还好么|咋样了|怎么样了|在不在|在吗",
            original,
        )
    )
    casual = realtime or (len(original) <= RANKING_CASUAL_MAX_CHARS and not any([style, contact, self_query, memory]))
    return QueryFeatures(
        original=original,
        focus=focus,
        terms=terms,
        is_style_query=style,
        is_contact_query=contact,
        is_self_query=self_query,
        is_memory_query=memory,
        is_realtime_query=realtime,
        is_casual_query=casual,
    )


def compact_query(text: str) -> str:
    value = normalize_text(text, max_chars=RANKING_QUERY_MAX_CHARS).lower()
    value = NOISE_RE.sub("", value)
    return PUNCT_RE.sub("", value)


def split_query_terms(text: str, limit: int = RANKING_TERM_LIMIT) -> list[str]:
    normalized = normalize_text(text, max_chars=RANKING_QUERY_MAX_CHARS).lower()
    focus = compact_query(normalized)
    candidates: list[str] = []
    for value in [focus, normalized]:
        if value and 2 <= len(value) <= 40:
            candidates.append(value)
    for token in LATIN_RE.findall(normalized):
        candidates.append(token.lower())
    for seq in CJK_RE.findall(focus or normalized):
        if len(seq) <= 8:
            candidates.append(seq)
        if len(seq) >= 3:
            candidates.extend(seq[i : i + 3] for i in range(len(seq) - 2))
        if len(seq) >= 2:
            candidates.extend(seq[i : i + 2] for i in range(len(seq) - 1))
    return unique_terms(candidates, limit)


def unique_terms(candidates: Iterable[str], limit: int) -> list[str]:
    out: list[str] = []
    for item in candidates:
        term = compact_query(item)
        if len(term) < 2 or term in STOP_TERMS or LOW_VALUE_TERM_RE.fullmatch(term):
            continue
        if term not in out:
            out.append(term)
        if len(out) >= limit:
            break
    return out


def text_relevance_score(query: str, *fields: str, title: str = "") -> float:
    features = analyze_query(query)
    if not features.original:
        return 0.0
    compact_fields = [compact_query(field) for field in fields if normalize_text(field)]
    joined = "\n".join(compact_fields)
    if not joined:
        return 0.0
    score = 0.0
    if features.focus:
        if features.focus in joined:
            score += RANKING_EXACT_FOCUS_SCORE + min(len(features.focus), 25)
        elif any(field and field in features.focus and len(field) >= 3 for field in compact_fields):
            score += RANKING_FIELD_FOCUS_SCORE
    matched = 0
    for term in features.terms:
        if term in joined:
            matched += 1
            score += RANKING_TERM_BASE_SCORE + min(len(term), 8)
    if features.terms:
        coverage = matched / len(features.terms)
        score += coverage * RANKING_COVERAGE_SCORE
        if matched == 0:
            score -= 20.0
        elif coverage < 0.34 and len(features.terms) >= 3:
            score -= 8.0
    score += report_title_adjustment(query, title)
    return score


def report_title_adjustment(query: str, title: str) -> float:
    if not title:
        return 0.0
    features = analyze_query(query)
    value = normalize_text(title)
    score = 0.0
    if LOW_VALUE_REPORT_TITLE_RE.search(value) and not re.search(r"覆盖|完整性|遗漏|清单", features.original):
        score -= 220.0
    if features.is_style_query and STYLE_TITLE_RE.search(value):
        score += 42.0
    if features.is_contact_query and PERSON_TITLE_RE.search(value):
        score += 22.0
    if features.is_self_query and FACT_TITLE_RE.search(value):
        score += 24.0
    if features.is_self_query and not features.is_contact_query and RELATION_ANALYSIS_TITLE_RE.search(value):
        score -= 36.0
    return score


def relevance_reason(query: str, *fields: str, max_terms: int = 5) -> str:
    features = analyze_query(query)
    joined = compact_query("\n".join(fields))
    matches = [term for term in features.terms if term in joined][:max_terms]
    if features.focus and features.focus in joined:
        return f"精确命中“{features.focus}”"
    if matches:
        return "命中关键词：" + "、".join(matches)
    return "弱相关候选，需结合上下文谨慎使用"
