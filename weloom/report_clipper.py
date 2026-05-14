from __future__ import annotations

import re

from .config import env_int
from .query_expansion import expand_search_queries
from .ranking import analyze_query, compact_query, text_relevance_score
from .utils import normalize_text


HEADING_RE = re.compile(r"^#{1,4}\s+(.+?)\s*$", re.M)
TABLE_ROW_RE = re.compile(r"^\|.*\|$", re.M)
REPORT_CLIP_PERSONA_TOP_SECTIONS = env_int("WELOOM_REPORT_CLIP_PERSONA_TOP_SECTIONS", 3, minimum=0)
REPORT_CLIP_MAIN_TOP_SECTIONS = env_int("WELOOM_REPORT_CLIP_MAIN_TOP_SECTIONS", 4, minimum=0)
REPORT_CLIP_TABLE_MATCH_LIMIT = env_int("WELOOM_REPORT_CLIP_TABLE_MATCH_LIMIT", 8, minimum=0)
REPORT_CLIP_TABLE_QUERY_LIMIT = env_int("WELOOM_REPORT_CLIP_TABLE_QUERY_LIMIT", 6, minimum=1)
REPORT_CLIP_SECTION_TITLE_CHARS = env_int("WELOOM_REPORT_CLIP_SECTION_TITLE_CHARS", 80, minimum=1)
REPORT_CLIP_DEDUPE_MARKER_CHARS = env_int("WELOOM_REPORT_CLIP_DEDUPE_MARKER_CHARS", 120, minimum=1)


def clip_persona_profile(text: str, query: str, max_chars: int | None) -> str:
    text = normalize_text(text)
    if max_chars is None or len(text) <= max_chars:
        return text
    intent = analyze_query(query)
    sections = split_sections(text)
    chosen: list[str] = []
    if intent.is_contact_query:
        rows = matching_table_rows(text, query)
        if rows:
            chosen.append("## 命中人物索引\n" + "\n".join(rows))
    if intent.is_style_query:
        chosen.extend(sections_by_title(sections, ["说话风格", "反报告腔", "场景回复", "记忆使用", "反幻觉"]))
    elif intent.is_contact_query:
        chosen.extend(sections_by_title(sections, ["关系与场景策略", "记忆使用", "反幻觉", "说话风格"]))
    elif intent.is_self_query or intent.is_memory_query:
        chosen.extend(sections_by_title(sections, ["稳定身份", "长期背景", "三层记忆", "记忆使用", "反幻觉", "说话风格"]))
    else:
        chosen.extend(sections_by_title(sections, ["说话风格", "记忆使用", "反幻觉"]))
    chosen.extend(top_scored_sections(sections, query, REPORT_CLIP_PERSONA_TOP_SECTIONS))
    return trim_joined(chosen, max_chars)


def clip_main_report(text: str, query: str, max_chars: int | None) -> str:
    text = normalize_text(text)
    if max_chars is None or len(text) <= max_chars:
        return text
    sections = split_sections(text)
    intent = analyze_query(query)
    chosen: list[str] = []
    if intent.is_style_query:
        chosen.extend(sections_by_title(sections, ["稳定表达风格", "聊天代理使用规则", "记忆路由规则"]))
    elif intent.is_contact_query:
        chosen.extend(sections_by_title(sections, ["重要关系与人物索引", "聊天代理使用规则", "记忆路由规则"]))
    elif intent.is_self_query or intent.is_memory_query:
        chosen.extend(sections_by_title(sections, ["全局长期事实", "长期事实", "长期背景", "稳定表达风格", "记忆路由规则"]))
    chosen.extend(top_scored_sections(sections, query, REPORT_CLIP_MAIN_TOP_SECTIONS))
    return trim_joined(chosen, max_chars)


def split_sections(text: str) -> list[tuple[str, str]]:
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [("全文", text)]
    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        head = normalize_text(text[: matches[0].start()])
        if head:
            sections.append(("开头", head))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        title = normalize_text(match.group(1), max_chars=REPORT_CLIP_SECTION_TITLE_CHARS)
        content = normalize_text(text[match.start() : end])
        if content:
            sections.append((title, content))
    return sections


def sections_by_title(sections: list[tuple[str, str]], keywords: list[str]) -> list[str]:
    out: list[str] = []
    for title, content in sections:
        if any(key in title for key in keywords):
            out.append(content)
    return out


def top_scored_sections(sections: list[tuple[str, str]], query: str, limit: int) -> list[str]:
    scored: list[tuple[float, str]] = []
    for title, content in sections:
        score = text_relevance_score(query, title, content, title=title)
        if score > 0:
            scored.append((score, content))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [content for _, content in scored[:limit]]


def matching_table_rows(text: str, query: str) -> list[str]:
    compact_terms = table_match_terms(query)
    if not compact_terms:
        return []
    rows = TABLE_ROW_RE.findall(text)
    if not rows:
        return []
    header = rows[:2]
    matches = [
        row
        for row in rows[2:]
        if any(term and term in compact_query(row) for term in compact_terms)
    ]
    if not matches:
        return []
    return [*header, *matches[:REPORT_CLIP_TABLE_MATCH_LIMIT]]


def table_match_terms(query: str) -> list[str]:
    out: list[str] = []
    for value in expand_search_queries(query, limit=REPORT_CLIP_TABLE_QUERY_LIMIT):
        compact = compact_query(value)
        if compact and compact not in out:
            out.append(compact)
    return out


def trim_joined(parts: list[str], max_chars: int) -> str:
    out: list[str] = []
    seen: set[str] = set()
    size = 0
    for part in parts:
        text = normalize_text(part)
        if not text:
            continue
        marker = compact_query(text[:REPORT_CLIP_DEDUPE_MARKER_CHARS])
        if marker in seen:
            continue
        seen.add(marker)
        remaining = max_chars - size - (2 if out else 0)
        if remaining <= 0:
            break
        if len(text) > remaining:
            text = normalize_text(text, max_chars=max(0, remaining))
        out.append(text)
        size += len(text) + 2
        if size >= max_chars:
            break
    return normalize_text("\n\n".join(out), max_chars=max_chars)
