from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import env_int
from .query_expansion import expand_search_queries
from .ranking import analyze_query, text_relevance_score
from .retrieval_common import build_fts_query, build_like_terms, build_trigram_fts_query, has_table, query_terms
from .utils import normalize_text


REPORT_RETRIEVAL_ITEM_MAX_CHARS = env_int("WELOOM_REPORT_RETRIEVAL_ITEM_MAX_CHARS", 1200, minimum=1)
REPORT_RETRIEVAL_LIMIT = env_int("WELOOM_REPORT_RETRIEVAL_LIMIT", 8, minimum=1)
REPORT_RETRIEVAL_MAX_CANDIDATES = env_int("WELOOM_REPORT_RETRIEVAL_MAX_CANDIDATES", 80, minimum=1)
REPORT_RETRIEVAL_QUERY_MAX_CHARS = env_int("WELOOM_REPORT_RETRIEVAL_QUERY_MAX_CHARS", 500, minimum=1)
REPORT_RETRIEVAL_CONTENT_SCORE_CHARS = env_int("WELOOM_REPORT_RETRIEVAL_CONTENT_SCORE_CHARS", 1200, minimum=1)
REPORT_RETRIEVAL_ALIAS_MAX_CHARS = env_int("WELOOM_REPORT_RETRIEVAL_ALIAS_MAX_CHARS", 120, minimum=1)
REPORT_RETRIEVAL_COMPACT_TEXT_CHARS = env_int("WELOOM_REPORT_RETRIEVAL_COMPACT_TEXT_CHARS", 300, minimum=1)


@dataclass(frozen=True)
class RetrievedReportChunk:
    chunk_id: str
    report_kind: str
    session_id: str
    display_name: str
    aliases: list[str]
    title: str
    source_path: str
    chunk_index: int
    content: str
    score: float

    def as_prompt_item(self, max_chars: int = REPORT_RETRIEVAL_ITEM_MAX_CHARS) -> dict[str, Any]:
        return {
            "类型": report_kind_label(self.report_kind),
            "人物": self.display_name or "未指定",
            "标题": self.title or "未命名切块",
            "来源": Path(self.source_path).name if self.source_path else "",
            "切块": self.chunk_index,
            "相关度": round(self.score, 3),
            "内容": normalize_text(self.content, max_chars=max_chars),
        }


def search_report_chunks(
    conn: sqlite3.Connection,
    query: str,
    limit: int = REPORT_RETRIEVAL_LIMIT,
    max_candidates: int = REPORT_RETRIEVAL_MAX_CANDIDATES,
) -> list[RetrievedReportChunk]:
    if not has_table(conn, "report_chunks"):
        return []
    query = normalize_text(query, max_chars=REPORT_RETRIEVAL_QUERY_MAX_CHARS)
    if not query:
        return latest_main_chunks(conn, limit)
    scores: dict[str, float] = {}
    rows: dict[str, sqlite3.Row] = {}
    for expanded in expand_search_queries(query, limit=5):
        add_candidates(scores, rows, search_report_terms(conn, expanded, max_candidates), 1.0, query)
        add_candidates(scores, rows, search_report_fts(conn, expanded, max_candidates), 0.8, query)
        add_candidates(scores, rows, search_report_trigram_fts(conn, expanded, max_candidates), 0.75, query)
        add_candidates(scores, rows, search_report_like(conn, expanded, max_candidates), 0.6, query)
    if not scores:
        return []
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [row_to_report_chunk(rows[chunk_id], score) for chunk_id, score in ordered[:limit]]


def latest_main_chunks(conn: sqlite3.Connection, limit: int) -> list[RetrievedReportChunk]:
    rows = conn.execute(
        """
        SELECT *, 1.0 AS rank
        FROM report_chunks
        WHERE report_kind='main_report'
        ORDER BY chunk_index
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [row_to_report_chunk(row, float(row["rank"])) for row in rows]


def search_report_terms(conn: sqlite3.Connection, query: str, limit: int) -> list[sqlite3.Row]:
    if not has_table(conn, "report_terms"):
        return []
    terms = query_terms(query, limit=20)
    if not terms:
        return []
    placeholders = ",".join("?" for _ in terms)
    try:
        return conn.execute(
            f"""
            SELECT rc.*, SUM(rt.weight) AS rank
            FROM report_terms rt
            JOIN report_chunks rc ON rc.chunk_id=rt.chunk_id
            WHERE rt.term IN ({placeholders})
            GROUP BY rc.chunk_id
            ORDER BY SUM(rt.weight) DESC, rc.chunk_index ASC
            LIMIT ?
            """,
            [*terms, limit],
        ).fetchall()
    except sqlite3.OperationalError:
        return []


def search_report_fts(conn: sqlite3.Connection, query: str, limit: int) -> list[sqlite3.Row]:
    if not has_table(conn, "report_fts"):
        return []
    match = build_fts_query(query)
    if not match:
        return []
    try:
        return conn.execute(
            """
            SELECT rc.*, bm25(report_fts) AS rank
            FROM report_fts
            JOIN report_chunks rc USING(chunk_id)
            WHERE report_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (match, limit),
        ).fetchall()
    except sqlite3.OperationalError:
        return []


def search_report_trigram_fts(conn: sqlite3.Connection, query: str, limit: int) -> list[sqlite3.Row]:
    if not has_table(conn, "report_fts_trigram"):
        return []
    match = build_trigram_fts_query(query)
    if not match:
        return []
    try:
        return conn.execute(
            """
            SELECT rc.*, bm25(report_fts_trigram) AS rank
            FROM report_fts_trigram
            JOIN report_chunks rc USING(chunk_id)
            WHERE report_fts_trigram MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (match, limit),
        ).fetchall()
    except sqlite3.OperationalError:
        return []


def search_report_like(conn: sqlite3.Connection, query: str, limit: int) -> list[sqlite3.Row]:
    terms = build_like_terms(query)
    if not terms:
        return []
    clauses = []
    params: list[Any] = []
    for term in terms[:6]:
        pattern = f"%{term}%"
        clauses.append(
            "(normalized_content LIKE ? OR title LIKE ? OR display_name LIKE ? OR aliases_json LIKE ?)"
        )
        params.extend([pattern, pattern, pattern, pattern])
    params.append(limit)
    return conn.execute(
        f"""
        SELECT *, 2.0 AS rank
        FROM report_chunks
        WHERE {' OR '.join(clauses)}
        ORDER BY chunk_index ASC
        LIMIT ?
        """,
        params,
    ).fetchall()


def add_candidates(
    scores: dict[str, float],
    rows: dict[str, sqlite3.Row],
    candidates: list[sqlite3.Row],
    multiplier: float,
    query: str,
) -> None:
    for index, row in enumerate(candidates):
        chunk_id = row["chunk_id"]
        base = normalize_rank(row, index)
        score = (
            base * multiplier
            + metadata_boost(row, query)
            + report_intent_adjustment(row, query)
            + text_relevance_score(
                query,
                row["title"] or "",
                row["display_name"] or "",
                row["aliases_json"] or "",
                row["normalized_content"] or "",
                title=row["title"] or "",
            )
        )
        if score <= 0:
            continue
        scores[chunk_id] = scores.get(chunk_id, 0.0) + score
        rows[chunk_id] = row


def report_intent_adjustment(row: sqlite3.Row, query: str) -> float:
    intent = analyze_query(query)
    title = normalize_text(row["title"] or "")
    content = normalize_text(row["normalized_content"] or "", max_chars=REPORT_RETRIEVAL_CONTENT_SCORE_CHARS)
    kind = str(row["report_kind"] or "")
    score = 0.0
    if intent.is_self_query and not intent.is_contact_query:
        if re.search(r"我方长期记忆|长期事实|长期背景|偏好|兴趣|事实与事件", title + content):
            score += 42.0
        if re.search(r"关系结构|关系假设|互动风险|保护性信号|关键证据|重要关系|人物索引", title):
            score -= 90.0
        if kind in {"merge_report", "person_chunk_report"} and not re.search(r"偏好|兴趣|喜欢|长期事实|我方长期记忆", title + content):
            score -= 28.0
    if intent.is_style_query:
        if re.search(r"低置信：未进行模型分析|不能从本分块单独归纳", content):
            score -= 60.0
        if kind == "persona_profile":
            score += 35.0
        if re.search(r"覆盖完整性清单|输入覆盖清单|逐项核对", title):
            score -= 500.0
        if re.search(r"档案总览|材料来源|主要缺口", title):
            score -= 180.0
    if intent.is_contact_query:
        if kind == "person_report":
            score += 45.0
        if kind == "person_chunk_report":
            score -= 8.0
        if re.search(r"联系人概要", title):
            score += 58.0
        if re.search(r"我方长期记忆|后续聊天可用提醒|对话模拟控制卡|关系时间线", title):
            score += 28.0
        if re.search(r"表达风格|说话风格|回复策略", title) and not intent.is_style_query:
            score -= 45.0
    return score


def normalize_rank(row: sqlite3.Row, index: int) -> float:
    rank = row["rank"] if "rank" in row.keys() else 1.0
    try:
        value = float(rank)
    except (TypeError, ValueError):
        value = 1.0
    if value < 0:
        value = 30.0 / (1.0 + abs(value))
    return max(0.1, value) + max(0.0, 5.0 - index * 0.05)


def metadata_boost(row: sqlite3.Row, query: str) -> float:
    compact_query = compact_text(query)
    display = compact_text(row["display_name"] or "")
    aliases = [compact_text(v) for v in parse_aliases(row["aliases_json"])]
    title = compact_text(row["title"] or "")
    boost = 0.0
    for field in [display, title, *aliases]:
        if not field:
            continue
        if field == compact_query:
            boost += 60.0
        elif field in compact_query:
            boost += 24.0 + min(len(field), 12)
        elif compact_query in field:
            boost += 28.0 + min(len(compact_query), 12)
    kind = str(row["report_kind"])
    if kind == "person_report" and display and display in compact_query:
        boost += 18.0
    if kind == "person_chunk_report" and display and display in compact_query:
        boost += 12.0
    if kind == "main_report":
        boost += 1.0
    if kind == "persona_profile":
        boost += 18.0
        if "人物档案" in query or "档案" in compact_query or "风格" in compact_query:
            boost += 80.0
    return boost


def row_to_report_chunk(row: sqlite3.Row, score: float) -> RetrievedReportChunk:
    return RetrievedReportChunk(
        chunk_id=row["chunk_id"],
        report_kind=row["report_kind"],
        session_id=row["session_id"] or "",
        display_name=row["display_name"] or "",
        aliases=parse_aliases(row["aliases_json"]),
        title=row["title"] or "",
        source_path=row["source_path"] or "",
        chunk_index=int(row["chunk_index"] or 0),
        content=row["normalized_content"] or row["content"] or "",
        score=score,
    )


def parse_aliases(value: str) -> list[str]:
    try:
        data = json.loads(value or "[]")
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    return [normalize_text(v, max_chars=REPORT_RETRIEVAL_ALIAS_MAX_CHARS) for v in data if normalize_text(v, max_chars=REPORT_RETRIEVAL_ALIAS_MAX_CHARS)]


def compact_text(text: str) -> str:
    text = normalize_text(text, max_chars=REPORT_RETRIEVAL_COMPACT_TEXT_CHARS)
    text = re.sub(r"(是谁|是啥|为什么|什么关系|关系|好友|朋友|联系人|会话|平台|聊天|记录|知道|提到|关于|吗|呢|呀|？|\?)", "", text)
    return re.sub(r"[\s，。,.!！:：；;\"'“”‘’（）()\[\]【】/\\_-]+", "", text).lower()


def report_kind_label(kind: str) -> str:
    return {
        "main_report": "长期主报告切块",
        "persona_profile": "人物档案控制提示词",
        "person_report": "人物报告切块",
        "person_chunk_report": "原始分块分析报告",
        "merge_report": "融合过程报告",
    }.get(kind, kind)
