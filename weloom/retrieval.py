from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any

from .config import env_int
from .indexing import has_fts
from .query_expansion import expand_search_queries
from .ranking import text_relevance_score
from .retrieval_common import (
    RETRIEVAL_EXPANDED_QUERY_LIMIT,
    RETRIEVAL_EXPANSION_DECAY,
    RETRIEVAL_FTS_SOURCE_WEIGHT,
    RETRIEVAL_LIKE_SOURCE_WEIGHT,
    RETRIEVAL_LIKE_TERM_LIMIT,
    RETRIEVAL_MESSAGE_LIMIT,
    RETRIEVAL_QUERY_MAX_CHARS,
    RETRIEVAL_RRF_K,
    RETRIEVAL_RRF_SCALE,
    RETRIEVAL_TERM_LIMIT,
    RETRIEVAL_TERM_SOURCE_WEIGHT,
    RETRIEVAL_TRIGRAM_SOURCE_WEIGHT,
    build_fts_query,
    build_like_terms,
    build_trigram_fts_query,
    diversify_ranked_rows,
    has_table,
    metadata_boost,
    normalized_rank,
    query_terms,
    retrieval_filters,
)
from .retrieval_context import attach_neighbor_context
from .retrieval_turns import ReplyExample, latest_reply_examples, search_reply_examples
from .utils import normalize_text, timestamp_to_text


@dataclass
class RetrievedMessage:
    message_id: str
    session_id: str
    time_text: str
    session_name: str
    speaker_role: str
    speaker_name: str
    content: str
    score: float
    neighbor_context: str = ""

    def as_prompt_line(self, max_chars: int = env_int("WELOOM_RETRIEVAL_MESSAGE_PROMPT_CHARS", 180, minimum=1)) -> str:
        content = normalize_text(self.content, max_chars=max_chars)
        role = "我" if self.speaker_role == "self" else self.speaker_name or "对方"
        base = f"- [{self.time_text}｜{self.session_name}｜{role}] {content}"
        context = normalize_text(self.neighbor_context, max_chars=max_chars)
        return f"{base}\n  前后文：{context}" if context else base

def search_messages(
    conn: sqlite3.Connection,
    query: str,
    limit: int = RETRIEVAL_MESSAGE_LIMIT,
    speaker_role: str | None = None,
    session_ids: list[str] | None = None,
) -> list[RetrievedMessage]:
    query = normalize_text(query, max_chars=RETRIEVAL_QUERY_MAX_CHARS)
    if not query:
        return []
    sources: list[tuple[list[sqlite3.Row], float]] = []
    for query_index, expanded in enumerate(expand_search_queries(query, limit=RETRIEVAL_EXPANDED_QUERY_LIMIT)):
        decay = RETRIEVAL_EXPANSION_DECAY ** query_index
        if has_table(conn, "message_terms"):
            sources.append((search_term_index(conn, expanded, limit, speaker_role, session_ids), RETRIEVAL_TERM_SOURCE_WEIGHT * decay))
        if has_fts(conn):
            sources.append((search_fts(conn, expanded, limit, speaker_role, session_ids), RETRIEVAL_FTS_SOURCE_WEIGHT * decay))
        if has_table(conn, "message_fts_trigram"):
            sources.append((search_trigram_fts(conn, expanded, limit, speaker_role, session_ids), RETRIEVAL_TRIGRAM_SOURCE_WEIGHT * decay))
        sources.append((search_like(conn, expanded, limit * 2, speaker_role, session_ids), RETRIEVAL_LIKE_SOURCE_WEIGHT * decay))
    return attach_neighbor_context(conn, fuse_message_rows(sources, limit, query))


def search_term_index(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    speaker_role: str | None = None,
    session_ids: list[str] | None = None,
) -> list[sqlite3.Row]:
    terms = query_terms(query, limit=RETRIEVAL_TERM_LIMIT)
    if not terms:
        return []
    placeholders = ",".join("?" for _ in terms)
    filters, filter_params = retrieval_filters("cm", speaker_role, session_ids)
    try:
        return conn.execute(
            f"""
            SELECT cm.*, SUM(mt.weight) AS rank
            FROM message_terms mt
            JOIN cleaned_messages cm ON cm.message_id = mt.message_id
            WHERE mt.term IN ({placeholders})
              {filters}
            GROUP BY cm.message_id
            ORDER BY SUM(mt.weight) DESC, cm.create_time DESC
            LIMIT ?
            """,
            [*terms, *filter_params, limit],
        ).fetchall()
    except sqlite3.OperationalError:
        return []


def search_fts(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    speaker_role: str | None = None,
    session_ids: list[str] | None = None,
) -> list[sqlite3.Row]:
    match = build_fts_query(query)
    if not match:
        return []
    filters, filter_params = retrieval_filters("cm", speaker_role, session_ids)
    try:
        return conn.execute(
            f"""
            SELECT cm.*, bm25(message_fts) AS rank
            FROM message_fts
            JOIN cleaned_messages cm USING(message_id)
            WHERE message_fts MATCH ?
              {filters}
            ORDER BY rank
            LIMIT ?
            """,
            (match, *filter_params, limit),
        ).fetchall()
    except sqlite3.OperationalError:
        return []


def search_trigram_fts(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    speaker_role: str | None = None,
    session_ids: list[str] | None = None,
) -> list[sqlite3.Row]:
    match = build_trigram_fts_query(query)
    if not match:
        return []
    filters, filter_params = retrieval_filters("cm", speaker_role, session_ids)
    try:
        return conn.execute(
            f"""
            SELECT cm.*, bm25(message_fts_trigram) AS rank
            FROM message_fts_trigram
            JOIN cleaned_messages cm USING(message_id)
            WHERE message_fts_trigram MATCH ?
              {filters}
            ORDER BY rank
            LIMIT ?
            """,
            (match, *filter_params, limit),
        ).fetchall()
    except sqlite3.OperationalError:
        return []


def search_like(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    speaker_role: str | None = None,
    session_ids: list[str] | None = None,
) -> list[sqlite3.Row]:
    terms = build_like_terms(query)
    if not terms:
        return []
    clauses = []
    params: list[Any] = []
    for term in terms[:RETRIEVAL_LIKE_TERM_LIMIT]:
        pattern = f"%{term}%"
        clauses.append(
            "(normalized_content LIKE ? OR session_name LIKE ? OR speaker_name LIKE ?)"
        )
        params.extend([pattern, pattern, pattern])
    filters, filter_params = retrieval_filters("", speaker_role, session_ids)
    params.extend(filter_params)
    params.append(limit)
    return conn.execute(
        f"""
        SELECT *, 10.0 AS rank
        FROM cleaned_messages
        WHERE {' OR '.join(clauses)}
          {filters}
        ORDER BY create_time DESC
        LIMIT ?
        """,
        params,
    ).fetchall()


def fuse_message_rows(
    sources: list[tuple[list[sqlite3.Row], float]],
    limit: int,
    query: str = "",
) -> list[RetrievedMessage]:
    ranked: dict[str, tuple[float, int, sqlite3.Row]] = {}
    order = 0
    for rows, weight in sources:
        if weight <= 0:
            continue
        for index, row in enumerate(rows):
            order += 1
            mid = row["message_id"]
            source_score = weight * RETRIEVAL_RRF_SCALE / (RETRIEVAL_RRF_K + index + 1)
            current = ranked.get(mid)
            if current is None:
                ranked[mid] = (source_score, order, row)
            else:
                ranked[mid] = (current[0] + source_score, min(current[1], order), current[2])
    rescored: list[tuple[float, int, sqlite3.Row]] = []
    for score, first_order, row in ranked.values():
        score += metadata_boost(row, query)
        score += text_relevance_score(
            query,
            row["normalized_content"] or "",
            row["session_name"] or "",
            row["speaker_name"] or "",
        )
        rescored.append((score, first_order, row))
    ordered = sorted(
        rescored,
        key=lambda item: (item[0], int(item[2]["create_time"] or 0)),
        reverse=True,
    )
    ordered = diversify_ranked_rows(ordered, limit, "session_id")
    return rows_to_messages(ordered[:limit])


def dedupe_rows(rows: list[sqlite3.Row], limit: int, query: str = "") -> list[RetrievedMessage]:
    ranked: dict[str, tuple[float, int, sqlite3.Row]] = {}
    for index, row in enumerate(rows):
        mid = row["message_id"]
        score = (
            normalized_rank(row, index)
            + metadata_boost(row, query)
            + text_relevance_score(
                query,
                row["normalized_content"] or "",
                row["session_name"] or "",
                row["speaker_name"] or "",
            )
        )
        current = ranked.get(mid)
        if current is None or score > current[0]:
            ranked[mid] = (score, index, row)
    ordered = sorted(
        ranked.values(),
        key=lambda item: (item[0], int(item[2]["create_time"] or 0)),
        reverse=True,
    )
    ordered = diversify_ranked_rows(ordered, limit, "session_id")
    return rows_to_messages(ordered[:limit])


def rows_to_messages(ordered: list[tuple[float, int, sqlite3.Row]]) -> list[RetrievedMessage]:
    out: list[RetrievedMessage] = []
    for score, _, row in ordered:
        out.append(
            RetrievedMessage(
                message_id=row["message_id"],
                session_id=row["session_id"],
                time_text=row["formatted_time"] or timestamp_to_text(row["create_time"]),
                session_name=row["session_name"] or "",
                speaker_role=row["speaker_role"],
                speaker_name=row["speaker_name"] or "",
                content=row["normalized_content"],
                score=score,
            )
        )
    return out

