from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from .config import env_int
from .query_expansion import expand_search_queries
from .ranking import analyze_query, text_relevance_score
from .retrieval_common import (
    RETRIEVAL_EXPANDED_QUERY_LIMIT,
    RETRIEVAL_EXPANSION_DECAY,
    RETRIEVAL_FTS_SOURCE_WEIGHT,
    RETRIEVAL_LIKE_SOURCE_WEIGHT,
    RETRIEVAL_LIKE_TERM_LIMIT,
    RETRIEVAL_QUERY_MAX_CHARS,
    RETRIEVAL_REPLY_LIMIT,
    RETRIEVAL_RRF_K,
    RETRIEVAL_RRF_SCALE,
    RETRIEVAL_TERM_LIMIT,
    RETRIEVAL_TERM_SOURCE_WEIGHT,
    RETRIEVAL_TRIGRAM_SOURCE_WEIGHT,
    RETRIEVAL_TURN_LATEST_MIN_QUALITY,
    RETRIEVAL_TURN_SEARCH_MIN_QUALITY,
    build_fts_query,
    build_like_terms,
    build_trigram_fts_query,
    diversify_ranked_rows,
    has_table,
    metadata_boost,
    normalized_rank,
    query_terms,
    turn_filters,
)
from .utils import normalize_text, timestamp_to_text


@dataclass
class ReplyExample:
    turn_id: str
    time_text: str
    session_name: str
    prompt_text: str
    response_text: str
    context_text: str
    score: float

    def as_prompt_block(self, max_chars: int = env_int("WELOOM_RETRIEVAL_REPLY_PROMPT_CHARS", 220, minimum=1)) -> str:
        prompt = normalize_text(self.prompt_text, max_chars=max_chars)
        response = normalize_text(self.response_text, max_chars=max_chars)
        return f"- 场景：{prompt}\n  星渊清梦：{response}"


def search_reply_examples(
    conn: sqlite3.Connection,
    query: str,
    limit: int = RETRIEVAL_REPLY_LIMIT,
    session_ids: list[str] | None = None,
) -> list[ReplyExample]:
    query = normalize_text(query, max_chars=RETRIEVAL_QUERY_MAX_CHARS)
    if not query:
        return latest_reply_examples(conn, limit, session_ids)
    intent = analyze_query(query)
    if intent.is_style_query:
        return latest_reply_examples(conn, limit, session_ids)
    sources: list[tuple[list[sqlite3.Row], float]] = []
    for query_index, expanded in enumerate(expand_search_queries(query, limit=RETRIEVAL_EXPANDED_QUERY_LIMIT)):
        decay = RETRIEVAL_EXPANSION_DECAY ** query_index
        if has_table(conn, "turn_terms"):
            sources.append((search_turn_terms(conn, expanded, limit, session_ids), RETRIEVAL_TERM_SOURCE_WEIGHT * decay))
        if has_table(conn, "turn_fts"):
            sources.append((search_turn_fts(conn, expanded, limit, session_ids), RETRIEVAL_FTS_SOURCE_WEIGHT * decay))
        if has_table(conn, "turn_fts_trigram"):
            sources.append((search_turn_trigram_fts(conn, expanded, limit, session_ids), RETRIEVAL_TRIGRAM_SOURCE_WEIGHT * decay))
        sources.append((search_turn_like(conn, expanded, limit * 2, session_ids), RETRIEVAL_LIKE_SOURCE_WEIGHT * decay))
    return fuse_turn_rows(sources, limit, query)


def latest_reply_examples(
    conn: sqlite3.Connection,
    limit: int,
    session_ids: list[str] | None = None,
) -> list[ReplyExample]:
    if not has_table(conn, "conversation_turns"):
        return []
    filters, filter_params = turn_filters(session_ids)
    fetch_limit = limit if session_ids else limit * 4
    rows = conn.execute(
        f"""
        SELECT *, 0.0 AS rank
        FROM conversation_turns
        WHERE quality_score >= ?
          {filters}
        ORDER BY create_time DESC
        LIMIT ?
        """,
        (RETRIEVAL_TURN_LATEST_MIN_QUALITY, *filter_params, fetch_limit),
    ).fetchall()
    return dedupe_turn_rows(rows, limit)


def search_turn_terms(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    session_ids: list[str] | None = None,
) -> list[sqlite3.Row]:
    terms = query_terms(query, limit=RETRIEVAL_TERM_LIMIT)
    if not terms:
        return []
    placeholders = ",".join("?" for _ in terms)
    filters, filter_params = turn_filters(session_ids, "ct")
    try:
        return conn.execute(
            f"""
            SELECT ct.*, SUM(tt.weight) AS rank
            FROM turn_terms tt
            JOIN conversation_turns ct ON ct.turn_id = tt.turn_id
            WHERE tt.term IN ({placeholders})
              AND ct.quality_score >= ?
              {filters}
            GROUP BY ct.turn_id
            ORDER BY SUM(tt.weight) DESC, ct.quality_score DESC, ct.create_time DESC
            LIMIT ?
            """,
            [*terms, RETRIEVAL_TURN_SEARCH_MIN_QUALITY, *filter_params, limit],
        ).fetchall()
    except sqlite3.OperationalError:
        return []


def search_turn_fts(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    session_ids: list[str] | None = None,
) -> list[sqlite3.Row]:
    match = build_fts_query(query)
    if not match:
        return []
    filters, filter_params = turn_filters(session_ids, "ct")
    try:
        return conn.execute(
            f"""
            SELECT ct.*, bm25(turn_fts) AS rank
            FROM turn_fts
            JOIN conversation_turns ct USING(turn_id)
            WHERE turn_fts MATCH ?
              AND ct.quality_score >= ?
              {filters}
            ORDER BY rank, ct.quality_score DESC, ct.create_time DESC
            LIMIT ?
            """,
            (match, RETRIEVAL_TURN_SEARCH_MIN_QUALITY, *filter_params, limit),
        ).fetchall()
    except sqlite3.OperationalError:
        return []


def search_turn_trigram_fts(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    session_ids: list[str] | None = None,
) -> list[sqlite3.Row]:
    match = build_trigram_fts_query(query)
    if not match:
        return []
    filters, filter_params = turn_filters(session_ids, "ct")
    try:
        return conn.execute(
            f"""
            SELECT ct.*, bm25(turn_fts_trigram) AS rank
            FROM turn_fts_trigram
            JOIN conversation_turns ct USING(turn_id)
            WHERE turn_fts_trigram MATCH ?
              AND ct.quality_score >= ?
              {filters}
            ORDER BY rank, ct.quality_score DESC, ct.create_time DESC
            LIMIT ?
            """,
            (match, RETRIEVAL_TURN_SEARCH_MIN_QUALITY, *filter_params, limit),
        ).fetchall()
    except sqlite3.OperationalError:
        return []


def search_turn_like(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    session_ids: list[str] | None = None,
) -> list[sqlite3.Row]:
    if not has_table(conn, "conversation_turns"):
        return []
    terms = build_like_terms(query)
    if not terms:
        return []
    clauses = []
    params: list[str | float | int] = []
    for term in terms[:RETRIEVAL_LIKE_TERM_LIMIT]:
        pattern = f"%{term}%"
        clauses.append("(prompt_text LIKE ? OR response_text LIKE ? OR session_name LIKE ?)")
        params.extend([pattern, pattern, pattern])
    filters, filter_params = turn_filters(session_ids)
    sql_params = [*params, RETRIEVAL_TURN_SEARCH_MIN_QUALITY, *filter_params, limit]
    return conn.execute(
        f"""
        SELECT *, 1.0 AS rank
        FROM conversation_turns
        WHERE {' OR '.join(clauses)}
          AND quality_score >= ?
          {filters}
        ORDER BY quality_score DESC, create_time DESC
        LIMIT ?
        """,
        sql_params,
    ).fetchall()


def fuse_turn_rows(
    sources: list[tuple[list[sqlite3.Row], float]],
    limit: int,
    query: str = "",
) -> list[ReplyExample]:
    ranked: dict[str, tuple[float, int, sqlite3.Row]] = {}
    order = 0
    for rows, weight in sources:
        if weight <= 0:
            continue
        for index, row in enumerate(rows):
            order += 1
            turn_id = row["turn_id"]
            source_score = weight * RETRIEVAL_RRF_SCALE / (RETRIEVAL_RRF_K + index + 1)
            current = ranked.get(turn_id)
            if current is None:
                ranked[turn_id] = (source_score, order, row)
            else:
                ranked[turn_id] = (current[0] + source_score, min(current[1], order), current[2])
    rescored: list[tuple[float, int, sqlite3.Row]] = []
    for score, first_order, row in ranked.values():
        score += float(row["quality_score"] or 0)
        score += metadata_boost(row, query)
        score += text_relevance_score(
            query,
            row["prompt_text"] or "",
            row["response_text"] or "",
            row["context_text"] or "",
            row["session_name"] or "",
        )
        rescored.append((score, first_order, row))
    ordered = sorted(
        rescored,
        key=lambda item: (item[0], int(item[2]["create_time"] or 0)),
        reverse=True,
    )
    ordered = diversify_ranked_rows(ordered, limit, "session_id")
    return rows_to_examples(ordered[:limit])


def dedupe_turn_rows(rows: list[sqlite3.Row], limit: int, query: str = "") -> list[ReplyExample]:
    ranked: dict[str, tuple[float, int, sqlite3.Row]] = {}
    for index, row in enumerate(rows):
        turn_id = row["turn_id"]
        score = (
            normalized_rank(row, index)
            + float(row["quality_score"] or 0)
            + metadata_boost(row, query)
            + text_relevance_score(
                query,
                row["prompt_text"] or "",
                row["response_text"] or "",
                row["context_text"] or "",
                row["session_name"] or "",
            )
        )
        current = ranked.get(turn_id)
        if current is None or score > current[0]:
            ranked[turn_id] = (score, index, row)
    ordered = sorted(
        ranked.values(),
        key=lambda item: (item[0], int(item[2]["create_time"] or 0)),
        reverse=True,
    )
    ordered = diversify_ranked_rows(ordered, limit, "session_id")
    return rows_to_examples(ordered[:limit])


def rows_to_examples(ordered: list[tuple[float, int, sqlite3.Row]]) -> list[ReplyExample]:
    out: list[ReplyExample] = []
    for score, _, row in ordered:
        out.append(
            ReplyExample(
                turn_id=row["turn_id"],
                time_text=row["formatted_time"] or timestamp_to_text(row["create_time"]),
                session_name=row["session_name"] or "",
                prompt_text=row["prompt_text"],
                response_text=row["response_text"],
                context_text=row["context_text"] or "",
                score=score,
            )
        )
    return out
