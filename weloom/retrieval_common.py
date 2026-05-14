from __future__ import annotations

import re
import sqlite3
from typing import Any

from .config import env_float, env_int
from .query_expansion import low_value_term
from .terms import extract_terms
from .utils import normalize_text


TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]+", re.U)
QUERY_NOISE_RE = re.compile(r"(是谁|是啥|为什么|什么关系|什么|关系|好友|朋友|联系人|会话|平台|聊天|记录|知道|提到|关于|吗|呢|呀|？|\?)")
RETRIEVAL_MESSAGE_LIMIT = env_int("WELOOM_RETRIEVAL_MESSAGE_LIMIT", 12, minimum=1)
RETRIEVAL_REPLY_LIMIT = env_int("WELOOM_RETRIEVAL_REPLY_LIMIT", 8, minimum=1)
RETRIEVAL_EXPANDED_QUERY_LIMIT = env_int("WELOOM_RETRIEVAL_EXPANDED_QUERY_LIMIT", 4, minimum=1)
RETRIEVAL_TERM_LIMIT = env_int("WELOOM_RETRIEVAL_TERM_LIMIT", 16, minimum=1)
RETRIEVAL_FTS_TOKEN_LIMIT = env_int("WELOOM_RETRIEVAL_FTS_TOKEN_LIMIT", 8, minimum=1)
RETRIEVAL_LIKE_TERM_LIMIT = env_int("WELOOM_RETRIEVAL_LIKE_TERM_LIMIT", 5, minimum=1)
RETRIEVAL_TURN_LATEST_MIN_QUALITY = env_float("WELOOM_RETRIEVAL_TURN_LATEST_MIN_QUALITY", 0.45, minimum=0.0, maximum=1.0)
RETRIEVAL_TURN_SEARCH_MIN_QUALITY = env_float("WELOOM_RETRIEVAL_TURN_SEARCH_MIN_QUALITY", 0.35, minimum=0.0, maximum=1.0)
RETRIEVAL_QUERY_MAX_CHARS = env_int("WELOOM_RETRIEVAL_QUERY_MAX_CHARS", 300, minimum=1)
RETRIEVAL_QUERY_FOCUS_MAX_CHARS = env_int("WELOOM_RETRIEVAL_QUERY_FOCUS_MAX_CHARS", 120, minimum=1)
RETRIEVAL_SAFE_SESSION_MAX = env_int("WELOOM_RETRIEVAL_SAFE_SESSION_MAX", 8, minimum=1)
RETRIEVAL_SAFE_SESSION_CHARS = env_int("WELOOM_RETRIEVAL_SAFE_SESSION_CHARS", 120, minimum=1)
RETRIEVAL_RRF_K = env_int("WELOOM_RETRIEVAL_RRF_K", 60, minimum=1)
RETRIEVAL_RRF_SCALE = env_float("WELOOM_RETRIEVAL_RRF_SCALE", 1000.0, minimum=1.0)
RETRIEVAL_EXPANSION_DECAY = env_float("WELOOM_RETRIEVAL_EXPANSION_DECAY", 0.85, minimum=0.1, maximum=1.0)
RETRIEVAL_TERM_SOURCE_WEIGHT = env_float("WELOOM_RETRIEVAL_TERM_SOURCE_WEIGHT", 1.15, minimum=0.0)
RETRIEVAL_FTS_SOURCE_WEIGHT = env_float("WELOOM_RETRIEVAL_FTS_SOURCE_WEIGHT", 1.0, minimum=0.0)
RETRIEVAL_TRIGRAM_SOURCE_WEIGHT = env_float("WELOOM_RETRIEVAL_TRIGRAM_SOURCE_WEIGHT", 0.95, minimum=0.0)
RETRIEVAL_LIKE_SOURCE_WEIGHT = env_float("WELOOM_RETRIEVAL_LIKE_SOURCE_WEIGHT", 0.55, minimum=0.0)


def build_fts_query(query: str) -> str:
    focus = strip_query_noise(query)
    tokens = query_terms(focus or query, limit=10) or TOKEN_RE.findall(focus or query)
    tokens = [t for t in tokens if len(t.strip()) > 0]
    if not tokens:
        return ""
    return " OR ".join(f'"{t.replace(chr(34), chr(34) + chr(34))}"' for t in tokens[:RETRIEVAL_FTS_TOKEN_LIMIT])


def build_trigram_fts_query(query: str) -> str:
    focus = strip_query_noise(query)
    tokens = query_terms(focus or query, limit=12) or TOKEN_RE.findall(focus or query)
    if focus and len(focus) >= 3:
        tokens.insert(0, focus)
    safe_tokens: list[str] = []
    for token in tokens:
        token = token.strip()
        if len(token) < 3 or token in safe_tokens:
            continue
        safe_tokens.append(token)
        if len(safe_tokens) >= RETRIEVAL_FTS_TOKEN_LIMIT:
            break
    return " OR ".join(f'"{t.replace(chr(34), chr(34) + chr(34))}"' for t in safe_tokens)


def build_like_terms(query: str) -> list[str]:
    focus = strip_query_noise(query)
    tokens = TOKEN_RE.findall(focus or query)
    for value in [query, focus]:
        if value and value not in tokens:
            tokens.insert(0, value)
    unique: list[str] = []
    for token in tokens:
        token = token.strip()
        if token and token not in unique:
            unique.append(token)
    return unique


def query_terms(query: str, limit: int = RETRIEVAL_TERM_LIMIT) -> list[str]:
    weighted: dict[str, float] = {}
    for term, score in extract_terms(query, limit=limit).items():
        weighted[term] = max(weighted.get(term, 0.0), score)
    focus = strip_query_noise(query)
    if focus and focus != query:
        for term, score in extract_terms(focus, limit=limit).items():
            weighted[term] = max(weighted.get(term, 0.0), score * 2.0)
    return [
        term
        for term, _ in sorted(weighted.items(), key=lambda item: item[1], reverse=True)
        if not low_value_term(term)
    ][:limit]


def strip_query_noise(query: str) -> str:
    text = QUERY_NOISE_RE.sub("", normalize_text(query, max_chars=RETRIEVAL_QUERY_MAX_CHARS))
    text = re.sub(r"[\s，。,.!！:：；;\"'“”‘’（）()\[\]【】/\\_-]+", "", text)
    return normalize_text(text, max_chars=RETRIEVAL_QUERY_FOCUS_MAX_CHARS)


def diversify_ranked_rows(
    ordered: list[tuple[float, int, sqlite3.Row]],
    limit: int,
    field: str,
) -> list[tuple[float, int, sqlite3.Row]]:
    if limit <= 3:
        return ordered
    groups = {
        str(item[2][field] or "")
        for item in ordered
        if field in item[2].keys() and str(item[2][field] or "")
    }
    if len(groups) <= 1:
        return ordered
    cap = max(2, limit // 3)
    counts: dict[str, int] = {}
    selected: list[tuple[float, int, sqlite3.Row]] = []
    overflow: list[tuple[float, int, sqlite3.Row]] = []
    for item in ordered:
        row = item[2]
        key = str(row[field] or "") if field in row.keys() else ""
        if counts.get(key, 0) < cap:
            selected.append(item)
            counts[key] = counts.get(key, 0) + 1
        else:
            overflow.append(item)
        if len(selected) >= limit:
            return selected
    for item in overflow:
        if len(selected) >= limit:
            break
        selected.append(item)
    return selected


def normalized_rank(row: sqlite3.Row, index: int) -> float:
    rank = row["rank"] if "rank" in row.keys() else 1.0
    try:
        value = float(rank)
    except (TypeError, ValueError):
        value = 1.0
    if value < 0:
        value = 30.0 / (1.0 + abs(value))
    return max(0.1, value) + max(0.0, 5.0 - index * 0.03)


def metadata_boost(row: sqlite3.Row, query: str) -> float:
    focus = strip_query_noise(query)
    if not focus:
        return 0.0
    boost = 0.0
    for key in ("session_name", "speaker_name"):
        if key not in row.keys():
            continue
        value = strip_query_noise(str(row[key] or ""))
        if not value:
            continue
        if value == focus:
            boost += 60.0
        elif value in focus or focus in value:
            boost += 25.0 + min(len(value), 20)
    return boost


def has_table(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def retrieval_filters(
    alias: str,
    speaker_role: str | None,
    session_ids: list[str] | None,
) -> tuple[str, list[Any]]:
    prefix = f"{alias}." if alias else ""
    clauses: list[str] = []
    params: list[Any] = []
    if speaker_role in {"self", "other"}:
        clauses.append(f"{prefix}speaker_role=?")
        params.append(speaker_role)
    safe_sessions = safe_session_ids(session_ids)
    if safe_sessions:
        placeholders = ",".join("?" for _ in safe_sessions)
        clauses.append(f"{prefix}session_id IN ({placeholders})")
        params.extend(safe_sessions)
    if not clauses:
        return "", []
    return " AND " + " AND ".join(clauses), params


def turn_filters(
    session_ids: list[str] | None,
    alias: str = "",
) -> tuple[str, list[Any]]:
    safe_sessions = safe_session_ids(session_ids)
    if not safe_sessions:
        return "", []
    prefix = f"{alias}." if alias else ""
    placeholders = ",".join("?" for _ in safe_sessions)
    return f" AND {prefix}session_id IN ({placeholders})", list(safe_sessions)


def safe_session_ids(values: list[str] | None) -> list[str]:
    if not values:
        return []
    out: list[str] = []
    for value in values[:RETRIEVAL_SAFE_SESSION_MAX]:
        text = normalize_text(value, max_chars=RETRIEVAL_SAFE_SESSION_CHARS)
        if text and text not in out:
            out.append(text)
    return out
