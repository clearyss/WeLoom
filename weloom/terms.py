from __future__ import annotations

import re
import sqlite3
import math
from collections import Counter
from typing import Iterable

from .config import env_bool, env_float, env_int
from .utils import normalize_text


LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+\-.]{1,}|[0-9]{2,}")
CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
STOP_TERMS = {
    "这个",
    "那个",
    "就是",
    "不是",
    "什么",
    "是谁",
    "是啥",
    "关系",
    "好友",
    "朋友",
    "联系人",
    "聊天",
    "记录",
    "怎么",
    "可以",
    "一个",
    "现在",
    "以前",
    "之前",
    "最近",
    "当时",
    "说过",
    "聊过",
    "问过",
    "记得",
    "知道",
    "有没有",
    "是不是",
    "还是",
    "然后",
}
BATCH_SIZE = env_int("WELOOM_TERMS_BATCH_SIZE", 50000, minimum=1)
TERMS_EXTRACT_LIMIT = env_int("WELOOM_TERMS_EXTRACT_LIMIT", 40, minimum=1)
TERMS_MERGE_LIMIT = env_int("WELOOM_TERMS_MERGE_LIMIT", 40, minimum=1)
TERMS_MESSAGE_LIMIT = env_int("WELOOM_TERMS_MESSAGE_LIMIT", 32, minimum=1)
TERMS_TURN_LIMIT = env_int("WELOOM_TERMS_TURN_LIMIT", 48, minimum=1)
TERMS_TEXT_MAX_CHARS = env_int("WELOOM_TERMS_TEXT_MAX_CHARS", 3000, minimum=1)
TERMS_USE_IDF = env_bool("WELOOM_TERMS_USE_IDF", True)
TERMS_IDF_FLOOR = env_float("WELOOM_TERMS_IDF_FLOOR", 0.2, minimum=0.0)


def extract_terms(text: str, limit: int = TERMS_EXTRACT_LIMIT) -> dict[str, float]:
    text = normalize_text(text, max_chars=TERMS_TEXT_MAX_CHARS).lower()
    counter: Counter[str] = Counter()
    for token in LATIN_RE.findall(text):
        if len(token) >= 2:
            counter[token] += 2
    for seq in CJK_RE.findall(text):
        add_cjk_grams(counter, seq)
    for term in list(counter):
        if term in STOP_TERMS:
            del counter[term]
    if not counter:
        return {}
    return {
        term: float(count)
        for term, count in counter.most_common(limit)
        if len(term) >= 2
    }


def add_cjk_grams(counter: Counter[str], seq: str) -> None:
    if len(seq) <= 6:
        counter[seq] += 3
    for size, weight in ((2, 1), (3, 2)):
        if len(seq) < size:
            continue
        for i in range(len(seq) - size + 1):
            gram = seq[i : i + size]
            if len(set(gram)) == 1:
                continue
            counter[gram] += weight


def merge_terms(parts: Iterable[tuple[str, float]], limit: int = TERMS_MERGE_LIMIT) -> dict[str, float]:
    merged: dict[str, float] = {}
    for text, weight in parts:
        for term, score in extract_terms(text).items():
            merged[term] = max(merged.get(term, 0.0), score * weight)
    return dict(sorted(merged.items(), key=lambda item: item[1], reverse=True)[:limit])


def rebuild_message_terms(conn: sqlite3.Connection) -> int:
    conn.execute("DELETE FROM message_terms")
    rows = conn.execute(
        """
        SELECT message_id, normalized_content, session_name, speaker_name
        FROM cleaned_messages
        WHERE content_kind IN ('text', 'quote', 'voice_transcript')
        """
    ).fetchall()
    prepared = []
    doc_frequency: Counter[str] = Counter()
    for row in rows:
        terms = merge_terms(
            [
                (row["normalized_content"] or "", 1.0),
                (row["session_name"] or "", 0.35),
                (row["speaker_name"] or "", 0.25),
            ],
            limit=TERMS_MESSAGE_LIMIT,
        )
        prepared.append((row["message_id"], terms))
        doc_frequency.update(terms.keys())
    total_docs = len(prepared)
    batch: list[tuple[str, str, float]] = []
    total = 0
    for message_id, terms in prepared:
        batch.extend(
            (message_id, term, index_weight(weight, doc_frequency[term], total_docs))
            for term, weight in terms.items()
        )
        if len(batch) >= BATCH_SIZE:
            total += insert_message_terms(conn, batch)
            batch.clear()
    total += insert_message_terms(conn, batch)
    return total


def rebuild_turn_terms(conn: sqlite3.Connection) -> int:
    conn.execute("DELETE FROM turn_terms")
    rows = conn.execute(
        """
        SELECT turn_id, prompt_text, response_text, context_text, session_name
        FROM conversation_turns
        """
    ).fetchall()
    prepared = []
    doc_frequency: Counter[str] = Counter()
    for row in rows:
        terms = merge_terms(
            [
                (row["prompt_text"] or "", 1.0),
                (row["response_text"] or "", 0.75),
                (row["context_text"] or "", 0.35),
                (row["session_name"] or "", 0.25),
            ],
            limit=TERMS_TURN_LIMIT,
        )
        prepared.append((row["turn_id"], terms))
        doc_frequency.update(terms.keys())
    total_docs = len(prepared)
    batch: list[tuple[str, str, float]] = []
    total = 0
    for turn_id, terms in prepared:
        batch.extend(
            (turn_id, term, index_weight(weight, doc_frequency[term], total_docs))
            for term, weight in terms.items()
        )
        if len(batch) >= BATCH_SIZE:
            total += insert_turn_terms(conn, batch)
            batch.clear()
    total += insert_turn_terms(conn, batch)
    return total


def index_weight(weight: float, document_frequency: int, total_documents: int) -> float:
    if not TERMS_USE_IDF or total_documents <= 0:
        return float(weight)
    idf = math.log((1 + total_documents) / (1 + max(1, document_frequency))) + 1.0
    return round(float(weight) * max(TERMS_IDF_FLOOR, idf), 6)


def insert_message_terms(
    conn: sqlite3.Connection,
    batch: list[tuple[str, str, float]],
) -> int:
    if not batch:
        return 0
    conn.executemany(
        "INSERT OR REPLACE INTO message_terms(message_id, term, weight) VALUES(?,?,?)",
        batch,
    )
    return len(batch)


def insert_turn_terms(
    conn: sqlite3.Connection,
    batch: list[tuple[str, str, float]],
) -> int:
    if not batch:
        return 0
    conn.executemany(
        "INSERT OR REPLACE INTO turn_terms(turn_id, term, weight) VALUES(?,?,?)",
        batch,
    )
    return len(batch)
