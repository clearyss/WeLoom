from __future__ import annotations

import sqlite3
from typing import TypeVar

from .config import env_int
from .utils import normalize_text

T = TypeVar("T")
RETRIEVAL_CONTEXT_WINDOW = env_int("WELOOM_RETRIEVAL_CONTEXT_WINDOW", 2, minimum=0)
RETRIEVAL_CONTEXT_ITEM_MAX_CHARS = env_int("WELOOM_RETRIEVAL_CONTEXT_ITEM_MAX_CHARS", 60, minimum=1)

def attach_neighbor_context(
    conn: sqlite3.Connection,
    items: list[T],
    window: int = RETRIEVAL_CONTEXT_WINDOW,
) -> list[T]:
    for item in items:
        if hasattr(item, "message_id") and hasattr(item, "session_id"):
            setattr(item, "neighbor_context", message_window(conn, item, window))
    return items


def message_window(
    conn: sqlite3.Connection,
    item: object,
    window: int = RETRIEVAL_CONTEXT_WINDOW,
) -> str:
    try:
        message_id = str(getattr(item, "message_id"))
        session_id = str(getattr(item, "session_id"))
        content = str(getattr(item, "content"))
        center = conn.execute(
            "SELECT create_time FROM cleaned_messages WHERE message_id=?",
            (message_id,),
        ).fetchone()
        if not center:
            return ""
        create_time = int(center["create_time"] or 0)
        before = conn.execute(
            """
            SELECT speaker_role, speaker_name, normalized_content, create_time
            FROM cleaned_messages
            WHERE session_id=?
              AND content_kind IN ('text', 'quote', 'voice_transcript')
              AND create_time<?
            ORDER BY create_time DESC, message_id DESC
            LIMIT ?
            """,
            (session_id, create_time, window),
        ).fetchall()
        current = conn.execute(
            """
            SELECT speaker_role, speaker_name, normalized_content, create_time
            FROM cleaned_messages
            WHERE message_id=?
            """,
            (message_id,),
        ).fetchall()
        after = conn.execute(
            """
            SELECT speaker_role, speaker_name, normalized_content, create_time
            FROM cleaned_messages
            WHERE session_id=?
              AND content_kind IN ('text', 'quote', 'voice_transcript')
              AND create_time>?
            ORDER BY create_time, message_id
            LIMIT ?
            """,
            (session_id, create_time, window),
        ).fetchall()
        around = list(reversed(before)) + list(current) + list(after)
    except sqlite3.Error:
        return ""
    lines: list[str] = []
    for row in around:
        text = normalize_text(row["normalized_content"], max_chars=RETRIEVAL_CONTEXT_ITEM_MAX_CHARS)
        if not text:
            continue
        role = "我" if row["speaker_role"] == "self" else row["speaker_name"] or "对方"
        lines.append(f"{role}: {text}")
    joined = " / ".join(lines)
    if len(lines) <= 1 or content not in joined:
        return ""
    return joined
