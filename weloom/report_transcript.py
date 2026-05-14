from __future__ import annotations

import sqlite3
from typing import Any

from .config import env_int
from .utils import normalize_text, timestamp_to_text


TRANSCRIPT_TEXT_MAX_CHARS = env_int("WELOOM_TRANSCRIPT_TEXT_MAX_CHARS", 1200, minimum=1)
TRANSCRIPT_QUOTE_MAX_CHARS = env_int("WELOOM_TRANSCRIPT_QUOTE_MAX_CHARS", 240, minimum=1)
TRANSCRIPT_VOICE_MAX_CHARS = env_int("WELOOM_TRANSCRIPT_VOICE_MAX_CHARS", 600, minimum=1)
TRANSCRIPT_LINK_TITLE_MAX_CHARS = env_int("WELOOM_TRANSCRIPT_LINK_TITLE_MAX_CHARS", 120, minimum=1)
TRANSCRIPT_LINK_DESC_MAX_CHARS = env_int("WELOOM_TRANSCRIPT_LINK_DESC_MAX_CHARS", 160, minimum=1)
TRANSCRIPT_LINK_MAX_CHARS = env_int("WELOOM_TRANSCRIPT_LINK_MAX_CHARS", 320, minimum=1)
TRANSCRIPT_CAPTION_MAX_CHARS = env_int("WELOOM_TRANSCRIPT_CAPTION_MAX_CHARS", 60, minimum=1)
TRANSCRIPT_NONTEXT_EXTRA_CHARS = env_int("WELOOM_TRANSCRIPT_NONTEXT_EXTRA_CHARS", 40, minimum=0)
TRANSCRIPT_SENDER_NAME_MAX_CHARS = env_int("WELOOM_TRANSCRIPT_SENDER_NAME_MAX_CHARS", 40, minimum=1)


def load_session_messages(conn: sqlite3.Connection, session_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT m.*, s.display_name AS session_name
        FROM messages m
        JOIN sessions s ON s.session_id=m.session_id
        WHERE m.session_id=?
        ORDER BY m.create_time, m.local_id, m.message_id
        """,
        (session_id,),
    ).fetchall()


def build_transcript_chunks(
    rows: list[sqlite3.Row],
    owner_name: str,
    target_chars: int,
    nontext_cap: int,
) -> list[dict[str, Any]]:
    chunks: list[list[str]] = []
    current: list[str] = []
    current_chars = 0
    current_day = ""
    start_seq = 1
    ranges: list[tuple[int, int, str, str]] = []
    for index, row in enumerate(rows, start=1):
        line_day = day_text(row)
        additions = []
        if line_day != current_day:
            additions.append(f"## {line_day}")
        additions.append(format_transcript_line(index, row, owner_name, nontext_cap))
        addition_text = "\n".join(additions)
        if current and current_chars + len(addition_text) + 1 > target_chars:
            chunks.append(current)
            ranges.append((start_seq, index - 1, time_text(rows[start_seq - 1]), time_text(rows[index - 2])))
            current = []
            current_chars = 0
            current_day = ""
            start_seq = index
            additions = [f"## {line_day}", format_transcript_line(index, row, owner_name, nontext_cap)]
            addition_text = "\n".join(additions)
        current.extend(additions)
        current_chars += len(addition_text) + 1
        current_day = line_day
    if current:
        chunks.append(current)
        ranges.append((start_seq, len(rows), time_text(rows[start_seq - 1]), time_text(rows[-1])))
    return [
        {
            "chunk_id": f"chunk_{index:03d}",
            "index": index,
            "start_seq": start,
            "end_seq": end,
            "start_time": start_time,
            "end_time": end_time,
            "message_count": end - start + 1,
            "transcript_chars": len("\n".join(lines)),
            "transcript": "\n".join(lines),
        }
        for index, (lines, (start, end, start_time, end_time)) in enumerate(zip(chunks, ranges), start=1)
    ]


def format_transcript_line(index: int, row: sqlite3.Row, owner_name: str, nontext_cap: int) -> str:
    return f"{index}\t{clock_text(row)}\t{sender_label(row, owner_name)}\t{message_body(row, nontext_cap)}"


def sender_label(row: sqlite3.Row, owner_name: str) -> str:
    if row["msg_type"] == "系统消息":
        return "系统"
    if int(row["is_self"] or 0):
        return f"我方({owner_name})"
    name = normalize_text(row["sender_display_name"] or row["session_name"] or "对方", max_chars=TRANSCRIPT_SENDER_NAME_MAX_CHARS)
    return f"对方({name})"


def message_body(row: sqlite3.Row, nontext_cap: int) -> str:
    msg_type = row["msg_type"] or "未知消息"
    content = normalize_text(row["content"])
    if msg_type in {"文本消息", "引用消息"}:
        text = normalize_text(content, max_chars=TRANSCRIPT_TEXT_MAX_CHARS)
        quote = normalize_text(row["quoted_content"], max_chars=TRANSCRIPT_QUOTE_MAX_CHARS)
        if msg_type == "引用消息":
            text = f"[引用消息] {text}"
        if quote:
            text = f"{text} [引用：{quote}]"
        return text or f"[{msg_type}]"
    if msg_type == "语音消息":
        if content.startswith("[语音转文字]"):
            return normalize_text(content, max_chars=TRANSCRIPT_VOICE_MAX_CHARS)
        return "[语音消息]"
    if row["link_title"] or row["app_msg_desc"]:
        title = normalize_text(row["link_title"], max_chars=TRANSCRIPT_LINK_TITLE_MAX_CHARS)
        desc = normalize_text(row["app_msg_desc"], max_chars=TRANSCRIPT_LINK_DESC_MAX_CHARS)
        return normalize_text(f"[链接] {title} {desc}", max_chars=TRANSCRIPT_LINK_MAX_CHARS)
    caption = normalize_text(row["emoji_caption"], max_chars=TRANSCRIPT_CAPTION_MAX_CHARS)
    short = "" if content.startswith("<") else normalize_text(content, max_chars=nontext_cap)
    suffix = caption or short
    return normalize_text(f"[{msg_type}] {suffix}", max_chars=nontext_cap + TRANSCRIPT_NONTEXT_EXTRA_CHARS)


def day_text(row: sqlite3.Row) -> str:
    text = time_text(row)
    return text[:10] if len(text) >= 10 else "未知日期"


def clock_text(row: sqlite3.Row) -> str:
    text = time_text(row)
    if " " in text:
        return text.split(" ", 1)[1]
    if "T" in text:
        return text.split("T", 1)[1][:8]
    return text


def time_text(row: sqlite3.Row) -> str:
    formatted = normalize_text(row["formatted_time"])
    if formatted:
        return formatted
    return timestamp_to_text(row["create_time"])
