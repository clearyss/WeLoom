from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from itertools import chain
from typing import Sequence

from .config import env_int
from .utils import normalize_text, sha256_text, timestamp_to_text


TURN_MAX_GAP_SECONDS = env_int("WELOOM_TURN_MAX_GAP_SECONDS", 6 * 60 * 60, minimum=1)
TURN_PROMPT_MAX_MESSAGES = env_int("WELOOM_TURN_PROMPT_MAX_MESSAGES", 6, minimum=1)
TURN_RESPONSE_MAX_MESSAGES = env_int("WELOOM_TURN_RESPONSE_MAX_MESSAGES", 5, minimum=1)
TURN_CONTEXT_RUNS = env_int("WELOOM_TURN_CONTEXT_RUNS", 2, minimum=0)
TURN_CONTEXT_MAX_MESSAGES = env_int("WELOOM_TURN_CONTEXT_MAX_MESSAGES", 6, minimum=1)
TURN_MESSAGE_MAX_CHARS = env_int("WELOOM_TURN_MESSAGE_MAX_CHARS", 240, minimum=1)
TURN_RESPONSE_MAX_CHARS = env_int("WELOOM_TURN_RESPONSE_MAX_CHARS", 900, minimum=1)
TURN_PROMPT_PAIR_MAX_CHARS = env_int("WELOOM_TURN_PROMPT_PAIR_MAX_CHARS", 1600, minimum=1)


@dataclass
class TurnStats:
    turns: int = 0
    skipped: int = 0


def rebuild_conversation_turns(
    conn: sqlite3.Connection,
    max_gap_seconds: int = TURN_MAX_GAP_SECONDS,
) -> TurnStats:
    conn.execute("DELETE FROM turn_terms")
    conn.execute("DELETE FROM conversation_turns")
    stats = TurnStats()
    sessions = conn.execute(
        "SELECT session_id FROM cleaned_messages GROUP BY session_id"
    ).fetchall()
    for session in sessions:
        rows = conn.execute(
            """
            SELECT message_id, session_id, create_time, formatted_time,
                   speaker_role, speaker_name, session_name, normalized_content,
                   quality_score, content_kind, is_style_source
            FROM cleaned_messages
            WHERE session_id=?
              AND content_kind IN ('text', 'quote', 'voice_transcript')
            ORDER BY create_time, message_id
            """,
            (session["session_id"],),
        ).fetchall()
        session_stats = build_session_turns(conn, rows, max_gap_seconds)
        stats.turns += session_stats.turns
        stats.skipped += session_stats.skipped
    conn.commit()
    return stats


def build_session_turns(
    conn: sqlite3.Connection,
    rows: Sequence[sqlite3.Row],
    max_gap_seconds: int,
) -> TurnStats:
    stats = TurnStats()
    runs = group_runs(rows, max_gap_seconds)
    seen_hashes: set[str] = set()
    for i in range(len(runs) - 1):
        prompt_run = runs[i]
        response_run = runs[i + 1]
        if not prompt_run or not response_run:
            continue
        if prompt_run[0]["speaker_role"] != "other" or response_run[0]["speaker_role"] != "self":
            continue
        if cross_speaker_gap_seconds(prompt_run, response_run) > max_gap_seconds:
            stats.skipped += 1
            continue
        if not all(int(r["is_style_source"]) == 1 for r in response_run):
            stats.skipped += 1
            continue
        prompt_text = format_dialogue(prompt_run, include_role=False, max_messages=TURN_PROMPT_MAX_MESSAGES)
        response_text = join_contents(response_run, max_messages=TURN_RESPONSE_MAX_MESSAGES, max_chars=TURN_RESPONSE_MAX_CHARS)
        if not is_useful_pair(prompt_text, response_text):
            stats.skipped += 1
            continue
        context_rows = list(chain.from_iterable(runs[max(0, i - TURN_CONTEXT_RUNS) : i]))[-TURN_CONTEXT_MAX_MESSAGES:]
        context_text = format_dialogue(context_rows, include_role=True, max_messages=TURN_CONTEXT_MAX_MESSAGES)
        content_hash = sha256_text(
            "\n".join([prompt_run[0]["session_id"], prompt_text, response_text])
        )
        if content_hash in seen_hashes:
            stats.skipped += 1
            continue
        seen_hashes.add(content_hash)
        first_response = response_run[0]
        turn_id = sha256_text(
            "|".join(["turn-v1", first_response["message_id"], content_hash]),
            32,
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO conversation_turns(
              turn_id, session_id, create_time, formatted_time, session_name,
              prompt_text, response_text, context_text, prompt_message_ids,
              response_message_ids, quality_score, content_hash
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                turn_id,
                first_response["session_id"],
                first_response["create_time"],
                first_response["formatted_time"]
                or timestamp_to_text(first_response["create_time"]),
                first_response["session_name"] or "",
                prompt_text,
                response_text,
                context_text,
                json.dumps([r["message_id"] for r in prompt_run], ensure_ascii=False),
                json.dumps([r["message_id"] for r in response_run], ensure_ascii=False),
                score_pair(prompt_text, response_text, response_run),
                content_hash,
            ),
        )
        stats.turns += 1
    return stats


def cross_speaker_gap_seconds(
    prompt_run: Sequence[sqlite3.Row],
    response_run: Sequence[sqlite3.Row],
) -> int:
    if not prompt_run or not response_run:
        return 0
    prompt_time = int(prompt_run[-1]["create_time"] or 0)
    response_time = int(response_run[0]["create_time"] or 0)
    return max(0, response_time - prompt_time)


def group_runs(rows: Sequence[sqlite3.Row], max_gap_seconds: int) -> list[list[sqlite3.Row]]:
    runs: list[list[sqlite3.Row]] = []
    current: list[sqlite3.Row] = []
    for row in rows:
        if should_start_new_run(current, row, max_gap_seconds):
            runs.append(current)
            current = []
        current.append(row)
    if current:
        runs.append(current)
    return runs


def should_start_new_run(
    current: Sequence[sqlite3.Row],
    row: sqlite3.Row,
    max_gap_seconds: int,
) -> bool:
    if not current:
        return False
    prev = current[-1]
    if prev["speaker_role"] != row["speaker_role"]:
        return True
    gap = int(row["create_time"] or 0) - int(prev["create_time"] or 0)
    return gap > max_gap_seconds


def format_dialogue(
    rows: Sequence[sqlite3.Row],
    include_role: bool,
    max_messages: int,
) -> str:
    selected = rows[-max_messages:]
    lines: list[str] = []
    for row in selected:
        text = normalize_text(row["normalized_content"], max_chars=TURN_MESSAGE_MAX_CHARS)
        if not text:
            continue
        if include_role:
            role = "我" if row["speaker_role"] == "self" else row["speaker_name"] or "对方"
            lines.append(f"{role}: {text}")
        else:
            lines.append(text)
    return "\n".join(lines)


def join_contents(
    rows: Sequence[sqlite3.Row],
    max_messages: int,
    max_chars: int,
) -> str:
    parts = [
        normalize_text(row["normalized_content"], max_chars=TURN_MESSAGE_MAX_CHARS)
        for row in rows[:max_messages]
    ]
    return normalize_text("\n".join(part for part in parts if part), max_chars=max_chars)


def is_useful_pair(prompt_text: str, response_text: str) -> bool:
    prompt_text = normalize_text(prompt_text)
    response_text = normalize_text(response_text)
    if len(prompt_text) < 1 or len(response_text) < 1:
        return False
    if len(prompt_text) > TURN_PROMPT_PAIR_MAX_CHARS or len(response_text) > TURN_RESPONSE_MAX_CHARS:
        return False
    if response_text.startswith("[") and len(response_text) < 8:
        return False
    return True


def score_pair(
    prompt_text: str,
    response_text: str,
    response_rows: Sequence[sqlite3.Row],
) -> float:
    avg_quality = sum(float(r["quality_score"]) for r in response_rows) / len(response_rows)
    score = 0.35 + avg_quality * 0.45
    if 1 <= len(response_text) <= 160:
        score += 0.15
    if "\n" in response_text:
        score += 0.05
    if len(prompt_text) > 12:
        score += 0.05
    return round(max(0.1, min(1.0, score)), 3)
