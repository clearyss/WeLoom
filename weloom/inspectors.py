from __future__ import annotations

import sqlite3
from typing import Any


def inspect_database(conn: sqlite3.Connection) -> dict[str, Any]:
    out: dict[str, Any] = {}
    out["sessions"] = scalar(conn, "SELECT COUNT(*) FROM sessions")
    out["messages"] = scalar(conn, "SELECT COUNT(*) FROM messages")
    out["cleaned_messages"] = scalar(conn, "SELECT COUNT(*) FROM cleaned_messages")
    out["self_raw_messages"] = scalar(conn, "SELECT COUNT(*) FROM messages WHERE is_self=1")
    out["self_cleaned_messages"] = scalar(
        conn, "SELECT COUNT(*) FROM cleaned_messages WHERE speaker_role='self'"
    )
    out["style_source_messages"] = scalar(
        conn, "SELECT COUNT(*) FROM cleaned_messages WHERE is_style_source=1"
    )
    out["self_style_source_messages"] = scalar(
        conn,
        "SELECT COUNT(*) FROM cleaned_messages WHERE speaker_role='self' AND is_style_source=1",
    )
    out["conversation_turns"] = scalar(conn, "SELECT COUNT(*) FROM conversation_turns")
    out["message_terms"] = scalar(conn, "SELECT COUNT(*) FROM message_terms")
    out["turn_terms"] = scalar(conn, "SELECT COUNT(*) FROM turn_terms")
    out["report_chunks"] = scalar_if_table(conn, "report_chunks")
    out["report_terms"] = scalar_if_table(conn, "report_terms")
    out["message_types"] = [
        {"type": row["msg_type"], "count": row["count"]}
        for row in conn.execute(
            """
            SELECT msg_type, COUNT(*) AS count
            FROM messages
            GROUP BY msg_type
            ORDER BY count DESC
            """
        ).fetchall()
    ]
    out["platforms"] = [
        {"platform": row["platform"], "count": row["count"]}
        for row in conn.execute(
            """
            SELECT platform, COUNT(*) AS count
            FROM sessions
            GROUP BY platform
            ORDER BY count DESC
            """
        ).fetchall()
    ]
    out["cleaning_reasons"] = [
        {"reason": row["reason"], "count": row["count"]}
        for row in conn.execute(
            """
            SELECT reason, COUNT(*) AS count
            FROM cleaning_decisions
            GROUP BY reason
            ORDER BY count DESC
            """
        ).fetchall()
    ]
    out["content_kinds"] = [
        {"kind": row["content_kind"], "count": row["count"]}
        for row in conn.execute(
            """
            SELECT content_kind, COUNT(*) AS count
            FROM cleaned_messages
            GROUP BY content_kind
            ORDER BY count DESC
            """
        ).fetchall()
    ]
    row = conn.execute(
        """
        SELECT MIN(create_time) AS min_time, MAX(create_time) AS max_time
        FROM messages
        """
    ).fetchone()
    out["time_range_raw"] = {"start": row["min_time"], "end": row["max_time"]}
    out["fts_index_exists"] = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='message_fts'"
        ).fetchone()
        is not None
    )
    out["trigram_fts_index_exists"] = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='message_fts_trigram'"
        ).fetchone()
        is not None
    )
    out["turn_fts_index_exists"] = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='turn_fts'"
        ).fetchone()
        is not None
    )
    out["turn_trigram_fts_index_exists"] = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='turn_fts_trigram'"
        ).fetchone()
        is not None
    )
    out["report_fts_index_exists"] = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='report_fts'"
        ).fetchone()
        is not None
    )
    out["report_trigram_fts_index_exists"] = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='report_fts_trigram'"
        ).fetchone()
        is not None
    )
    return out


def scalar(conn: sqlite3.Connection, sql: str) -> int:
    row = conn.execute(sql).fetchone()
    return int(row[0] if row else 0)


def scalar_if_table(conn: sqlite3.Connection, table_name: str) -> int:
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    if not exists:
        return 0
    return scalar(conn, f"SELECT COUNT(*) FROM {table_name}")
