from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .cleaning import rebuild_cleaned_messages
from .report_indexer import rebuild_report_knowledge
from .terms import rebuild_message_terms, rebuild_turn_terms
from .turns import rebuild_conversation_turns


@dataclass
class IndexStats:
    cleaned_messages: int
    fts_rows: int
    fts_available: bool
    trigram_fts_rows: int = 0
    trigram_fts_available: bool = False
    conversation_turns: int = 0
    turn_fts_rows: int = 0
    turn_fts_available: bool = False
    turn_trigram_fts_rows: int = 0
    turn_trigram_fts_available: bool = False
    message_terms: int = 0
    turn_terms: int = 0
    report_chunks: int = 0
    report_terms: int = 0
    report_fts_rows: int = 0


def rebuild_index(
    conn: sqlite3.Connection,
    rebuild_clean: bool = True,
    reports_dir: Path | None = None,
) -> IndexStats:
    if rebuild_clean:
        rebuild_cleaned_messages(conn)
    turn_stats = rebuild_conversation_turns(conn)
    message_terms = rebuild_message_terms(conn)
    turn_terms = rebuild_turn_terms(conn)
    conn.execute("DROP TABLE IF EXISTS message_fts")
    conn.execute("DROP TABLE IF EXISTS message_fts_trigram")
    fts_available = True
    try:
        conn.execute(
            """
            CREATE VIRTUAL TABLE message_fts USING fts5(
              message_id UNINDEXED,
              session_id UNINDEXED,
              speaker_name UNINDEXED,
              session_name UNINDEXED,
              content,
              normalized_content,
              tokenize='unicode61'
            )
            """
        )
    except sqlite3.OperationalError:
        fts_available = False
    if fts_available:
        conn.execute(
            """
            INSERT INTO message_fts(
              message_id, session_id, speaker_name, session_name,
              content, normalized_content
            )
            SELECT message_id, session_id, speaker_name, session_name,
                   content, normalized_content
            FROM cleaned_messages
            """
        )
    trigram_fts_available, trigram_fts_rows = rebuild_message_trigram_fts(conn)
    turn_fts_available, turn_fts_rows = rebuild_turn_fts(conn)
    turn_trigram_fts_available, turn_trigram_fts_rows = rebuild_turn_trigram_fts(conn)
    conn.commit()
    cleaned = conn.execute("SELECT COUNT(*) FROM cleaned_messages").fetchone()[0]
    fts_rows = 0
    if fts_available:
        fts_rows = conn.execute("SELECT COUNT(*) FROM message_fts").fetchone()[0]
    report_chunks = 0
    report_terms_count = 0
    report_fts_rows = 0
    if reports_dir is not None and reports_dir.exists():
        report_stats = rebuild_report_knowledge(conn, reports_dir)
        report_chunks = report_stats.report_chunks
        report_terms_count = report_stats.report_terms
        report_fts_rows = report_stats.report_fts_rows
    return IndexStats(
        cleaned_messages=cleaned,
        fts_rows=fts_rows,
        fts_available=fts_available,
        trigram_fts_rows=trigram_fts_rows,
        trigram_fts_available=trigram_fts_available,
        conversation_turns=turn_stats.turns,
        turn_fts_rows=turn_fts_rows,
        turn_fts_available=turn_fts_available,
        turn_trigram_fts_rows=turn_trigram_fts_rows,
        turn_trigram_fts_available=turn_trigram_fts_available,
        message_terms=message_terms,
        turn_terms=turn_terms,
        report_chunks=report_chunks,
        report_terms=report_terms_count,
        report_fts_rows=report_fts_rows,
    )


def rebuild_message_trigram_fts(conn: sqlite3.Connection) -> tuple[bool, int]:
    conn.execute("DROP TABLE IF EXISTS message_fts_trigram")
    try:
        conn.execute(
            """
            CREATE VIRTUAL TABLE message_fts_trigram USING fts5(
              message_id UNINDEXED,
              session_id UNINDEXED,
              speaker_name,
              session_name,
              content,
              normalized_content,
              tokenize='trigram'
            )
            """
        )
    except sqlite3.OperationalError:
        return False, 0
    conn.execute(
        """
        INSERT INTO message_fts_trigram(
          message_id, session_id, speaker_name, session_name,
          content, normalized_content
        )
        SELECT message_id, session_id, speaker_name, session_name,
               content, normalized_content
        FROM cleaned_messages
        """
    )
    rows = conn.execute("SELECT COUNT(*) FROM message_fts_trigram").fetchone()[0]
    return True, rows


def rebuild_turn_fts(conn: sqlite3.Connection) -> tuple[bool, int]:
    conn.execute("DROP TABLE IF EXISTS turn_fts")
    try:
        conn.execute(
            """
            CREATE VIRTUAL TABLE turn_fts USING fts5(
              turn_id UNINDEXED,
              session_id UNINDEXED,
              session_name,
              prompt_text,
              response_text,
              context_text,
              tokenize='unicode61'
            )
            """
        )
    except sqlite3.OperationalError:
        return False, 0
    conn.execute(
        """
        INSERT INTO turn_fts(
          turn_id, session_id, session_name,
          prompt_text, response_text, context_text
        )
        SELECT turn_id, session_id, session_name,
               prompt_text, response_text, context_text
        FROM conversation_turns
        """
    )
    rows = conn.execute("SELECT COUNT(*) FROM turn_fts").fetchone()[0]
    return True, rows


def rebuild_turn_trigram_fts(conn: sqlite3.Connection) -> tuple[bool, int]:
    conn.execute("DROP TABLE IF EXISTS turn_fts_trigram")
    try:
        conn.execute(
            """
            CREATE VIRTUAL TABLE turn_fts_trigram USING fts5(
              turn_id UNINDEXED,
              session_id UNINDEXED,
              session_name,
              prompt_text,
              response_text,
              context_text,
              tokenize='trigram'
            )
            """
        )
    except sqlite3.OperationalError:
        return False, 0
    conn.execute(
        """
        INSERT INTO turn_fts_trigram(
          turn_id, session_id, session_name,
          prompt_text, response_text, context_text
        )
        SELECT turn_id, session_id, session_name,
               prompt_text, response_text, context_text
        FROM conversation_turns
        """
    )
    rows = conn.execute("SELECT COUNT(*) FROM turn_fts_trigram").fetchone()[0]
    return True, rows


def has_fts(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='message_fts'"
    ).fetchone()
    return row is not None
