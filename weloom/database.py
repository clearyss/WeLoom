from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
  session_id TEXT PRIMARY KEY,
  wxid TEXT NOT NULL,
  platform TEXT NOT NULL DEFAULT 'legacy',
  source_account_id TEXT,
  nickname TEXT,
  remark TEXT,
  display_name TEXT,
  session_type TEXT,
  last_timestamp INTEGER,
  message_count INTEGER,
  source_file TEXT,
  source_hash TEXT,
  imported_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
  message_id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL,
  local_id TEXT NOT NULL,
  platform_message_id TEXT,
  create_time INTEGER NOT NULL,
  formatted_time TEXT,
  msg_type TEXT,
  local_type TEXT,
  content TEXT NOT NULL,
  is_send INTEGER NOT NULL,
  is_self INTEGER NOT NULL,
  sender_username TEXT,
  sender_display_name TEXT,
  source TEXT,
  sender_avatar_key TEXT,
  quoted_content TEXT,
  quoted_sender TEXT,
  quoted_type TEXT,
  reply_to_message_id TEXT,
  app_msg_type TEXT,
  app_msg_kind TEXT,
  app_msg_desc TEXT,
  app_msg_thumb_url TEXT,
  link_title TEXT,
  link_url TEXT,
  link_thumb TEXT,
  emoji_md5 TEXT,
  emoji_caption TEXT,
  raw_json TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  FOREIGN KEY(session_id) REFERENCES sessions(session_id)
);

CREATE INDEX IF NOT EXISTS idx_messages_session_time
  ON messages(session_id, create_time);
CREATE INDEX IF NOT EXISTS idx_messages_self_time
  ON messages(is_self, create_time);
CREATE INDEX IF NOT EXISTS idx_messages_type
  ON messages(msg_type);

CREATE TABLE IF NOT EXISTS cleaning_decisions (
  message_id TEXT PRIMARY KEY,
  action TEXT NOT NULL,
  reason TEXT NOT NULL,
  quality_score REAL NOT NULL,
  decided_at TEXT NOT NULL,
  FOREIGN KEY(message_id) REFERENCES messages(message_id)
);

CREATE TABLE IF NOT EXISTS cleaned_messages (
  message_id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL,
  create_time INTEGER NOT NULL,
  formatted_time TEXT,
  speaker_role TEXT NOT NULL,
  speaker_name TEXT,
  session_name TEXT,
  content TEXT NOT NULL,
  normalized_content TEXT NOT NULL,
  content_kind TEXT NOT NULL DEFAULT 'text',
  is_style_source INTEGER NOT NULL DEFAULT 1,
  msg_type TEXT,
  quoted_content TEXT,
  quality_score REAL NOT NULL,
  content_hash TEXT NOT NULL,
  source_trace TEXT NOT NULL,
  FOREIGN KEY(message_id) REFERENCES messages(message_id),
  FOREIGN KEY(session_id) REFERENCES sessions(session_id)
);

CREATE INDEX IF NOT EXISTS idx_cleaned_session_time
  ON cleaned_messages(session_id, create_time);
CREATE INDEX IF NOT EXISTS idx_cleaned_role_time
  ON cleaned_messages(speaker_role, create_time);
CREATE INDEX IF NOT EXISTS idx_cleaned_session_role_time
  ON cleaned_messages(session_id, speaker_role, create_time);
CREATE INDEX IF NOT EXISTS idx_cleaned_kind_time
  ON cleaned_messages(content_kind, create_time);

CREATE TABLE IF NOT EXISTS conversation_turns (
  turn_id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL,
  create_time INTEGER NOT NULL,
  formatted_time TEXT,
  session_name TEXT,
  prompt_text TEXT NOT NULL,
  response_text TEXT NOT NULL,
  context_text TEXT NOT NULL,
  prompt_message_ids TEXT NOT NULL,
  response_message_ids TEXT NOT NULL,
  quality_score REAL NOT NULL,
  content_hash TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_turns_session_time
  ON conversation_turns(session_id, create_time);
CREATE INDEX IF NOT EXISTS idx_turns_quality
  ON conversation_turns(quality_score, create_time);

CREATE TABLE IF NOT EXISTS message_terms (
  message_id TEXT NOT NULL,
  term TEXT NOT NULL,
  weight REAL NOT NULL,
  PRIMARY KEY(message_id, term)
);

CREATE INDEX IF NOT EXISTS idx_message_terms_term
  ON message_terms(term);

CREATE TABLE IF NOT EXISTS turn_terms (
  turn_id TEXT NOT NULL,
  term TEXT NOT NULL,
  weight REAL NOT NULL,
  PRIMARY KEY(turn_id, term)
);

CREATE INDEX IF NOT EXISTS idx_turn_terms_term
  ON turn_terms(term);

CREATE TABLE IF NOT EXISTS report_chunks (
  chunk_id TEXT PRIMARY KEY,
  report_kind TEXT NOT NULL,
  session_id TEXT,
  display_name TEXT,
  aliases_json TEXT NOT NULL DEFAULT '[]',
  title TEXT,
  source_path TEXT NOT NULL,
  source_hash TEXT NOT NULL,
  chunk_index INTEGER NOT NULL,
  content TEXT NOT NULL,
  normalized_content TEXT NOT NULL,
  content_chars INTEGER NOT NULL,
  generated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_report_chunks_kind
  ON report_chunks(report_kind, session_id);
CREATE INDEX IF NOT EXISTS idx_report_chunks_source
  ON report_chunks(source_path, chunk_index);

CREATE TABLE IF NOT EXISTS report_terms (
  chunk_id TEXT NOT NULL,
  term TEXT NOT NULL,
  weight REAL NOT NULL,
  PRIMARY KEY(chunk_id, term),
  FOREIGN KEY(chunk_id) REFERENCES report_chunks(chunk_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_report_terms_term
  ON report_terms(term);
"""


def connect(db_path: Path | str) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_SQL)
    ensure_columns(conn)
    conn.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', '2')"
    )
    conn.commit()


def ensure_columns(conn: sqlite3.Connection) -> None:
    session_columns = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
    }
    if "platform" not in session_columns:
        conn.execute(
            "ALTER TABLE sessions ADD COLUMN platform TEXT NOT NULL DEFAULT 'legacy'"
        )
    if "source_account_id" not in session_columns:
        conn.execute("ALTER TABLE sessions ADD COLUMN source_account_id TEXT")
        conn.execute(
            "UPDATE sessions SET source_account_id=wxid WHERE source_account_id IS NULL OR source_account_id=''"
        )
    columns = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(cleaned_messages)").fetchall()
    }
    if "content_kind" not in columns:
        conn.execute(
            "ALTER TABLE cleaned_messages ADD COLUMN content_kind TEXT NOT NULL DEFAULT 'text'"
        )
    if "is_style_source" not in columns:
        conn.execute(
            "ALTER TABLE cleaned_messages ADD COLUMN is_style_source INTEGER NOT NULL DEFAULT 1"
        )
    ensure_indexes(conn)


def ensure_indexes(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_cleaned_session_role_time ON cleaned_messages(session_id, speaker_role, create_time)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_cleaned_kind_time ON cleaned_messages(content_kind, create_time)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_cleaned_session_kind_time ON cleaned_messages(session_id, content_kind, create_time)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_turns_session_quality ON conversation_turns(session_id, quality_score, create_time)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_message_terms_term_weight ON message_terms(term, weight DESC)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_turn_terms_term_weight ON turn_terms(term, weight DESC)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_report_terms_term_weight ON report_terms(term, weight DESC)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_report_chunks_display_kind ON report_chunks(display_name, report_kind, chunk_index)"
    )


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
