from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import env_int, load_app_config
from .database import init_db
from .import_formats import normalize_chat_export
from .utils import boolish, normalize_text, read_json, safe_int, sha256_file, sha256_text, utc_now_iso


APP_DEFAULTS = load_app_config()
IMPORT_QUOTED_CONTENT_MAX_CHARS = env_int("WELOOM_IMPORT_QUOTED_CONTENT_MAX_CHARS", 1000, minimum=1)
IMPORT_APP_DESC_MAX_CHARS = env_int("WELOOM_IMPORT_APP_DESC_MAX_CHARS", 1000, minimum=1)
IMPORT_LINK_TITLE_MAX_CHARS = env_int("WELOOM_IMPORT_LINK_TITLE_MAX_CHARS", 500, minimum=1)
IMPORT_EMOJI_CAPTION_MAX_CHARS = env_int("WELOOM_IMPORT_EMOJI_CAPTION_MAX_CHARS", 300, minimum=1)


@dataclass
class ImportStats:
    files_seen: int = 0
    files_imported: int = 0
    sessions_upserted: int = 0
    messages_seen: int = 0
    messages_inserted: int = 0
    messages_updated: int = 0
    messages_skipped: int = 0
    errors: list[str] = field(default_factory=list)


REQUIRED_MESSAGE_KEYS = {
    "localId",
    "createTime",
    "type",
    "localType",
    "content",
    "isSend",
    "senderUsername",
    "senderDisplayName",
}


def import_directory(
    conn: sqlite3.Connection,
    data_dir: Path,
    owner_name: str = APP_DEFAULTS.owner_name,
) -> ImportStats:
    init_db(conn)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"数据目录不存在：{data_dir}")
    stats = ImportStats()
    files = sorted(data_dir.glob("*.json"))
    stats.files_seen = len(files)
    for path in files:
        try:
            imported = import_file(conn, path, owner_name)
        except Exception as exc:
            stats.errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
            continue
        stats.files_imported += 1
        stats.sessions_upserted += imported.sessions_upserted
        stats.messages_seen += imported.messages_seen
        stats.messages_inserted += imported.messages_inserted
        stats.messages_updated += imported.messages_updated
        stats.messages_skipped += imported.messages_skipped
    conn.commit()
    return stats


def import_file(conn: sqlite3.Connection, path: Path, owner_name: str) -> ImportStats:
    stats = ImportStats(files_seen=1)
    obj = read_json(path)
    if not isinstance(obj, dict):
        raise ValueError("顶层 JSON 不是对象")
    export = normalize_chat_export(obj, owner_name)
    session = export.session
    messages = export.messages

    now = utc_now_iso()
    session_id = build_session_id(session)
    source_hash = sha256_file(path)
    conn.execute(
        """
        INSERT INTO sessions(
          session_id, wxid, platform, source_account_id, nickname, remark, display_name, session_type,
          last_timestamp, message_count, source_file, source_hash, imported_at
        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(session_id) DO UPDATE SET
          wxid=excluded.wxid,
          platform=excluded.platform,
          source_account_id=excluded.source_account_id,
          nickname=excluded.nickname,
          remark=excluded.remark,
          display_name=excluded.display_name,
          session_type=excluded.session_type,
          last_timestamp=excluded.last_timestamp,
          message_count=excluded.message_count,
          source_file=excluded.source_file,
          source_hash=excluded.source_hash,
          imported_at=excluded.imported_at
        """,
        (
            session_id,
            text_value(session.get("wxid")) or text_value(session.get("sourceAccountId")),
            text_value(session.get("platform")) or export.platform,
            text_value(session.get("sourceAccountId")) or text_value(session.get("wxid")),
            text_value(session.get("nickname")),
            text_value(session.get("remark")),
            text_value(session.get("displayName")),
            text_value(session.get("type")),
            safe_int(session.get("lastTimestamp")),
            safe_int(session.get("messageCount")),
            path.name,
            source_hash,
            now,
        ),
    )
    stats.sessions_upserted = 1

    seen_message_ids: set[str] = set()
    for raw in messages:
        stats.messages_seen += 1
        if not isinstance(raw, dict):
            stats.messages_skipped += 1
            continue
        missing = REQUIRED_MESSAGE_KEYS.difference(raw.keys())
        if missing:
            stats.messages_skipped += 1
            continue
        row = normalize_message(raw, session_id, owner_name)
        if row["message_id"] in seen_message_ids:
            stats.messages_skipped += 1
            continue
        seen_message_ids.add(row["message_id"])
        existed = conn.execute(
            "SELECT 1 FROM messages WHERE message_id=?", (row["message_id"],)
        ).fetchone()
        conn.execute(
            """
            INSERT INTO messages(
              message_id, session_id, local_id, platform_message_id, create_time,
              formatted_time, msg_type, local_type, content, is_send, is_self,
              sender_username, sender_display_name, source, sender_avatar_key,
              quoted_content, quoted_sender, quoted_type, reply_to_message_id,
              app_msg_type, app_msg_kind, app_msg_desc, app_msg_thumb_url,
              link_title, link_url, link_thumb, emoji_md5, emoji_caption,
              raw_json, content_hash
            ) VALUES(
              :message_id, :session_id, :local_id, :platform_message_id,
              :create_time, :formatted_time, :msg_type, :local_type, :content,
              :is_send, :is_self, :sender_username, :sender_display_name,
              :source, :sender_avatar_key, :quoted_content, :quoted_sender,
              :quoted_type, :reply_to_message_id, :app_msg_type, :app_msg_kind,
              :app_msg_desc, :app_msg_thumb_url, :link_title, :link_url,
              :link_thumb, :emoji_md5, :emoji_caption, :raw_json, :content_hash
            )
            ON CONFLICT(message_id) DO UPDATE SET
              content=excluded.content,
              formatted_time=excluded.formatted_time,
              msg_type=excluded.msg_type,
              local_type=excluded.local_type,
              is_send=excluded.is_send,
              is_self=excluded.is_self,
              sender_display_name=excluded.sender_display_name,
              quoted_content=excluded.quoted_content,
              emoji_caption=excluded.emoji_caption,
              raw_json=excluded.raw_json,
              content_hash=excluded.content_hash
            """,
            row,
        )
        if existed:
            stats.messages_updated += 1
        else:
            stats.messages_inserted += 1
    return stats


def build_session_id(session: dict[str, Any]) -> str:
    platform = text_value(session.get("platform"))
    source_account_id = text_value(session.get("sourceAccountId")) or text_value(session.get("wxid"))
    wxid = text_value(session.get("wxid"))
    display_name = text_value(session.get("displayName"))
    if platform and platform != "weflow":
        return sha256_text(f"session|{platform}|{source_account_id}|{display_name}", 24)
    return sha256_text(f"session|{wxid}|{display_name}", 24)


def build_message_id(raw: dict[str, Any], session_id: str) -> str:
    platform_message_id = raw.get("platformMessageId")
    local_id = (
        platform_message_id
        if raw.get("source") == "qq-chat-exporter" and platform_message_id
        else raw.get("localId") or platform_message_id
    )
    value = "|".join(
        [
            "message-v1",
            session_id,
            text_value(local_id),
            text_value(raw.get("createTime")),
        ]
    )
    return sha256_text(value, 32)


def normalize_message(
    raw: dict[str, Any],
    session_id: str,
    owner_name: str,
) -> dict[str, Any]:
    content = normalize_text(raw.get("content"))
    sender_name = text_value(raw.get("senderDisplayName"))
    is_send = 1 if boolish(raw.get("isSend")) else 0
    is_self = 1 if is_send or sender_name == owner_name else 0
    source_raw = raw.get("_sourceRaw") if isinstance(raw.get("_sourceRaw"), dict) else raw
    raw_json = json.dumps(source_raw, ensure_ascii=False, sort_keys=True)
    return {
        "message_id": build_message_id(raw, session_id),
        "session_id": session_id,
        "local_id": text_value(raw.get("localId")),
        "platform_message_id": text_value(raw.get("platformMessageId")),
        "create_time": safe_int(raw.get("createTime")),
        "formatted_time": text_value(raw.get("formattedTime")),
        "msg_type": text_value(raw.get("type")),
        "local_type": text_value(raw.get("localType")),
        "content": content,
        "is_send": is_send,
        "is_self": is_self,
        "sender_username": text_value(raw.get("senderUsername")),
        "sender_display_name": sender_name,
        "source": text_value(raw.get("source")),
        "sender_avatar_key": text_value(raw.get("senderAvatarKey")),
        "quoted_content": normalize_text(raw.get("quotedContent"), max_chars=IMPORT_QUOTED_CONTENT_MAX_CHARS),
        "quoted_sender": text_value(raw.get("quotedSender")),
        "quoted_type": text_value(raw.get("quotedType")),
        "reply_to_message_id": text_value(raw.get("replyToMessageId")),
        "app_msg_type": text_value(raw.get("appMsgType")),
        "app_msg_kind": text_value(raw.get("appMsgKind")),
        "app_msg_desc": normalize_text(raw.get("appMsgDesc"), max_chars=IMPORT_APP_DESC_MAX_CHARS),
        "app_msg_thumb_url": text_value(raw.get("appMsgThumbUrl")),
        "link_title": normalize_text(raw.get("linkTitle"), max_chars=IMPORT_LINK_TITLE_MAX_CHARS),
        "link_url": text_value(raw.get("linkUrl")),
        "link_thumb": text_value(raw.get("linkThumb")),
        "emoji_md5": text_value(raw.get("emojiMd5")),
        "emoji_caption": normalize_text(raw.get("emojiCaption"), max_chars=IMPORT_EMOJI_CAPTION_MAX_CHARS),
        "raw_json": raw_json,
        "content_hash": sha256_text(content),
    }


def text_value(value: Any) -> str:
    if value is None:
        return ""
    return str(value)
