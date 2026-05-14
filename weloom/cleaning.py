from __future__ import annotations

import html
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from .config import env_float, env_int
from .text_signals import is_meaningful_micro_text
from .utils import normalize_text, sha256_text, utc_now_iso


TEXT_TYPES = {"文本消息", "引用消息"}
MEDIA_TYPES = {"图片消息", "视频消息", "动画表情", "通话消息", "位置消息", "名片消息", "文件消息"}
XMLISH_RE = re.compile(r"^\s*<[^>]+>")
XML_TAG_RE = re.compile(r"<[^>]+>")
XML_TITLE_RE = re.compile(r"<title>(.*?)</title>", re.S | re.I)
XML_DESC_RE = re.compile(r"<des>(.*?)</des>", re.S | re.I)
URL_RE = re.compile(r"https?://\S+", re.I)
QUOTE_MARK_RE = re.compile(r"\s*\[引用\s.+$", re.S)
PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
ADDRESS_HINT_RE = re.compile(r"(省|自治区|市|区|县|镇|街道|大道|路|小区|楼|栋|单元|门牌|号)")
VOICE_PREFIX = "[语音转文字]"
CLEAN_CONTENT_MAX_CHARS = env_int("WELOOM_CLEAN_CONTENT_MAX_CHARS", 2000, minimum=1)
CLEAN_QUOTE_XML_INPUT_MAX_CHARS = env_int("WELOOM_CLEAN_QUOTE_XML_INPUT_MAX_CHARS", 1000, minimum=1)
CLEAN_QUOTE_XML_OUTPUT_MAX_CHARS = env_int("WELOOM_CLEAN_QUOTE_XML_OUTPUT_MAX_CHARS", 220, minimum=1)
CLEAN_QUOTE_TEXT_MAX_CHARS = env_int("WELOOM_CLEAN_QUOTE_TEXT_MAX_CHARS", 500, minimum=1)
CLEAN_SENSITIVE_DIGIT_THRESHOLD = env_int("WELOOM_CLEAN_SENSITIVE_DIGIT_THRESHOLD", 8, minimum=1)
CLEAN_LONG_TEXT_THRESHOLD = env_int("WELOOM_CLEAN_LONG_TEXT_THRESHOLD", 500, minimum=1)
CLEAN_SCORE_TEXT = env_float("WELOOM_CLEAN_SCORE_TEXT", 1.0, minimum=0.0, maximum=1.0)
CLEAN_SCORE_QUOTE = env_float("WELOOM_CLEAN_SCORE_QUOTE", 0.9, minimum=0.0, maximum=1.0)
CLEAN_SCORE_VOICE = env_float("WELOOM_CLEAN_SCORE_VOICE", 0.55, minimum=0.0, maximum=1.0)
CLEAN_SCORE_LINK = env_float("WELOOM_CLEAN_SCORE_LINK", 0.35, minimum=0.0, maximum=1.0)


@dataclass
class CleanStats:
    raw_messages: int = 0
    kept_messages: int = 0
    skipped_messages: int = 0
    reasons: dict[str, int] | None = None


def rebuild_cleaned_messages(conn: sqlite3.Connection) -> CleanStats:
    conn.execute("DROP TABLE IF EXISTS message_fts")
    conn.execute("DROP TABLE IF EXISTS message_fts_trigram")
    conn.execute("DROP TABLE IF EXISTS turn_fts")
    conn.execute("DROP TABLE IF EXISTS turn_fts_trigram")
    conn.execute("DELETE FROM message_terms")
    conn.execute("DELETE FROM turn_terms")
    conn.execute("DELETE FROM conversation_turns")
    conn.execute("DELETE FROM cleaned_messages")
    conn.execute("DELETE FROM cleaning_decisions")
    stats = CleanStats(reasons={})
    seen: set[str] = set()
    rows = conn.execute(
        """
        SELECT m.*, s.display_name AS session_name
        FROM messages m
        JOIN sessions s ON s.session_id = m.session_id
        ORDER BY m.session_id, m.create_time, m.local_id
        """
    ).fetchall()
    now = utc_now_iso()
    for row in rows:
        stats.raw_messages += 1
        decision = clean_row(row)
        dedupe_key = sha256_text(
            "|".join(
                [
                    row["session_id"],
                    decision.get("speaker_role", ""),
                    str(row["create_time"]),
                    decision.get("normalized_content", ""),
                ]
            )
        )
        if decision["action"] == "keep" and dedupe_key in seen:
            decision = {
                "action": "skip",
                "reason": "duplicate-same-time-content",
                "quality_score": 0.0,
            }
        if decision["action"] == "keep":
            seen.add(dedupe_key)
            conn.execute(
                """
                INSERT INTO cleaned_messages(
                  message_id, session_id, create_time, formatted_time,
                  speaker_role, speaker_name, session_name, content,
                  normalized_content, content_kind, is_style_source, msg_type,
                  quoted_content, quality_score, content_hash, source_trace
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    row["message_id"],
                    row["session_id"],
                    row["create_time"],
                    row["formatted_time"],
                    decision["speaker_role"],
                    decision["speaker_name"],
                    row["session_name"],
                    decision["content"],
                    decision["normalized_content"],
                    decision["content_kind"],
                    1 if decision["is_style_source"] else 0,
                    row["msg_type"],
                    row["quoted_content"],
                    decision["quality_score"],
                    sha256_text(decision["normalized_content"]),
                    f"message:{row['message_id']}",
                ),
            )
            stats.kept_messages += 1
        else:
            stats.skipped_messages += 1
        reason = decision["reason"]
        stats.reasons[reason] = stats.reasons.get(reason, 0) + 1
        conn.execute(
            """
            INSERT OR REPLACE INTO cleaning_decisions(
              message_id, action, reason, quality_score, decided_at
            ) VALUES(?,?,?,?,?)
            """,
            (
                row["message_id"],
                decision["action"],
                reason,
                float(decision["quality_score"]),
                now,
            ),
        )
    conn.commit()
    return stats


def clean_row(row: sqlite3.Row) -> dict[str, Any]:
    msg_type = row["msg_type"] or ""
    if msg_type == "系统消息":
        return skip("system-message")
    content_kind = classify_content(row)
    if content_kind == "skip":
        return skip(skip_reason(row))
    content = build_textual_content(row, content_kind)
    normalized = normalize_text(content, max_chars=CLEAN_CONTENT_MAX_CHARS)
    if not normalized:
        return skip("empty-content")
    if XMLISH_RE.search(normalized) and not row["link_title"] and not row["app_msg_desc"]:
        return skip("xml-payload-without-readable-summary")
    if len(normalized) <= 1 and not is_meaningful_micro_text(normalized):
        return skip("too-short")
    if looks_like_sensitive_personal_info(normalized):
        return skip("sensitive-personal-info")
    style_source = content_kind in {"text", "quote"} and looks_like_human_text(normalized)
    quality = quality_score(content_kind, normalized)
    return {
        "action": "keep",
        "reason": f"kept-{content_kind}",
        "quality_score": quality,
        "speaker_role": "self" if row["is_self"] else "other",
        "speaker_name": row["sender_display_name"] or "",
        "content": normalized,
        "normalized_content": normalized,
        "content_kind": content_kind,
        "is_style_source": style_source,
    }


def classify_content(row: sqlite3.Row) -> str:
    msg_type = row["msg_type"] or ""
    content = row["content"] or ""
    if msg_type == "文本消息":
        return "text"
    if msg_type == "引用消息":
        return "quote"
    if msg_type == "语音消息" and content.startswith(VOICE_PREFIX):
        return "voice_transcript"
    if row["link_title"] or row["app_msg_desc"]:
        return "link_preview"
    if msg_type in MEDIA_TYPES:
        return "skip"
    if msg_type == "其他消息":
        return "skip"
    return "skip"


def skip_reason(row: sqlite3.Row) -> str:
    msg_type = row["msg_type"] or ""
    content = row["content"] or ""
    if "拍了拍" in content or "拍一拍" in content or "戳了戳" in content or "戳一戳" in content:
        return "nudge-function-message"
    if content.startswith("[转发的聊天记录]"):
        return "forwarded-chat-record"
    if content.endswith("红包"):
        return "red-packet-message"
    if msg_type in MEDIA_TYPES:
        return "media-or-function-message"
    if msg_type == "其他消息":
        return "other-non-text-message"
    return "unsupported-message-type"


def build_textual_content(row: sqlite3.Row, content_kind: str) -> str:
    content = row["content"] or ""
    parts: list[str] = []
    if content_kind == "link_preview":
        title = normalize_text(row["link_title"])
        desc = normalize_text(row["app_msg_desc"])
        parts.append("[链接]")
        if title:
            parts.append(title)
        if desc and desc != title:
            parts.append(desc)
        return " ".join(parts)
    if content_kind == "voice_transcript":
        return normalize_text(content.removeprefix(VOICE_PREFIX))
    if content_kind == "quote":
        leading = QUOTE_MARK_RE.sub("", content)
        if leading:
            parts.append(leading)
    elif content_kind == "text":
        parts.append(content)
    quoted = readable_quote(row["quoted_content"])
    if quoted:
        parts.append(f"[引用：{quoted}]")
    return "\n".join(p for p in parts if p)


def readable_quote(value: Any) -> str:
    text = normalize_text(value, max_chars=CLEAN_QUOTE_XML_INPUT_MAX_CHARS)
    if not text:
        return ""
    if XMLISH_RE.search(text):
        candidates: list[str] = []
        for pattern in (XML_TITLE_RE, XML_DESC_RE):
            match = pattern.search(text)
            if match:
                candidates.append(match.group(1))
        readable = " ".join(strip_markup(item) for item in candidates)
        return normalize_text(readable, max_chars=CLEAN_QUOTE_XML_OUTPUT_MAX_CHARS)
    return normalize_text(text, max_chars=CLEAN_QUOTE_TEXT_MAX_CHARS)


def strip_markup(value: str) -> str:
    text = html.unescape(value)
    text = XML_TAG_RE.sub(" ", text)
    return normalize_text(text)


def looks_like_human_text(text: str) -> bool:
    if is_meaningful_micro_text(text):
        return True
    if XMLISH_RE.search(text):
        return False
    if URL_RE.fullmatch(text):
        return False
    return bool(re.search(r"[\u4e00-\u9fffA-Za-z0-9]", text))


def looks_like_sensitive_personal_info(text: str) -> bool:
    if PHONE_RE.search(text):
        return True
    digits = sum(ch.isdigit() for ch in text)
    if digits >= CLEAN_SENSITIVE_DIGIT_THRESHOLD and ADDRESS_HINT_RE.search(text):
        return True
    return False


def quality_score(content_kind: str, text: str) -> float:
    base = {
        "text": CLEAN_SCORE_TEXT,
        "quote": CLEAN_SCORE_QUOTE,
        "voice_transcript": CLEAN_SCORE_VOICE,
        "link_preview": CLEAN_SCORE_LINK,
    }.get(content_kind, 0.2)
    if is_meaningful_micro_text(text):
        base -= 0.05
    elif len(text) < 4:
        base -= 0.2
    if len(text) > CLEAN_LONG_TEXT_THRESHOLD:
        base -= 0.1
    return max(0.1, min(1.0, base))


def skip(reason: str) -> dict[str, Any]:
    return {"action": "skip", "reason": reason, "quality_score": 0.0}
