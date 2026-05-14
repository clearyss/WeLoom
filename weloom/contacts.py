from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from .config import env_int
from .utils import normalize_text, timestamp_to_text


CONTACT_WORD_RE = re.compile(
    r"(是谁|是啥|什么关系|关系|好友|朋友|联系人|会话|平台|信息|资料|认识|数据库|知道|吗|呢|呀|？|\?)"
)
CONTACT_SEARCH_LIMIT = env_int("WELOOM_CONTACT_SEARCH_LIMIT", 5, minimum=1)
CONTACT_QUERY_MAX_CHARS = env_int("WELOOM_CONTACT_QUERY_MAX_CHARS", 300, minimum=1)
CONTACT_RECENT_LIMIT = env_int("WELOOM_CONTACT_RECENT_LIMIT", 3, minimum=0)
CONTACT_RECENT_MAX_CHARS = env_int("WELOOM_CONTACT_RECENT_MAX_CHARS", 80, minimum=1)
CONTACT_NORMALIZED_QUERY_MAX_CHARS = env_int("WELOOM_CONTACT_NORMALIZED_QUERY_MAX_CHARS", 80, minimum=1)


@dataclass
class ContactMemory:
    session_id: str
    display_name: str
    aliases: list[str]
    relationship_hint: str
    total_messages: int
    cleaned_messages: int
    self_messages: int
    time_start: str
    time_end: str
    recent_self: list[str]
    recent_other: list[str]
    score: float

    def as_prompt_block(self) -> str:
        display_name = mask_sensitive_text(self.display_name)
        aliases = "、".join(mask_sensitive_text(v) for v in self.aliases) if self.aliases else "无"
        lines = [
            f"- 联系人/会话：{display_name}",
            f"  别名/备注：{aliases}",
            f"  关系线索：{self.relationship_hint}",
            f"  聊天强度：{volume_label(self.total_messages, self.cleaned_messages)}（除非用户明确问统计，不要主动报具体条数）",
            f"  时间范围：{self.time_start} 至 {self.time_end}",
        ]
        if self.recent_self:
            lines.append(
                "  我最近的表达：" + " / ".join(mask_sensitive_text(v) for v in self.recent_self[:3])
            )
        if self.recent_other:
            lines.append(
                "  对方最近的表达：" + " / ".join(mask_sensitive_text(v) for v in self.recent_other[:3])
            )
        return "\n".join(lines)


def search_contacts(
    conn: sqlite3.Connection,
    query: str,
    limit: int = CONTACT_SEARCH_LIMIT,
) -> list[ContactMemory]:
    query = normalize_text(query, max_chars=CONTACT_QUERY_MAX_CHARS)
    if not query:
        return []
    rows = conn.execute(
        """
        SELECT s.session_id, s.display_name, s.nickname, s.remark,
               s.message_count, s.last_timestamp,
               COUNT(cm.message_id) AS cleaned_count,
               SUM(CASE WHEN cm.speaker_role='self' THEN 1 ELSE 0 END) AS self_count,
               MIN(cm.create_time) AS min_time,
               MAX(cm.create_time) AS max_time
        FROM sessions s
        LEFT JOIN cleaned_messages cm ON cm.session_id = s.session_id
        GROUP BY s.session_id
        """
    ).fetchall()
    scored: list[tuple[float, sqlite3.Row]] = []
    for row in rows:
        score = contact_score(row, query)
        if score > 0:
            scored.append((score, row))
    if not scored and is_contact_query(query):
        scored = [(1.0, row) for row in rows]
    scored.sort(key=lambda item: (item[0], int(item[1]["message_count"] or 0)), reverse=True)
    return [build_contact_memory(conn, row, score) for score, row in scored[:limit]]


def is_contact_query(query: str) -> bool:
    return bool(re.search(r"好友|朋友|联系人|会话|平台|列表|有哪些|认识谁", query))


def contact_score(row: sqlite3.Row, query: str) -> float:
    compact_query = normalize_contact_query(query)
    fields = contact_fields(row)
    score = 0.0
    for field in fields:
        if not field:
            continue
        if field == compact_query:
            score += 100.0
        if field in query:
            score += 30.0 + min(len(field), 12)
        if compact_query and compact_query in field:
            score += 32.0 + min(len(compact_query), 10)
        for token in split_contact_terms(compact_query):
            if len(token) >= 2 and token in field:
                score += 8.0
    return score


def normalize_contact_query(query: str) -> str:
    text = CONTACT_WORD_RE.sub("", query)
    text = re.sub(r"[\s，。,.!！:：；;\"'“”‘’（）()\[\]【】]+", "", text)
    return normalize_text(text, max_chars=CONTACT_NORMALIZED_QUERY_MAX_CHARS)


def split_contact_terms(text: str) -> list[str]:
    parts = re.findall(r"[A-Za-z0-9_+-]{2,}|[\u4e00-\u9fff]{2,}", text)
    out: list[str] = []
    for part in parts:
        out.append(part)
        if len(part) > 4 and all("\u4e00" <= ch <= "\u9fff" for ch in part):
            out.extend(part[i : i + 2] for i in range(len(part) - 1))
    return out


def contact_fields(row: sqlite3.Row) -> list[str]:
    values = [
        normalize_text(row["display_name"]),
        normalize_text(row["nickname"]),
        normalize_text(row["remark"]),
    ]
    unique: list[str] = []
    for value in values:
        if value and value not in unique:
            unique.append(value)
    return unique


def build_contact_memory(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
    score: float,
) -> ContactMemory:
    display = normalize_text(row["display_name"]) or normalize_text(row["nickname"]) or "未命名会话"
    aliases = [v for v in contact_fields(row) if v != display]
    return ContactMemory(
        session_id=row["session_id"],
        display_name=display,
        aliases=aliases,
        relationship_hint=infer_relationship(display, aliases),
        total_messages=int(row["message_count"] or 0),
        cleaned_messages=int(row["cleaned_count"] or 0),
        self_messages=int(row["self_count"] or 0),
        time_start=timestamp_to_text(row["min_time"]),
        time_end=timestamp_to_text(row["max_time"] or row["last_timestamp"]),
        recent_self=recent_messages(conn, row["session_id"], "self"),
        recent_other=recent_messages(conn, row["session_id"], "other"),
        score=score,
    )


def infer_relationship(display: str, aliases: list[str]) -> str:
    text = " ".join([display, *aliases])
    rules: list[tuple[str, str]] = [
        ("老妈", "备注显示为母亲/妈妈"),
        ("妈妈", "备注显示为母亲/妈妈"),
        ("老爸", "备注显示为父亲/爸爸"),
        ("爸爸", "备注显示为父亲/爸爸"),
        ("老师", "备注显示为老师"),
        ("高中老师", "备注显示为高中老师"),
        ("暖通", "备注像业务/服务联系人"),
    ]
    for key, value in rules:
        if key in text:
            return value
    return "只能确认存在聊天会话和备注/昵称，具体关系需结合聊天内容判断"


def volume_label(raw_count: int, cleaned_count: int) -> str:
    value = max(raw_count, cleaned_count)
    if value >= 20000:
        return "非常多，属于高频长期聊天"
    if value >= 5000:
        return "很多，明显比普通联系人更高频"
    if value >= 1000:
        return "较多，有持续聊天痕迹"
    if value >= 100:
        return "中等，有一定聊天记录"
    if value > 0:
        return "较少，信息需要谨慎"
    return "未知"


def recent_messages(
    conn: sqlite3.Connection,
    session_id: str,
    role: str,
    limit: int = CONTACT_RECENT_LIMIT,
) -> list[str]:
    rows = conn.execute(
        """
        SELECT normalized_content
        FROM cleaned_messages
        WHERE session_id=?
          AND speaker_role=?
          AND content_kind IN ('text', 'quote')
          AND length(normalized_content) BETWEEN 2 AND 120
        ORDER BY create_time DESC
        LIMIT ?
        """,
        (session_id, role, limit),
    ).fetchall()
    return [normalize_text(row["normalized_content"], max_chars=CONTACT_RECENT_MAX_CHARS) for row in rows]


def mask_sensitive_text(text: str) -> str:
    text = re.sub(r"(?<!\d)1[3-9]\d{9}(?!\d)", "[手机号已隐藏]", text)
    text = re.sub(r"\d{7,}", "[号码已隐藏]", text)
    return re.sub(r"([\u4e00-\u9fff]{2,}(?:省|自治区|市|区|县)[^\n，。；;]{4,40})", "[地址已隐藏]", text)
