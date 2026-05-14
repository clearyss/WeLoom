from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .utils import boolish, normalize_text, safe_int, timestamp_to_text


@dataclass(frozen=True)
class CanonicalExport:
    platform: str
    source_format: str
    session: dict[str, Any]
    messages: list[dict[str, Any]]


QQ_MEDIA_PLACEHOLDER_RE = re.compile(r"\[(?:图片|文件|语音|视频)[^\]\n]*\]")
QQ_REPLY_PREFIX_RE = re.compile(r"^\[回复\s+([^:：\]]+)\s*[:：]\s*(.*?)\]\s*", re.S)


def normalize_chat_export(obj: dict[str, Any], owner_name: str) -> CanonicalExport:
    if is_weflow_export(obj):
        return normalize_weflow_export(obj)
    if is_qq_chat_exporter_export(obj):
        return normalize_qq_chat_exporter_export(obj, owner_name)
    raise ValueError("不支持的聊天记录 JSON 结构：需要 WeFlow 或 QQChatExporter V5 格式")


def is_weflow_export(obj: dict[str, Any]) -> bool:
    session = obj.get("session")
    messages = obj.get("messages")
    return isinstance(session, dict) and isinstance(messages, list)


def is_qq_chat_exporter_export(obj: dict[str, Any]) -> bool:
    metadata = obj.get("metadata")
    chat_info = obj.get("chatInfo")
    messages = obj.get("messages")
    if not isinstance(chat_info, dict) or not isinstance(messages, list):
        return False
    if isinstance(metadata, dict) and "qqchatexporter" in str(metadata.get("name", "")).lower():
        return True
    return bool({"selfUid", "selfUin", "selfName"}.intersection(chat_info.keys())) and "statistics" in obj


def normalize_weflow_export(obj: dict[str, Any]) -> CanonicalExport:
    session = dict(obj["session"])
    session.setdefault("platform", "weflow")
    session.setdefault("sourceFormat", "weflow-json")
    session.setdefault("sourceAccountId", text_value(session.get("wxid")))
    messages = [message for message in obj["messages"] if isinstance(message, dict)]
    return CanonicalExport(
        platform=text_value(session.get("platform")) or "weflow",
        source_format=text_value(session.get("sourceFormat")) or "weflow-json",
        session=session,
        messages=messages,
    )


def normalize_qq_chat_exporter_export(obj: dict[str, Any], owner_name: str) -> CanonicalExport:
    chat_info = obj.get("chatInfo") if isinstance(obj.get("chatInfo"), dict) else {}
    statistics = obj.get("statistics") if isinstance(obj.get("statistics"), dict) else {}
    raw_messages = obj.get("messages") if isinstance(obj.get("messages"), list) else []
    peer = qq_peer_sender(statistics, chat_info, owner_name)
    source_account_id = first_text(
        chat_info.get("id"),
        chat_info.get("uid"),
        chat_info.get("uin"),
        peer.get("uid") if isinstance(peer, dict) else "",
        peer.get("uin") if isinstance(peer, dict) else "",
        chat_info.get("name"),
    )
    display_name = first_text(chat_info.get("name"), peer.get("name") if isinstance(peer, dict) else "", "未命名会话")
    session_type = first_text(chat_info.get("type"), "unknown")
    session = {
        "platform": "qq",
        "sourceFormat": "qq-chat-exporter-v5",
        "sourceAccountId": source_account_id,
        "wxid": source_account_id,
        "nickname": display_name,
        "remark": "",
        "displayName": display_name,
        "type": session_type,
        "lastTimestamp": qq_last_timestamp(raw_messages, statistics),
        "messageCount": safe_int(statistics.get("totalMessages"), len(raw_messages)) or len(raw_messages),
    }
    messages = [
        normalize_qq_message(raw, chat_info, owner_name)
        for raw in raw_messages
        if isinstance(raw, dict)
    ]
    return CanonicalExport(
        platform="qq",
        source_format="qq-chat-exporter-v5",
        session=session,
        messages=messages,
    )


def normalize_qq_message(raw: dict[str, Any], chat_info: dict[str, Any], owner_name: str) -> dict[str, Any]:
    sender = raw.get("sender") if isinstance(raw.get("sender"), dict) else {}
    raw_content = raw.get("content")
    content = raw_content if isinstance(raw_content, dict) else {"text": raw_content}
    reply = qq_reply_meta(content)
    text = strip_qq_reply_prefix(strip_qq_media_placeholders(qq_content_text(content)))
    msg_type = qq_message_type(raw, content, text, reply)
    create_time = normalize_timestamp(raw.get("timestamp"))
    sender_name = first_text(sender.get("nickname"), sender.get("name"), sender.get("uid"), sender.get("uin"))
    sender_id = first_text(sender.get("uid"), sender.get("uin"), sender_name)
    is_send = qq_is_self(sender, chat_info, owner_name)
    return {
        "localId": first_text(raw.get("seq"), raw.get("id")),
        "createTime": create_time,
        "formattedTime": first_text(raw.get("time"), timestamp_to_text(create_time)),
        "type": msg_type,
        "localType": text_value(raw.get("type")),
        "content": text,
        "isSend": is_send,
        "senderUsername": sender_id,
        "senderDisplayName": sender_name,
        "platformMessageId": text_value(raw.get("id")),
        "source": "qq-chat-exporter",
        "senderAvatarKey": "",
        "quotedContent": text_value(reply.get("content")),
        "quotedSender": text_value(reply.get("senderName")),
        "quotedType": "reply" if reply else "",
        "replyToMessageId": first_text(reply.get("referencedMessageId"), reply.get("messageId")),
        "appMsgType": "",
        "appMsgKind": "",
        "appMsgDesc": "",
        "appMsgThumbUrl": "",
        "linkTitle": "",
        "linkUrl": "",
        "linkThumb": "",
        "emojiMd5": "",
        "emojiCaption": qq_market_face_caption(content),
        "_sourceRaw": raw,
    }


def qq_message_type(raw: dict[str, Any], content: dict[str, Any], text: str, reply: dict[str, Any]) -> str:
    if boolish(raw.get("system")) or boolish(raw.get("recalled")):
        return "系统消息"
    if reply:
        return "引用消息"
    if text and not qq_is_generated_payload(raw, text):
        return "文本消息"
    if qq_has_content_type(content, "file"):
        return "文件消息"
    if qq_has_content_type(content, "image"):
        return "图片消息"
    if qq_has_content_type(content, "market_face"):
        return "动画表情"
    return "其他消息"


def qq_content_text(content: dict[str, Any]) -> str:
    text = normalize_text(content.get("text"))
    if text:
        return text
    parts: list[str] = []
    for element in content.get("elements") or []:
        if not isinstance(element, dict) or element.get("type") != "text":
            continue
        data = element.get("data") if isinstance(element.get("data"), dict) else {}
        part = normalize_text(data.get("text"))
        if part:
            parts.append(part)
    return normalize_text("\n".join(parts))


def qq_reply_meta(content: dict[str, Any]) -> dict[str, Any]:
    for element in content.get("elements") or []:
        if not isinstance(element, dict) or element.get("type") != "reply":
            continue
        data = element.get("data")
        return dict(data) if isinstance(data, dict) else {}
    text = qq_content_text(content)
    match = QQ_REPLY_PREFIX_RE.match(text)
    if not match:
        return {}
    return {"senderName": match.group(1), "content": match.group(2)}


def strip_qq_reply_prefix(text: str) -> str:
    return normalize_text(QQ_REPLY_PREFIX_RE.sub("", text, count=1))


def strip_qq_media_placeholders(text: str) -> str:
    return normalize_text(QQ_MEDIA_PLACEHOLDER_RE.sub(" ", text))


def qq_has_content_type(content: dict[str, Any], value: str) -> bool:
    for key in ("elements", "resources"):
        for item in content.get(key) or []:
            if isinstance(item, dict) and item.get("type") == value:
                return True
    return False


def qq_market_face_caption(content: dict[str, Any]) -> str:
    names: list[str] = []
    for element in content.get("elements") or []:
        if not isinstance(element, dict) or element.get("type") != "market_face":
            continue
        data = element.get("data") if isinstance(element.get("data"), dict) else {}
        name = normalize_text(data.get("name"))
        if name and name not in names:
            names.append(name)
    return " / ".join(names)


def qq_is_generated_payload(raw: dict[str, Any], text: str) -> bool:
    raw_type = text_value(raw.get("type"))
    return raw_type == "type_31" or "mqqapi://markdown" in text or "mqqapi://app" in text


def qq_is_self(sender: dict[str, Any], chat_info: dict[str, Any], owner_name: str) -> bool:
    self_ids = {text_value(chat_info.get("selfUid")), text_value(chat_info.get("selfUin"))}
    self_names = {normalize_text(chat_info.get("selfName")), normalize_text(owner_name)}
    sender_ids = {text_value(sender.get("uid")), text_value(sender.get("uin"))}
    sender_names = {normalize_text(sender.get("name")), normalize_text(sender.get("nickname"))}
    return bool((self_ids - {""}) & (sender_ids - {""}) or (self_names - {""}) & (sender_names - {""}))


def qq_peer_sender(statistics: dict[str, Any], chat_info: dict[str, Any], owner_name: str) -> dict[str, Any]:
    senders = statistics.get("senders")
    if not isinstance(senders, list):
        return {}
    for sender in senders:
        if isinstance(sender, dict) and not qq_is_self(sender, chat_info, owner_name):
            return sender
    return senders[0] if senders and isinstance(senders[0], dict) else {}


def qq_last_timestamp(messages: list[Any], statistics: dict[str, Any]) -> int:
    values = [normalize_timestamp(message.get("timestamp")) for message in messages if isinstance(message, dict)]
    if values:
        return max(values)
    time_range = statistics.get("timeRange") if isinstance(statistics.get("timeRange"), dict) else {}
    return normalize_timestamp(time_range.get("end"))


def normalize_timestamp(value: Any) -> int:
    timestamp = safe_int(value)
    if timestamp > 10_000_000_000:
        return timestamp // 1000
    return timestamp


def first_text(*values: Any) -> str:
    for value in values:
        text = text_value(value)
        if text:
            return text
    return ""


def text_value(value: Any) -> str:
    if value is None:
        return ""
    return str(value)
