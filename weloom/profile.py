from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .config import AIConfig, env_float, env_int, load_app_config
from .llm import ChatCompletionClient, LLMError
from .json_utils import JSONExtractionError, parse_json_from_text as parse_any_json_from_text
from .prompt_manager import render_prompt
from .profile_distillation import (
    DISTILLATION_EXAMPLE,
    DISTILLATION_KEYS,
    fit_json_payload,
    normalize_distillation,
    repair_distillation_json,
    select_profile_reply_pairs,
    unparsed_distillation,
)
from .text_signals import is_meaningful_micro_text
from .utils import normalize_text, timestamp_to_text, utc_now_iso, write_json


APP_DEFAULTS = load_app_config()
PROFILE_COMMON_PHRASE_LIMIT = env_int("WELOOM_PROFILE_COMMON_PHRASE_LIMIT", 50, minimum=1)
PROFILE_CANDIDATE_FACT_LIMIT = env_int("WELOOM_PROFILE_CANDIDATE_FACT_LIMIT", 80, minimum=1)
PROFILE_TOPIC_LIMIT = env_int("WELOOM_PROFILE_TOPIC_LIMIT", 60, minimum=1)
PROFILE_RELATIONSHIP_LIMIT = env_int("WELOOM_PROFILE_RELATIONSHIP_LIMIT", 57, minimum=1)
PROFILE_SAMPLE_LIMIT = env_int("WELOOM_PROFILE_SAMPLE_LIMIT", 160, minimum=1)
PROFILE_REFINE_PAYLOAD_CHARS = env_int("WELOOM_PROFILE_REFINE_PAYLOAD_CHARS", 16000, minimum=1)
PROFILE_REFINE_MAX_TOKENS = env_int("WELOOM_PROFILE_REFINE_MAX_TOKENS", 3200, minimum=1)
PROFILE_REFINE_TEMPERATURE = env_float("WELOOM_PROFILE_REFINE_TEMPERATURE", 0.2, minimum=0.0)
PROFILE_REFINE_TOP_P = env_float("WELOOM_PROFILE_REFINE_TOP_P", 0.9, minimum=0.0, maximum=1.0)
PROFILE_FACT_SOURCE_MAX_CHARS = env_int("WELOOM_PROFILE_FACT_SOURCE_MAX_CHARS", 500, minimum=1)
PROFILE_FACT_MAX_CHARS = env_int("WELOOM_PROFILE_FACT_MAX_CHARS", 90, minimum=1)
PROFILE_FINGERPRINT_SAMPLE_CHARS = env_int("WELOOM_PROFILE_FINGERPRINT_SAMPLE_CHARS", 300, minimum=1)
PROFILE_SAMPLE_TEXT_MAX_CHARS = env_int("WELOOM_PROFILE_SAMPLE_TEXT_MAX_CHARS", 180, minimum=1)
PROFILE_SAMPLE_CONTACT_MAX_CHARS = env_int("WELOOM_PROFILE_SAMPLE_CONTACT_MAX_CHARS", 80, minimum=1)
SHORT_RE = re.compile(r"^[\u4e00-\u9fffA-Za-z0-9，。！？!?,.~～…（）()、\[\]：:;；\"'“”‘’\s-]{1,30}$")
FACT_RE = re.compile(r"(我(?:叫|是|在|喜欢|不喜欢|想|要|觉得|最近|以后|之前|已经|没有).{1,60})")


@dataclass
class ProfileBuildResult:
    profile: dict[str, Any]
    api_used: bool
    api_error: str | None = None


def build_profile(
    conn: sqlite3.Connection,
    owner_name: str = APP_DEFAULTS.owner_name,
    api_config: AIConfig | None = None,
    use_api: bool = False,
) -> ProfileBuildResult:
    stats = collect_stats(conn)
    self_rows = conn.execute(
        """
        SELECT message_id, create_time, formatted_time, session_name, normalized_content
        FROM cleaned_messages
        WHERE speaker_role='self'
          AND is_style_source=1
        ORDER BY create_time
        """
    ).fetchall()
    common_phrases = extract_common_phrases(self_rows)
    candidate_facts = extract_candidate_facts(self_rows)
    topics = extract_topics([r["normalized_content"] for r in self_rows])
    profile: dict[str, Any] = {
        "version": 1,
        "generated_at": utc_now_iso(),
        "subject": {"nickname": owner_name},
        "data_stats": stats,
        "style_summary": build_style_summary(self_rows, common_phrases),
        "style_fingerprint": build_style_fingerprint(self_rows, common_phrases),
        "reply_guidelines": [
            "优先使用自然中文短句，保持熟人聊天感。",
            "可参考历史语气，但不要硬塞口头禅。",
            "只把相关记忆当作线索；无法确认的事实不要说死。",
            "遇到严肃问题时先明确回应，再补充情绪或态度。",
        ],
        "common_phrases": common_phrases,
        "frequent_topics": topics,
        "relationship_memory": relationship_memory(conn),
        "candidate_self_statements": candidate_facts,
        "source_policy": {
            "confidence": "本文件由聊天记录启发生成，候选事实需要结合检索上下文使用。",
            "privacy": "聊天时只发送少量高相关片段给外部模型。",
        },
    }
    api_error = None
    api_used = False
    if use_api and api_config is not None and api_config.has_key:
        try:
            profile["llm_distillation"] = refine_with_api(conn, profile, self_rows, api_config)
            api_used = True
        except LLMError as exc:
            api_error = str(exc)
            profile["llm_distillation"] = {"status": "failed", "error": type(exc).__name__}
    return ProfileBuildResult(profile=profile, api_used=api_used, api_error=api_error)


def save_profile(path, profile: dict[str, Any]) -> None:
    write_json(path, profile)


def collect_stats(conn: sqlite3.Connection) -> dict[str, Any]:
    raw = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    cleaned = conn.execute("SELECT COUNT(*) FROM cleaned_messages").fetchone()[0]
    self_count = conn.execute(
        "SELECT COUNT(*) FROM cleaned_messages WHERE speaker_role='self'"
    ).fetchone()[0]
    other_count = conn.execute(
        "SELECT COUNT(*) FROM cleaned_messages WHERE speaker_role='other'"
    ).fetchone()[0]
    turn_count = conn.execute("SELECT COUNT(*) FROM conversation_turns").fetchone()[0]
    minmax = conn.execute(
        "SELECT MIN(create_time), MAX(create_time) FROM cleaned_messages"
    ).fetchone()
    return {
        "raw_messages": raw,
        "cleaned_messages": cleaned,
        "self_cleaned_messages": self_count,
        "other_cleaned_messages": other_count,
        "conversation_turns": turn_count,
        "time_range": {
            "start": timestamp_to_text(minmax[0]),
            "end": timestamp_to_text(minmax[1]),
        },
    }


def extract_common_phrases(rows: list[sqlite3.Row], limit: int = PROFILE_COMMON_PHRASE_LIMIT) -> list[dict[str, Any]]:
    counter: Counter[str] = Counter()
    for row in rows:
        text = normalize_text(row["normalized_content"])
        if SHORT_RE.match(text) and not text.startswith("[") and is_profile_phrase(text):
            counter[text] += 1
    return [
        {"text": text, "count": count}
        for text, count in counter.most_common(limit)
        if count >= 2
    ]


def extract_candidate_facts(rows: list[sqlite3.Row], limit: int = PROFILE_CANDIDATE_FACT_LIMIT) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        text = normalize_text(row["normalized_content"], max_chars=PROFILE_FACT_SOURCE_MAX_CHARS)
        for match in FACT_RE.findall(text):
            fact = normalize_text(match, max_chars=PROFILE_FACT_MAX_CHARS)
            if fact in seen or len(fact) < 4:
                continue
            seen.add(fact)
            facts.append(
                {
                    "text": fact,
                    "confidence": 0.35,
                    "source_message_id": row["message_id"],
                    "time": row["formatted_time"] or timestamp_to_text(row["create_time"]),
                    "session_name": row["session_name"],
                }
            )
            if len(facts) >= limit:
                return facts
    return facts


def extract_topics(texts: list[str], limit: int = PROFILE_TOPIC_LIMIT) -> list[dict[str, Any]]:
    counter: Counter[str] = Counter()
    stop = set("我的了呢吗啊呀吧哦哈就是不有在和也很都还这个那个")
    for text in texts:
        clean = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", " ", text)
        for token in re.findall(r"[A-Za-z][A-Za-z0-9_+-]{2,}|[0-9]{2,}", clean):
            counter[token.lower()] += 1
        chinese = "".join(ch for ch in clean if "\u4e00" <= ch <= "\u9fff")
        for i in range(max(0, len(chinese) - 1)):
            gram = chinese[i : i + 2]
            if any(ch in stop for ch in gram):
                continue
            counter[gram] += 1
    return [
        {"term": term, "count": count}
        for term, count in counter.most_common(limit)
        if count >= 3
    ]


def build_style_summary(rows: list[sqlite3.Row], phrases: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = [len(r["normalized_content"]) for r in rows if r["normalized_content"]]
    endings: Counter[str] = Counter()
    buckets = Counter({"1-5": 0, "6-15": 0, "16-40": 0, "41+": 0})
    question_count = 0
    exclaim_count = 0
    newline_count = 0
    bracket_count = 0
    for row in rows:
        text = row["normalized_content"].strip()
        if text:
            endings[text[-1]] += 1
            question_count += 1 if any(mark in text for mark in "？?") else 0
            exclaim_count += 1 if any(mark in text for mark in "！!") else 0
            newline_count += 1 if "\n" in text else 0
            bracket_count += 1 if text.startswith("[") else 0
            length = len(text)
            if length <= 5:
                buckets["1-5"] += 1
            elif length <= 15:
                buckets["6-15"] += 1
            elif length <= 40:
                buckets["16-40"] += 1
            else:
                buckets["41+"] += 1
    avg = round(sum(lengths) / len(lengths), 2) if lengths else 0
    total = len(lengths) or 1
    return {
        "average_self_message_length": avg,
        "length_buckets": dict(buckets),
        "question_ratio": round(question_count / total, 3),
        "exclamation_ratio": round(exclaim_count / total, 3),
        "multi_line_ratio": round(newline_count / total, 3),
        "bracket_message_ratio": round(bracket_count / total, 3),
        "top_sentence_endings": [
            {"ending": k, "count": v} for k, v in endings.most_common(12)
        ],
        "high_frequency_short_replies": phrases[:20],
        "heuristic": "历史本人文本以短句和即时回应为主；生成时优先贴近相似对话样本，不要把系统事件、表情包、戳一戳类功能消息当口头禅。",
    }


def build_style_fingerprint(rows: list[sqlite3.Row], phrases: list[dict[str, Any]]) -> dict[str, Any]:
    texts = [
        normalize_text(row["normalized_content"], max_chars=PROFILE_FINGERPRINT_SAMPLE_CHARS)
        for row in rows
        if normalize_text(row["normalized_content"], max_chars=PROFILE_FINGERPRINT_SAMPLE_CHARS) and not normalize_text(row["normalized_content"]).startswith("[")
    ]
    length_values = sorted(len(text) for text in texts)
    endings: Counter[str] = Counter()
    starters: Counter[str] = Counter()
    particles: Counter[str] = Counter()
    emoji_like = 0
    for text in texts:
        endings[text[-1:]] += 1
        starters[text[:2]] += 1
        for token in re.findall(r"(嗯呢|好哦|好呀|哈哈+|嘿嘿+|呜呜+|呃呃+|嘛|呀|哦|捏|罢了|算了)", text):
            particles[token] += 1
        if re.search(r"\[.*?\]|[😭😂🤣🥺😢😋😡]", text):
            emoji_like += 1
    total = len(texts) or 1
    return {
        "sample_size": len(texts),
        "length_percentiles": {
            "p50": percentile(length_values, 0.5),
            "p80": percentile(length_values, 0.8),
            "p95": percentile(length_values, 0.95),
        },
        "short_message_ratio_15": round(sum(1 for text in texts if len(text) <= 15) / total, 3),
        "very_short_ratio_5": round(sum(1 for text in texts if len(text) <= 5) / total, 3),
        "emoji_or_bracket_ratio": round(emoji_like / total, 3),
        "top_endings": [{"text": k, "count": v} for k, v in endings.most_common(12) if k],
        "top_starters": [{"text": k, "count": v} for k, v in starters.most_common(12) if k.strip()],
        "tone_particles": [{"text": k, "count": v} for k, v in particles.most_common(20)],
        "signature_short_replies": phrases[:30],
        "generation_rules": fingerprint_rules(length_values, texts, phrases),
    }


def percentile(values: list[int], ratio: float) -> int:
    if not values:
        return 0
    index = min(len(values) - 1, max(0, int(round((len(values) - 1) * ratio))))
    return int(values[index])


def fingerprint_rules(values: list[int], texts: list[str], phrases: list[dict[str, Any]]) -> list[str]:
    total = len(texts) or 1
    short_ratio = sum(1 for text in texts if len(text) <= 15) / total
    rules = []
    if short_ratio >= 0.55:
        rules.append("默认回复控制在 1-2 个即时通讯短句内，除非用户明确要求解释。")
    if percentile(values, 0.8) <= 40:
        rules.append("多数回复不要写成长段，复杂信息拆成几条短句更像本人。")
    if phrases:
        rules.append("口头禅只在语境自然时少量使用，不要每句硬塞。")
    rules.append("优先复用相似回复样本的节奏：先接住情绪，再给短判断或短行动。")
    rules.append("不知道的记忆自然含糊，避免报告式总结和确定性编造。")
    return rules


def relationship_memory(conn: sqlite3.Connection, limit: int = PROFILE_RELATIONSHIP_LIMIT) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT s.session_id, s.display_name AS session_name, s.nickname, s.remark,
               s.message_count,
               COUNT(cm.message_id) AS total_count,
               SUM(CASE WHEN speaker_role='self' THEN 1 ELSE 0 END) AS self_count,
               MIN(cm.create_time) AS min_time,
               MAX(cm.create_time) AS max_time
        FROM sessions s
        LEFT JOIN cleaned_messages cm ON cm.session_id = s.session_id
        GROUP BY s.session_id
        ORDER BY s.message_count DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [
        {
            "session_id": row["session_id"],
            "session_name": row["session_name"],
            "nickname": row["nickname"],
            "remark": row["remark"],
            "raw_message_count": row["message_count"],
            "total_cleaned_messages": row["total_count"] or 0,
            "self_cleaned_messages": row["self_count"] or 0,
            "time_range": {
                "start": timestamp_to_text(row["min_time"]),
                "end": timestamp_to_text(row["max_time"]),
            },
            "confidence": 0.7,
        }
        for row in rows
    ]


def refine_with_api(
    conn: sqlite3.Connection,
    profile: dict[str, Any],
    rows: list[sqlite3.Row],
    api_config: AIConfig,
) -> dict[str, Any]:
    samples = select_profile_samples(rows)
    reply_pairs = select_profile_reply_pairs(conn)
    prompt = {
        "task": "请基于本人历史发言样本和对话回复样本，提炼聊天语气、亲疏差异和可执行角色扮演规则，不要编造事实。返回 JSON。",
        "required_keys": list(DISTILLATION_KEYS),
        "local_profile_summary": {
            "stats": profile["data_stats"],
            "common_phrases": profile["common_phrases"][:30],
            "style_fingerprint": profile.get("style_fingerprint", {}),
        },
        "samples": samples,
        "reply_pairs": reply_pairs,
    }
    client = ChatCompletionClient(api_config)
    payload_json = fit_json_payload(prompt, max_chars=PROFILE_REFINE_PAYLOAD_CHARS)
    example_json = json.dumps(DISTILLATION_EXAMPLE, ensure_ascii=False, indent=2)
    result = client.complete(
        [
            {"role": "system", "content": render_prompt("profile.refine_system")},
            {
                "role": "user",
                "content": render_prompt(
                    "profile.refine_user",
                    {
                        "profile_payload_json": payload_json,
                        "profile_schema_example_json": example_json,
                    },
                ),
            },
        ],
        temperature=PROFILE_REFINE_TEMPERATURE,
        max_tokens=PROFILE_REFINE_MAX_TOKENS,
        top_p=PROFILE_REFINE_TOP_P,
        response_format={"type": "json_object"},
    )
    try:
        parsed = parse_json_from_text(result.content)
        return normalize_distillation(parsed, "ok")
    except LLMError as exc:
        repaired = repair_distillation_json(client, result.content, str(exc))
        if repaired is not None:
            return normalize_distillation(repaired, "repaired")
        return unparsed_distillation(result.content, str(exc))


def select_profile_samples(rows: list[sqlite3.Row], limit: int = PROFILE_SAMPLE_LIMIT) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    seen: set[str] = set()
    usable = [
        row
        for row in rows
        if 1 <= len(normalize_text(row["normalized_content"], max_chars=PROFILE_SAMPLE_TEXT_MAX_CHARS)) <= PROFILE_SAMPLE_TEXT_MAX_CHARS
        and not normalize_text(row["normalized_content"]).startswith("[")
    ]
    if not usable:
        return []
    positions = sorted(set([0, len(usable) - 1, *[int((len(usable) - 1) * ratio / 9) for ratio in range(1, 9)]]))
    seeded = [usable[index] for index in positions]
    recent = usable[-max(1, limit // 3):]
    by_session: dict[str, list[sqlite3.Row]] = {}
    for row in usable:
        by_session.setdefault(str(row["session_name"] or ""), []).append(row)
    diverse: list[sqlite3.Row] = []
    for _, session_rows in sorted(by_session.items(), key=lambda item: len(item[1]), reverse=True)[:30]:
        diverse.extend(session_rows[:2])
        diverse.extend(session_rows[-2:])
    for row in [*seeded, *diverse, *recent]:
        text = normalize_text(row["normalized_content"], max_chars=PROFILE_SAMPLE_TEXT_MAX_CHARS)
        if text in seen:
            continue
        seen.add(text)
        candidates.append(
            {
                "time": row["formatted_time"] or timestamp_to_text(row["create_time"]),
                "contact": normalize_text(row["session_name"], max_chars=PROFILE_SAMPLE_CONTACT_MAX_CHARS),
                "text": text,
            }
        )
        if len(candidates) >= limit:
            break
    return candidates


def parse_json_from_text(text: str) -> Any:
    try:
        return parse_any_json_from_text(text)
    except JSONExtractionError as exc:
        raise LLMError("蒸馏返回不是可解析 JSON") from exc


def is_profile_phrase(text: str) -> bool:
    value = normalize_text(text)
    if len(value) > 1:
        return True
    return is_meaningful_micro_text(value)
