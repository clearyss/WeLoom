from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import env_int, load_app_config
from .utils import normalize_text


APP_DEFAULTS = load_app_config()
EXPORT_PROMPT_MAX_CHARS = env_int("WELOOM_EXPORT_PROMPT_MAX_CHARS", 1600, minimum=1)
EXPORT_RESPONSE_MAX_CHARS = env_int("WELOOM_EXPORT_RESPONSE_MAX_CHARS", 900, minimum=1)
EXPORT_CONTEXT_MAX_CHARS = env_int("WELOOM_EXPORT_CONTEXT_MAX_CHARS", 900, minimum=1)


@dataclass
class ExportStats:
    rows_seen: int = 0
    rows_written: int = 0
    output_path: str = ""


def export_reply_dataset(
    conn: sqlite3.Connection,
    out_path: Path,
    owner_name: str = APP_DEFAULTS.owner_name,
    limit: int = APP_DEFAULTS.export_limit,
    min_quality: float = APP_DEFAULTS.export_min_quality,
) -> ExportStats:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sql = """
        SELECT turn_id, session_id, create_time, formatted_time, session_name,
               prompt_text, response_text, context_text, quality_score
        FROM conversation_turns
        WHERE quality_score >= ?
        ORDER BY quality_score DESC, create_time DESC
    """
    params: list[Any] = [min_quality]
    if limit > 0:
        sql += " LIMIT ?"
        params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    stats = ExportStats(rows_seen=len(rows), output_path=str(out_path))
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            item = build_training_item(row, owner_name)
            if not item:
                continue
            f.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")))
            f.write("\n")
            stats.rows_written += 1
    return stats


def build_training_item(row: sqlite3.Row, owner_name: str) -> dict[str, Any] | None:
    prompt = normalize_text(row["prompt_text"], max_chars=EXPORT_PROMPT_MAX_CHARS)
    response = normalize_text(row["response_text"], max_chars=EXPORT_RESPONSE_MAX_CHARS)
    context = normalize_text(row["context_text"], max_chars=EXPORT_CONTEXT_MAX_CHARS)
    if len(prompt) < 2 or len(response) < 2:
        return None
    user_content = prompt if not context else f"【前文】\n{context}\n\n【对方】\n{prompt}"
    return {
        "messages": [
            {
                "role": "system",
                "content": f"你是“{owner_name}”，请用本人历史聊天语气自然回复。",
            },
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": response},
        ],
        "metadata": {
            "turn_id": row["turn_id"],
            "session_id": row["session_id"],
            "session_name": row["session_name"],
            "formatted_time": row["formatted_time"],
            "quality_score": row["quality_score"],
        },
    }
