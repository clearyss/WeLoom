from __future__ import annotations

import sqlite3

from .config import env_int
from .retrieval import search_messages, search_reply_examples


STYLE_EXAMPLE_LIMIT = env_int("WELOOM_STYLE_EXAMPLE_LIMIT", 10, minimum=1)
STYLE_SEARCH_MULTIPLIER = env_int("WELOOM_STYLE_SEARCH_MULTIPLIER", 2, minimum=1)
STYLE_LATEST_MULTIPLIER = env_int("WELOOM_STYLE_LATEST_MULTIPLIER", 3, minimum=1)


def style_examples(
    conn: sqlite3.Connection,
    query: str = "",
    limit: int = STYLE_EXAMPLE_LIMIT,
) -> list[str]:
    turn_responses = [
        item.response_text for item in search_reply_examples(conn, query, limit=limit)
    ]
    if len(turn_responses) >= limit:
        return turn_responses[:limit]
    related = [
        msg.content
        for msg in search_messages(conn, query, limit=limit * STYLE_SEARCH_MULTIPLIER)
        if msg.speaker_role == "self" and 1 <= len(msg.content) <= 120
    ]
    if len(related) >= limit:
        return related[:limit]
    rows = conn.execute(
        """
        SELECT normalized_content
        FROM cleaned_messages
        WHERE speaker_role='self'
          AND is_style_source=1
          AND length(normalized_content) BETWEEN 1 AND 120
        ORDER BY create_time DESC
        LIMIT ?
        """,
        (limit * STYLE_LATEST_MULTIPLIER,),
    ).fetchall()
    for row in rows:
        text = row["normalized_content"]
        if text not in related:
            related.append(text)
        if len(related) >= limit:
            break
    return related[:limit]
