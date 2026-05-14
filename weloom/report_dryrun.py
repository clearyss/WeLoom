from __future__ import annotations

import sqlite3
from typing import Any

from .report_budget import dynamic_chunk_max_tokens, dynamic_chunk_output_chars
from .report_transcript import build_transcript_chunks, load_session_messages


def build_dry_run(
    conn: sqlite3.Connection,
    sessions: list[sqlite3.Row],
    options: Any,
) -> dict[str, Any]:
    from .report_builder import contact_meta, report_path_for

    items = []
    total_chunks = 0
    direct_person_tasks = 0
    for session in sessions:
        rows = load_session_messages(conn, session["session_id"])
        chunks = build_transcript_chunks(rows, options.owner_name, options.target_chars, options.nontext_cap)
        direct_mode = len(chunks) == 1
        direct_person_tasks += 1 if direct_mode else 0
        total_chunks += 0 if direct_mode else len(chunks)
        meta = contact_meta(session)
        items.append(
            {
                "session_id": session["session_id"],
                "display_name": meta["display_name"],
                "messages": len(rows),
                "estimated_chunks": len(chunks),
                "report_mode": "direct" if direct_mode else "chunked",
                "chunk_output_chars": 0 if direct_mode else dynamic_chunk_output_chars(len(chunks)),
                "chunk_max_tokens": 0 if direct_mode else dynamic_chunk_max_tokens(options.chunk_max_tokens, len(chunks)),
                "report_file": str(report_path_for(options.reports_dir / "person_reports", session)),
            }
        )
    rounds = estimate_merge_rounds(len(sessions), options.group_size)
    return {
        "mode": "dry_run",
        "reports_dir": str(options.reports_dir),
        "sessions": len(sessions),
        "estimated_chunk_tasks": total_chunks,
        "estimated_direct_person_tasks": direct_person_tasks,
        "estimated_person_merge_tasks": len(sessions),
        "estimated_report_merge_tasks": sum(round_info["groups"] for round_info in rounds),
        "merge_strategy": "dynamic_context_pack_256k",
        "merge_estimate_note": "dry-run 尚无人物报告正文，融合任务数按兼容 group-size 粗估；实际运行会按上下文动态重算。",
        "merge_rounds": rounds,
        "items": items,
    }


def estimate_merge_rounds(count: int, group_size: int) -> list[dict[str, int]]:
    rounds = []
    current = count
    index = 1
    while current > 1:
        groups = (current + group_size - 1) // group_size
        rounds.append({"round": index, "inputs": current, "groups": groups})
        current = groups
        index += 1
    return rounds
