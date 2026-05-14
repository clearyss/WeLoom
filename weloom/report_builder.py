from __future__ import annotations

import json
import re
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import AIConfig, env_float, env_int, load_app_config
from .llm import ChatCompletionClient, LLMError
from .report_budget import (
    context_limited_max_tokens,
    dynamic_chunk_max_tokens,
    dynamic_chunk_output_chars,
    fit_group_to_context,
    pack_context_groups,
)
from .report_prompts import (
    build_person_direct_prompt,
    build_person_merge_prompt,
    build_reports_merge_prompt,
    build_self_chunk_prompt,
    load_analysis_system_prompt,
    load_original_prompt,
)
from .report_fallback import (
    build_fallback_chunk_card,
    build_fallback_merge_report,
    build_fallback_person_report,
)
from .report_manifest import build_report_index
from .report_transcript import build_transcript_chunks, load_session_messages
from .utils import normalize_text, sha256_file, sha256_text, timestamp_to_text, utc_now_iso, write_json


REJECTION_MARKERS = ("the request was rejected", "content filter", "considered high risk")
APP_DEFAULTS = load_app_config()
REPORT_TOP_P = env_float("WELOOM_REPORT_TOP_P", 0.9, minimum=0.0, maximum=1.0)
REPORT_FILENAME_DISPLAY_CHARS = env_int("WELOOM_REPORT_FILENAME_DISPLAY_CHARS", 60, minimum=1)
REPORT_META_VALUE_CHARS = env_int("WELOOM_REPORT_META_VALUE_CHARS", 80, minimum=1)


@dataclass(frozen=True)
class ReportBuildOptions:
    reports_dir: Path
    owner_name: str = APP_DEFAULTS.owner_name
    data_dir: Path | None = None
    db_path: Path | None = None
    prompt_path: Path | None = None
    target_chars: int = APP_DEFAULTS.report_target_chars
    group_size: int = APP_DEFAULTS.report_group_size
    nontext_cap: int = APP_DEFAULTS.report_nontext_cap
    max_tokens: int = APP_DEFAULTS.report_max_tokens
    chunk_max_tokens: int = APP_DEFAULTS.report_chunk_max_tokens
    temperature: float = APP_DEFAULTS.report_temperature
    force: bool = APP_DEFAULTS.report_force
    dry_run: bool = APP_DEFAULTS.report_dry_run
    allow_fallback: bool = APP_DEFAULTS.report_allow_fallback
    concurrency: int = APP_DEFAULTS.report_concurrency
    processes: int | None = APP_DEFAULTS.report_processes
    parallel_mode: str = APP_DEFAULTS.report_parallel_mode
    rpm_limit: int = APP_DEFAULTS.report_rpm_limit
    rate_window: float = APP_DEFAULTS.report_rate_window
    request_jitter: float = APP_DEFAULTS.report_request_jitter
    refresh_cache: bool = APP_DEFAULTS.report_refresh_cache
    disable_rate_limit: bool = APP_DEFAULTS.report_disable_rate_limit


def build_memory_reports(
    conn: sqlite3.Connection,
    api_config: AIConfig | None,
    options: ReportBuildOptions,
) -> dict[str, Any]:
    from .report_workflow import build_memory_reports_parallel

    return build_memory_reports_parallel(conn, api_config, options)

def validate_options(options: ReportBuildOptions) -> None:
    if options.target_chars <= 0:
        raise ValueError("--target-chars 必须大于 0")
    if options.group_size < 2:
        raise ValueError("--group-size 必须大于等于 2")
    if options.nontext_cap < 0:
        raise ValueError("--nontext-cap 不能小于 0")
    if options.max_tokens <= 0 or options.chunk_max_tokens <= 0:
        raise ValueError("max tokens 必须大于 0")
    if options.concurrency <= 0:
        raise ValueError("--concurrency 必须大于 0")
    if options.processes is not None and options.processes <= 0:
        raise ValueError("--processes 必须大于 0")
    if options.parallel_mode not in {"thread", "process"}:
        raise ValueError("--parallel-mode 只能是 thread 或 process")
    if options.rpm_limit < 0:
        raise ValueError("--rpm-limit 不能小于 0")
    if options.rate_window <= 0:
        raise ValueError("--rate-window 必须大于 0")
    if options.request_jitter < 0:
        raise ValueError("--request-jitter 不能小于 0")


def load_sessions(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT s.session_id, s.wxid, s.platform, s.source_account_id,
               s.nickname, s.remark, s.display_name,
               s.session_type, s.message_count, s.source_file, s.source_hash,
               COUNT(cm.message_id) AS cleaned_count,
               SUM(CASE WHEN cm.speaker_role='self' THEN 1 ELSE 0 END) AS self_count,
               MIN(cm.create_time) AS min_time,
               MAX(cm.create_time) AS max_time
        FROM sessions s
        LEFT JOIN cleaned_messages cm ON cm.session_id=s.session_id
        GROUP BY s.session_id
        ORDER BY s.message_count DESC, s.display_name
        """
    ).fetchall()


def build_person_report(
    conn: sqlite3.Connection,
    client: ChatCompletionClient,
    original_prompt: str,
    session: sqlite3.Row,
    options: ReportBuildOptions,
    person_dir: Path,
    work_dir: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    report_path = report_path_for(person_dir, session)
    error_path = report_path.with_suffix(".error.json")
    if report_path.exists() and not options.force:
        status = "fallback" if report_path.with_suffix(".fallback.json").exists() else "skipped"
        return person_result(session, report_path, status, error_path)
    contact = contact_meta(session)
    stats = build_session_stats(conn, session)
    rows = load_session_messages(conn, session["session_id"])
    chunks = build_transcript_chunks(rows, options.owner_name, options.target_chars, options.nontext_cap)
    chunk_cards: list[dict[str, str]] = []
    chunk_dir = work_dir / "person_chunks" / report_path.stem
    chunk_dir.mkdir(parents=True, exist_ok=True)
    try:
        if len(chunks) == 1:
            prompt = build_person_direct_prompt(
                options.owner_name,
                contact,
                stats,
                chunks[0],
                str(chunks[0]["transcript"]),
                original_prompt,
            )
            try:
                _, status = complete_cached(
                    client,
                    cache_dir,
                    prompt,
                    report_path,
                    error_path,
                    context_limited_max_tokens(prompt, options.max_tokens, load_analysis_system_prompt()),
                    options.temperature,
                    options.force,
                )
            except Exception as exc:
                if not options.allow_fallback:
                    raise
                chunk_cards = [
                    {
                        "chunk_id": str(chunks[0]["chunk_id"]),
                        "content": build_fallback_chunk_card(options.owner_name, contact, chunks[0], exc),
                    }
                ]
                content = build_fallback_person_report(options.owner_name, contact, stats, chunk_cards, exc)
                write_text(report_path, content)
                write_json(report_path.with_suffix(".fallback.json"), fallback_meta(exc))
                status = "fallback"
            if error_path.exists():
                error_path.unlink()
            return person_result(session, report_path, status, error_path, len(chunks))
        for chunk in chunks:
            output_char_limit = dynamic_chunk_output_chars(len(chunks))
            prompt = build_self_chunk_prompt(
                options.owner_name,
                contact,
                stats,
                chunk,
                str(chunk["transcript"]),
                original_prompt,
                output_char_limit=output_char_limit,
            )
            out = chunk_dir / f"{chunk['chunk_id']}.md"
            try:
                content, _ = complete_cached(
                    client,
                    cache_dir,
                    prompt,
                    out,
                    out.with_suffix(".error.json"),
                    context_limited_max_tokens(
                        prompt,
                        dynamic_chunk_max_tokens(options.chunk_max_tokens, len(chunks)),
                        load_analysis_system_prompt(),
                    ),
                    options.temperature,
                    options.force,
                )
            except Exception as exc:
                if not options.allow_fallback:
                    raise
                content = build_fallback_chunk_card(options.owner_name, contact, chunk, exc)
                write_text(out, content)
                write_json(out.with_suffix(".fallback.json"), fallback_meta(exc))
            chunk_cards.append({"chunk_id": str(chunk["chunk_id"]), "content": content})
        merge_prompt = build_person_merge_prompt(options.owner_name, contact, stats, chunk_cards, original_prompt)
        try:
            _, status = complete_cached(
                client,
                cache_dir,
                merge_prompt,
                report_path,
                error_path,
                context_limited_max_tokens(merge_prompt, options.max_tokens, load_analysis_system_prompt()),
                options.temperature,
                options.force,
            )
        except Exception as exc:
            if not options.allow_fallback:
                raise
            content = build_fallback_person_report(options.owner_name, contact, stats, chunk_cards, exc)
            write_text(report_path, content)
            write_json(report_path.with_suffix(".fallback.json"), fallback_meta(exc))
            status = "fallback"
        if error_path.exists():
            error_path.unlink()
        return person_result(session, report_path, status, error_path, len(chunks))
    except Exception as exc:
        write_json(error_path, {"status": "error", "type": type(exc).__name__, "message": str(exc), "generated_at": utc_now_iso()})
        return person_result(session, report_path, "error", error_path, len(chunks), str(exc))


def build_merge_tree(
    client: ChatCompletionClient,
    original_prompt: str,
    person_results: list[dict[str, Any]],
    options: ReportBuildOptions,
    reports_dir: Path,
    cache_dir: Path,
    main_report: Path,
) -> list[dict[str, Any]]:
    current = [
        {
            "title": item["display_name"],
            "path": item["report_path"],
            "content": Path(item["report_path"]).read_text(encoding="utf-8"),
        }
        for item in person_results
    ]
    rounds: list[dict[str, Any]] = []
    round_index = 1
    while len(current) > 1:
        round_dir = reports_dir / "merge_rounds" / f"round_{round_index:02d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        next_items = []
        system_prompt = load_analysis_system_prompt()
        groups = pack_context_groups(
            current,
            lambda group: build_reports_merge_prompt(options.owner_name, f"round_{round_index:02d}_planning", group, original_prompt),
            options.max_tokens,
            system_prompt,
            min_group_size=2,
        )
        outputs = []
        for group_index, group in enumerate(groups, start=1):
            out = round_dir / f"group_{group_index:03d}.md"
            title = f"round_{round_index:02d}_group_{group_index:03d}"
            fitted_group = fit_group_to_context(
                group,
                lambda values, merge_title=title: build_reports_merge_prompt(options.owner_name, merge_title, values, original_prompt),
                options.max_tokens,
                system_prompt,
            )
            prompt = build_reports_merge_prompt(options.owner_name, title, fitted_group, original_prompt)
            try:
                content, status = complete_cached(
                    client,
                    cache_dir,
                    prompt,
                    out,
                    out.with_suffix(".error.json"),
                    context_limited_max_tokens(prompt, options.max_tokens, system_prompt),
                    options.temperature,
                    options.force,
                )
            except Exception as exc:
                if not options.allow_fallback:
                    raise
                content = build_fallback_merge_report(options.owner_name, title, fitted_group, exc)
                write_text(out, content)
                write_json(out.with_suffix(".fallback.json"), fallback_meta(exc))
                status = "fallback"
            next_items.append({"title": title, "path": str(out.resolve()), "content": content})
            outputs.append({"path": str(out.resolve()), "status": status, "inputs": [item["path"] for item in fitted_group]})
        rounds.append({"round": round_index, "groups": outputs})
        current = next_items
        round_index += 1
    if current:
        final_path = Path(current[0]["path"])
        if final_path.resolve() != main_report.resolve() or options.force or not main_report.exists():
            main_report.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(final_path, main_report)
    return rounds


def complete_cached(
    client: ChatCompletionClient,
    cache_dir: Path,
    prompt: str,
    output_path: Path,
    error_path: Path,
    max_tokens: int,
    temperature: float,
    force: bool,
) -> tuple[str, str]:
    if output_path.exists() and not force:
        status = "fallback" if output_path.with_suffix(".fallback.json").exists() else "skipped"
        return output_path.read_text(encoding="utf-8"), status
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = request_cache_key(client.config, prompt, max_tokens, temperature)
    cache_path = cache_dir / f"{cache_key}.json"
    if cache_path.exists() and not force:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        content = str(cached.get("content", ""))
        if content.strip():
            write_text(output_path, content)
            if error_path.exists():
                error_path.unlink()
            return content, "cached"
    result = client.complete(
        [
            {"role": "system", "content": load_analysis_system_prompt()},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=REPORT_TOP_P,
    )
    content = normalize_text(result.content)
    if not content:
        raise LLMError("API 返回空报告")
    if any(marker in content.lower() for marker in REJECTION_MARKERS):
        raise LLMError(f"API 返回拒绝内容：{content[:200]}")
    write_text(output_path, content)
    write_json(cache_path, {"created_at": utc_now_iso(), "content": content, "raw": result.raw})
    if error_path.exists():
        error_path.unlink()
    return content, "ok"


def request_cache_key(config: AIConfig, prompt: str, max_tokens: int, temperature: float) -> str:
    payload = {
        "api_url": config.api_url,
        "model": config.model,
        "reasoning_effort": config.reasoning_effort,
        "use_max_completion_tokens": config.use_max_completion_tokens,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "system": load_analysis_system_prompt(),
        "prompt": prompt,
    }
    return sha256_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def contact_meta(session: sqlite3.Row) -> dict[str, Any]:
    source_account_id = row_value(session, "source_account_id") or row_value(session, "wxid")
    aliases = unique_values([session["display_name"], session["nickname"], session["remark"]])
    display = aliases[0] if aliases else "未命名会话"
    return {
        "session_id": session["session_id"],
        "platform": row_value(session, "platform") or "legacy",
        "display_name": display,
        "aliases": aliases[1:],
        "source_id_hash": sha256_text(str(source_account_id), 12) if source_account_id else "",
        "session_type": session["session_type"],
        "source_file": session["source_file"],
        "raw_message_count": int(session["message_count"] or 0),
        "cleaned_message_count": int(session["cleaned_count"] or 0),
        "self_cleaned_message_count": int(session["self_count"] or 0),
        "time_range": {
            "start": timestamp_to_text(session["min_time"]),
            "end": timestamp_to_text(session["max_time"]),
        },
    }


def unique_values(values: list[Any]) -> list[str]:
    out = []
    for value in values:
        text = normalize_text(value, max_chars=REPORT_META_VALUE_CHARS)
        if text and text not in out:
            out.append(text)
    return out


def row_value(row: sqlite3.Row, key: str) -> Any:
    return row[key] if key in row.keys() else ""


def build_session_stats(conn: sqlite3.Connection, session: sqlite3.Row) -> dict[str, Any]:
    session_id = session["session_id"]
    msg_types = rows_to_counts(conn.execute("SELECT msg_type AS key, COUNT(*) AS value FROM messages WHERE session_id=? GROUP BY msg_type ORDER BY value DESC", (session_id,)).fetchall())
    content_kinds = rows_to_counts(conn.execute("SELECT content_kind AS key, COUNT(*) AS value FROM cleaned_messages WHERE session_id=? GROUP BY content_kind ORDER BY value DESC", (session_id,)).fetchall())
    roles = rows_to_counts(conn.execute("SELECT speaker_role AS key, COUNT(*) AS value FROM cleaned_messages WHERE session_id=? GROUP BY speaker_role ORDER BY value DESC", (session_id,)).fetchall())
    length_row = conn.execute(
        """
        SELECT AVG(length(normalized_content)) AS avg_len,
               MAX(length(normalized_content)) AS max_len,
               SUM(CASE WHEN speaker_role='self' AND length(normalized_content)<=15 THEN 1 ELSE 0 END) AS short_self
        FROM cleaned_messages WHERE session_id=?
        """,
        (session_id,),
    ).fetchone()
    return {
        "message_types": msg_types,
        "content_kinds": content_kinds,
        "roles": roles,
        "avg_cleaned_length": round(float(length_row["avg_len"] or 0), 2),
        "max_cleaned_length": int(length_row["max_len"] or 0),
        "self_short_message_count": int(length_row["short_self"] or 0),
    }


def rows_to_counts(rows: list[sqlite3.Row]) -> dict[str, int]:
    return {str(row["key"] or ""): int(row["value"] or 0) for row in rows}


def report_path_for(person_dir: Path, session: sqlite3.Row) -> Path:
    display = contact_meta(session)["display_name"]
    name = safe_filename(display)[:REPORT_FILENAME_DISPLAY_CHARS] or "未命名会话"
    return person_dir / f"{name}_{session['session_id'][:8]}.md"


def safe_filename(text: str) -> str:
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", text)
    text = re.sub(r"\s+", " ", text).strip(" .")
    return text or "report"


def person_result(
    session: sqlite3.Row,
    report_path: Path,
    status: str,
    error_path: Path,
    chunk_count: int = 0,
    error: str | None = None,
) -> dict[str, Any]:
    meta = contact_meta(session)
    result = {
        **meta,
        "status": status,
        "report_path": str(report_path.resolve()),
        "report_hash": sha256_file(report_path) if report_path.exists() else "",
        "report_bytes": report_path.stat().st_size if report_path.exists() else 0,
        "error_path": str(error_path.resolve()) if status == "error" and error_path.exists() else "",
        "chunk_count": chunk_count,
    }
    if error:
        result["error"] = error
    return result


def fallback_meta(exc: Exception) -> dict[str, Any]:
    return {
        "status": "fallback",
        "type": type(exc).__name__,
        "message": str(exc),
        "generated_at": utc_now_iso(),
    }


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8", newline="\n")
