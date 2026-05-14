from __future__ import annotations

import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import AIConfig
from .parallel_llm import (
    CompletionResult,
    CompletionTask,
    run_parallel_completions,
)
from .report_budget import (
    context_limited_max_tokens,
    dynamic_chunk_max_tokens,
    dynamic_chunk_output_chars,
    fit_group_to_context,
    pack_context_groups,
)
from .prompt_cache import warm_chunk_prompt_cache_if_useful
from .progress import VisualProgress
from .report_parallel_options import (
    error_meta,
    parallel_mode,
    parallel_options,
    parallel_summary,
    worker_count,
)
from .report_fallback import (
    build_fallback_chunk_card,
    build_fallback_merge_report,
    build_fallback_person_report,
)
from .report_persona import build_persona_profile_parallel
from .report_indexer import rebuild_report_knowledge
from .report_prompts import (
    build_person_direct_prompt,
    build_person_merge_prompt,
    build_reports_merge_prompt,
    build_self_chunk_prompt,
    load_analysis_system_prompt,
    load_original_prompt,
)
from .report_transcript import build_transcript_chunks, load_session_messages
from .utils import utc_now_iso, write_json


@dataclass
class PreparedPerson:
    session: sqlite3.Row
    report_path: Path
    error_path: Path
    contact: dict[str, Any]
    stats: dict[str, Any]
    chunks: list[dict[str, Any]]
    chunk_dir: Path
    chunk_tasks: list[CompletionTask]
    direct_task: CompletionTask | None = None
    skipped: bool = False


def build_memory_reports_parallel(
    conn: sqlite3.Connection,
    api_config: AIConfig | None,
    options: Any,
) -> dict[str, Any]:
    from .report_builder import load_sessions, validate_options
    from .report_dryrun import build_dry_run

    validate_options(options)
    sessions = load_sessions(conn)
    progress = VisualProgress(enabled=not options.dry_run)
    if options.dry_run:
        result = build_dry_run(conn, sessions, options)
        result["parallel"] = parallel_summary(options)
        return result
    if api_config is None or not api_config.has_key:
        raise ValueError("生成报告需要可用的 AI_API_KEY")
    paths = prepare_report_dirs(options.reports_dir)
    original_prompt = load_original_prompt(options.prompt_path)
    progress.stage("准备报告任务", f"联系人 {len(sessions)} 个，并发 {worker_count(options)}，模式 {parallel_mode(options)}")
    prepared = prepare_people(conn, sessions, original_prompt, options, paths)
    chunk_results = run_chunk_phase(prepared, api_config, options, progress)
    person_tasks, person_results = build_person_merge_tasks(prepared, chunk_results, original_prompt, options, paths)
    person_results.extend(run_person_phase(person_tasks, prepared, api_config, options, progress))
    person_results = sort_person_results(person_results, sessions)
    ok_reports = [
        item
        for item in person_results
        if item["status"] in {"ok", "cached", "skipped", "fallback"} and Path(item["report_path"]).exists()
    ]
    merge_rounds: list[dict[str, Any]] = []
    main_report = options.reports_dir / "main_report.md"
    if len(ok_reports) == len(sessions):
        merge_rounds = build_merge_tree_parallel(api_config, original_prompt, ok_reports, options, paths, main_report, progress)
    else:
        progress.warn(f"人物报告未全部完成：{len(ok_reports)}/{len(sessions)}，跳过主报告融合。")
    persona_profile = build_persona_profile_parallel(api_config, ok_reports, main_report, options, paths, progress) if ok_reports else {}
    from .report_builder import build_report_index

    index = build_report_index(options, sessions, person_results, merge_rounds, main_report, persona_profile)
    write_json(options.reports_dir / "report_index.json", index)
    report_index_stats = rebuild_report_knowledge(conn, options.reports_dir, index)
    progress.done(
        f"报告生成完成：人物 {len(ok_reports)}/{len(sessions)}，知识库切块 {report_index_stats.report_chunks}"
    )
    return {
        "status": "ok" if len(ok_reports) == len(sessions) and main_report.exists() else "partial",
        "reports_dir": str(options.reports_dir.resolve()),
        "sessions": len(sessions),
        "person_reports_ok": len(ok_reports),
        "main_report": str(main_report.resolve()),
        "index": str((options.reports_dir / "report_index.json").resolve()),
        "merge_rounds": len(merge_rounds),
        "persona_profile": persona_profile,
        "report_knowledge": {
            "chunks": report_index_stats.report_chunks,
            "terms": report_index_stats.report_terms,
            "fts_rows": report_index_stats.report_fts_rows,
            "fts_available": report_index_stats.report_fts_available,
            "indexed_files": report_index_stats.indexed_files,
        },
        "parallel": parallel_summary(options),
        "errors": [item for item in person_results if item["status"] == "error"],
    }


def prepare_report_dirs(reports_dir: Path) -> dict[str, Path]:
    paths = {
        "reports": reports_dir,
        "person": reports_dir / "person_reports",
        "work": reports_dir / "work",
        "cache": reports_dir / ".api_cache",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def prepare_people(
    conn: sqlite3.Connection,
    sessions: list[sqlite3.Row],
    original_prompt: str,
    options: Any,
    paths: dict[str, Path],
) -> list[PreparedPerson]:
    from .report_builder import build_session_stats, contact_meta, report_path_for

    prepared: list[PreparedPerson] = []
    system_prompt = load_analysis_system_prompt()
    for session in sessions:
        report_path = report_path_for(paths["person"], session)
        error_path = report_path.with_suffix(".error.json")
        contact = contact_meta(session)
        stats = build_session_stats(conn, session)
        if report_path.exists() and not options.force:
            if error_path.exists():
                error_path.unlink()
            item = PreparedPerson(session, report_path, error_path, contact, stats, [], paths["work"], [], None, True)
            prepared.append(item)
            continue
        rows = load_session_messages(conn, session["session_id"])
        chunks = build_transcript_chunks(rows, options.owner_name, options.target_chars, options.nontext_cap)
        chunk_dir = paths["work"] / "person_chunks" / report_path.stem
        chunk_dir.mkdir(parents=True, exist_ok=True)
        tasks: list[CompletionTask] = []
        direct_task: CompletionTask | None = None
        if len(chunks) == 1:
            chunk = chunks[0]
            prompt = build_person_direct_prompt(
                options.owner_name,
                contact,
                stats,
                chunk,
                str(chunk["transcript"]),
                original_prompt,
            )
            direct_task = CompletionTask(
                task_id=f"{session['session_id']}::person",
                prompt=prompt,
                output_path=report_path,
                error_path=error_path,
                cache_dir=paths["cache"],
                max_tokens=context_limited_max_tokens(prompt, options.max_tokens, system_prompt),
                temperature=options.temperature,
            )
        chunk_source = [] if direct_task is not None else chunks
        for chunk in chunk_source:
            chunk_count = len(chunks)
            output_char_limit = dynamic_chunk_output_chars(chunk_count)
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
            tasks.append(
                CompletionTask(
                    task_id=f"{session['session_id']}::{chunk['chunk_id']}",
                    prompt=prompt,
                    output_path=out,
                    error_path=out.with_suffix(".error.json"),
                    cache_dir=paths["cache"],
                    max_tokens=context_limited_max_tokens(
                        prompt,
                        dynamic_chunk_max_tokens(options.chunk_max_tokens, chunk_count),
                        system_prompt,
                    ),
                    temperature=options.temperature,
                )
            )
        prepared.append(PreparedPerson(session, report_path, error_path, contact, stats, chunks, chunk_dir, tasks, direct_task))
    return prepared


def run_chunk_phase(
    prepared: list[PreparedPerson],
    api_config: AIConfig,
    options: Any,
    progress: VisualProgress,
) -> dict[str, CompletionResult]:
    tasks = [task for item in prepared for task in item.chunk_tasks]
    if not tasks:
        progress.info("所有分块报告已存在，跳过分块 API 请求。")
        return {}
    progress.stage("生成分块报告", f"任务 {len(tasks)} 个")
    done = 0

    def on_result(result: CompletionResult) -> None:
        nonlocal done
        done += 1
        progress.advance("分块报告", done, len(tasks), f"{result.task_id} → {result.status}")

    system_prompt = load_analysis_system_prompt()
    completion_options = parallel_options(options)
    try:
        message = warm_chunk_prompt_cache_if_useful(tasks, api_config, system_prompt, completion_options)
        if message:
            progress.info(message)
    except Exception as exc:
        progress.info(f"模型上下文缓存预热跳过：{type(exc).__name__}")
    results = run_parallel_completions(tasks, api_config, system_prompt, completion_options, on_result)
    return {item.task_id: item for item in results}


def build_person_merge_tasks(
    prepared: list[PreparedPerson],
    chunk_results: dict[str, CompletionResult],
    original_prompt: str,
    options: Any,
    paths: dict[str, Path],
) -> tuple[list[CompletionTask], list[dict[str, Any]]]:
    from .report_builder import fallback_meta, person_result, write_text

    tasks: list[CompletionTask] = []
    results: list[dict[str, Any]] = []
    system_prompt = load_analysis_system_prompt()
    for item in prepared:
        if item.skipped:
            chunk_count = count_existing_chunks(item.report_path, paths["work"])
            status = "fallback" if item.report_path.with_suffix(".fallback.json").exists() else "skipped"
            results.append(person_result(item.session, item.report_path, status, item.error_path, chunk_count))
            continue
        if item.direct_task is not None:
            tasks.append(item.direct_task)
            continue
        chunk_cards: list[dict[str, str]] = []
        fallback_used = False
        failed = False
        for chunk, task in zip(item.chunks, item.chunk_tasks):
            result = chunk_results.get(task.task_id)
            if result is None:
                failed = True
                continue
            content = result.content
            if result.status == "error":
                if not options.allow_fallback:
                    write_json(item.error_path, error_meta(result.error))
                    results.append(person_result(item.session, item.report_path, "error", item.error_path, len(item.chunks), result.error))
                    failed = True
                    break
                content = build_fallback_chunk_card(options.owner_name, item.contact, chunk, RuntimeError(result.error))
                write_text(task.output_path, content)
                write_json(task.output_path.with_suffix(".fallback.json"), fallback_meta(RuntimeError(result.error)))
                if task.error_path.exists():
                    task.error_path.unlink()
                fallback_used = True
            elif task.output_path.with_suffix(".fallback.json").exists():
                fallback_used = True
            chunk_cards.append({"chunk_id": str(chunk["chunk_id"]), "content": content})
        if failed:
            continue
        prompt = build_person_merge_prompt(options.owner_name, item.contact, item.stats, chunk_cards, original_prompt)
        task = CompletionTask(
            task_id=f"{item.session['session_id']}::person",
            prompt=prompt,
            output_path=item.report_path,
            error_path=item.error_path,
            cache_dir=paths["cache"],
            max_tokens=context_limited_max_tokens(prompt, options.max_tokens, system_prompt),
            temperature=options.temperature,
        )
        tasks.append(task)
        if fallback_used:
            task.output_path.with_suffix(".chunk_fallback.flag").write_text("1", encoding="utf-8")
    return tasks, results


def run_person_phase(
    tasks: list[CompletionTask],
    prepared: list[PreparedPerson],
    api_config: AIConfig,
    options: Any,
    progress: VisualProgress,
) -> list[dict[str, Any]]:
    from .report_builder import fallback_meta, person_result, write_text

    if not tasks:
        return []
    progress.stage("融合人物报告", f"任务 {len(tasks)} 个")
    by_task = {f"{item.session['session_id']}::person": item for item in prepared}
    done = 0

    def on_result(result: CompletionResult) -> None:
        nonlocal done
        done += 1
        progress.advance("人物报告", done, len(tasks), f"{result.task_id} → {result.status}")

    completions = run_parallel_completions(tasks, api_config, load_analysis_system_prompt(), parallel_options(options), on_result)
    results: list[dict[str, Any]] = []
    for result in completions:
        item = by_task[result.task_id]
        status = result.status
        fallback_flag = item.report_path.with_suffix(".chunk_fallback.flag")
        if result.status == "error":
            if not options.allow_fallback:
                results.append(person_result(item.session, item.report_path, "error", item.error_path, len(item.chunks), result.error))
                continue
            chunk_cards = read_chunk_cards(item)
            if item.direct_task is not None and item.chunks and not any(card.get("content") for card in chunk_cards):
                chunk_cards = [
                    {
                        "chunk_id": str(item.chunks[0].get("chunk_id", "chunk_001")),
                        "content": build_fallback_chunk_card(options.owner_name, item.contact, item.chunks[0], RuntimeError(result.error)),
                    }
                ]
            content = build_fallback_person_report(options.owner_name, item.contact, item.stats, chunk_cards, RuntimeError(result.error))
            write_text(item.report_path, content)
            write_json(item.report_path.with_suffix(".fallback.json"), fallback_meta(RuntimeError(result.error)))
            status = "fallback"
        if fallback_flag.exists():
            fallback_flag.unlink()
            if status in {"ok", "cached", "skipped"}:
                status = "fallback"
        if item.error_path.exists() and status != "error":
            item.error_path.unlink()
        results.append(person_result(item.session, item.report_path, status, item.error_path, len(item.chunks)))
    return results


def build_merge_tree_parallel(
    api_config: AIConfig,
    original_prompt: str,
    person_results: list[dict[str, Any]],
    options: Any,
    paths: dict[str, Path],
    main_report: Path,
    progress: VisualProgress,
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
        round_dir = options.reports_dir / "merge_rounds" / f"round_{round_index:02d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        system_prompt = load_analysis_system_prompt()
        groups = pack_context_groups(
            current,
            lambda group: build_reports_merge_prompt(options.owner_name, f"round_{round_index:02d}_planning", group, original_prompt),
            options.max_tokens,
            system_prompt,
            min_group_size=2,
        )
        tasks: list[CompletionTask] = []
        task_groups: dict[str, list[dict[str, Any]]] = {}
        for group_index, group in enumerate(groups, start=1):
            title = f"round_{round_index:02d}_group_{group_index:03d}"
            out = round_dir / f"group_{group_index:03d}.md"
            fitted_group = fit_group_to_context(
                group,
                lambda values, merge_title=title: build_reports_merge_prompt(options.owner_name, merge_title, values, original_prompt),
                options.max_tokens,
                system_prompt,
            )
            prompt = build_reports_merge_prompt(options.owner_name, title, fitted_group, original_prompt)
            task = CompletionTask(
                task_id=title,
                prompt=prompt,
                output_path=out,
                error_path=out.with_suffix(".error.json"),
                cache_dir=paths["cache"],
                max_tokens=context_limited_max_tokens(prompt, options.max_tokens, system_prompt),
                temperature=options.temperature,
            )
            tasks.append(task)
            task_groups[title] = fitted_group
        progress.stage(f"融合主报告第 {round_index} 轮", f"动态分组 {len(tasks)} 个")
        done = 0

        def on_result(result: CompletionResult) -> None:
            nonlocal done
            done += 1
            progress.advance("主报告融合", done, len(tasks), f"{result.task_id} → {result.status}")

        completions = run_parallel_completions(tasks, api_config, system_prompt, parallel_options(options), on_result)
        next_items = []
        outputs = []
        for result in sorted(completions, key=lambda item: item.task_id):
            group = task_groups[result.task_id]
            out = Path(result.output_path)
            status = result.status
            content = result.content
            if result.status == "error":
                if not options.allow_fallback:
                    raise RuntimeError(result.error)
                content = build_fallback_merge_report(options.owner_name, result.task_id, group, RuntimeError(result.error))
                out.write_text(content.strip() + "\n", encoding="utf-8", newline="\n")
                write_json(out.with_suffix(".fallback.json"), {"status": "fallback", "message": result.error, "generated_at": utc_now_iso()})
                if out.with_suffix(".error.json").exists():
                    out.with_suffix(".error.json").unlink()
                status = "fallback"
            elif out.with_suffix(".fallback.json").exists():
                status = "fallback"
            next_items.append({"title": result.task_id, "path": str(out.resolve()), "content": content})
            outputs.append({"path": str(out.resolve()), "status": status, "inputs": [item["path"] for item in group]})
        rounds.append({"round": round_index, "groups": outputs})
        current = next_items
        round_index += 1
    if current:
        final_path = Path(current[0]["path"])
        if final_path.resolve() != main_report.resolve() or options.force or not main_report.exists():
            main_report.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(final_path, main_report)
    return rounds


def read_chunk_cards(item: PreparedPerson) -> list[dict[str, str]]:
    cards: list[dict[str, str]] = []
    for chunk in item.chunks:
        path = item.chunk_dir / f"{chunk['chunk_id']}.md"
        content = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        cards.append({"chunk_id": str(chunk["chunk_id"]), "content": content})
    return cards


def count_existing_chunks(report_path: Path, work_dir: Path) -> int:
    chunk_dir = work_dir / "person_chunks" / report_path.stem
    if not chunk_dir.exists():
        return 0
    return len(list(chunk_dir.glob("chunk_*.md")))


def sort_person_results(results: list[dict[str, Any]], sessions: list[sqlite3.Row]) -> list[dict[str, Any]]:
    order = {session["session_id"]: index for index, session in enumerate(sessions)}
    return sorted(results, key=lambda item: order.get(str(item.get("session_id", "")), 10**9))
