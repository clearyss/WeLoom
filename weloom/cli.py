from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from .chat import ChatRuntime
from .cleaning import rebuild_cleaned_messages
from .config import ConfigError, env_float, env_int, load_ai_config, load_app_config
from .contacts import mask_sensitive_text, search_contacts, volume_label
from .database import connect, init_db
from .dataset import export_reply_dataset
from .importer import import_directory
from .indexing import rebuild_index
from .inspectors import inspect_database
from .llm import ChatCompletionClient, LLMError
from .prompt_manager import render_prompt
from .profile import build_profile, save_profile
from .report_builder import ReportBuildOptions, build_memory_reports
from .report_doctor import inspect_reports
from .report_indexer import rebuild_report_knowledge
from .report_retrieval import search_report_chunks
from .retrieval import search_messages, search_reply_examples
from .ranking import analyze_query
from .utils import write_json


DOCTOR_PROBE_MAX_TOKENS = env_int("WELOOM_DOCTOR_PROBE_MAX_TOKENS", 64, minimum=1)
DOCTOR_PROBE_TEMPERATURE = env_float("WELOOM_DOCTOR_PROBE_TEMPERATURE", 0.0, minimum=0.0)
QUERY_OUTPUT_MESSAGE_CHARS = env_int("WELOOM_QUERY_OUTPUT_MESSAGE_CHARS", 120, minimum=1)
QUERY_OUTPUT_REPORT_SNIPPET_CHARS = env_int("WELOOM_QUERY_OUTPUT_REPORT_SNIPPET_CHARS", 120, minimum=1)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError, sqlite3.Error, LLMError) as exc:
        print(f"执行失败：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已退出。")
        return 130


def build_parser() -> argparse.ArgumentParser:
    defaults = load_app_config()
    parser = argparse.ArgumentParser(prog="python -m weloom")
    parser.add_argument("--db", default=defaults.db_path, help="SQLite 数据库路径")
    parser.add_argument("--owner-name", default=defaults.owner_name, help="本人昵称")
    sub = parser.add_subparsers(dest="command", required=True)

    p_import = sub.add_parser("import", help="导入 data 目录中的聊天记录 JSON")
    add_common_runtime_args(p_import)
    p_import.add_argument("--data-dir", default=defaults.data_dir, help="聊天记录 JSON 目录")
    p_import.set_defaults(func=cmd_import)

    p_build = sub.add_parser("build", help="一键导入、清洗、索引并生成画像")
    add_common_runtime_args(p_build)
    p_build.add_argument("--data-dir", default=defaults.data_dir, help="聊天记录 JSON 目录")
    p_build.add_argument("--profile-out", default=defaults.profile_path, help="画像输出路径")
    p_build.add_argument("--env-file", default=defaults.env_file, help="环境变量文件")
    p_build.add_argument("--use-api", action="store_true", help="调用外部模型辅助蒸馏")
    p_build.set_defaults(func=cmd_build)

    p_index = sub.add_parser("index", help="重建清洗表、词项索引和全文索引")
    add_common_runtime_args(p_index)
    p_index.add_argument("--no-clean", action="store_true", help="只重建 FTS，不重建清洗表")
    p_index.add_argument("--reports-dir", default=defaults.reports_dir, help="长期报告目录；同步主报告、人物报告、分块报告到知识库")
    p_index.add_argument("--skip-reports", action="store_true", help="只索引聊天消息，不索引报告知识库")
    p_index.set_defaults(func=cmd_index)

    p_distill = sub.add_parser("distill", help="生成本地人格画像 profile.json")
    add_common_runtime_args(p_distill)
    p_distill.add_argument("--out", default=defaults.profile_path, help="画像输出路径")
    p_distill.add_argument("--use-api", action="store_true", help="调用外部模型辅助蒸馏")
    p_distill.add_argument("--env-file", default=defaults.env_file, help="环境变量文件")
    p_distill.set_defaults(func=cmd_distill)

    p_analyze = sub.add_parser("analyze", help="生成联系人报告与长期主报告")
    add_common_runtime_args(p_analyze)
    p_analyze.add_argument("--data-dir", default=defaults.data_dir, help="聊天记录 JSON 目录")
    p_analyze.add_argument("--out-dir", default=defaults.reports_dir, help="报告输出目录")
    p_analyze.add_argument("--env-file", default=defaults.env_file, help="环境变量文件")
    p_analyze.add_argument("--prompt", default=None, help="可选：覆盖默认原始分析提示词")
    p_analyze.add_argument("--target-chars", type=int, default=defaults.report_target_chars, help="每个聊天分块目标字符数")
    p_analyze.add_argument("--group-size", type=int, default=defaults.report_group_size, help="兼容参数；主报告融合会优先按上下文动态分组")
    p_analyze.add_argument("--nontext-cap", type=int, default=defaults.report_nontext_cap, help="非文本消息摘要最大字符数")
    p_analyze.add_argument("--max-tokens", type=int, default=defaults.report_max_tokens, help="人物/融合报告输出 token 预算")
    p_analyze.add_argument("--chunk-max-tokens", type=int, default=defaults.report_chunk_max_tokens, help="分块卡片基础输出 token 预算")
    p_analyze.add_argument("--temperature", type=float, default=defaults.report_temperature)
    p_analyze.add_argument("--force", action="store_true", default=defaults.report_force, help="忽略已有报告和缓存输出，重新生成")
    p_analyze.add_argument("--dry-run", action="store_true", default=defaults.report_dry_run, help="只评估任务数量，不调用 API、不写报告")
    p_analyze.add_argument("--no-fallback", action="store_true", default=not defaults.report_allow_fallback, help="API 失败时不生成保守 fallback 报告")
    p_analyze.add_argument("--skip-import", action="store_true", default=defaults.report_skip_import, help="不重新导入 data 目录")
    p_analyze.add_argument("--skip-index", action="store_true", default=defaults.report_skip_index, help="不重建清洗与索引")
    p_analyze.add_argument("--concurrency", type=int, default=defaults.report_concurrency, help="并行 API 请求数，适合网络 I/O 的默认线程并发")
    p_analyze.add_argument("--processes", type=int, default=defaults.report_processes, help="使用多进程并发的进程数；设置后优先于 --concurrency")
    p_analyze.add_argument("--parallel-mode", choices=["thread", "process"], default=defaults.report_parallel_mode, help="并行模式：thread 轻量稳定，process 对齐 tmp 成品项目多进程参数")
    p_analyze.add_argument("--rpm-limit", type=int, default=defaults.report_rpm_limit, help="全局每分钟请求上限，0 表示不限制")
    p_analyze.add_argument("--rate-window", type=float, default=defaults.report_rate_window, help="限流窗口秒数")
    p_analyze.add_argument("--disable-rate-limit", action="store_true", default=defaults.report_disable_rate_limit, help="禁用全局限流")
    p_analyze.add_argument("--request-jitter", type=float, default=defaults.report_request_jitter, help="每次请求前随机抖动秒数，降低瞬时拥塞")
    p_analyze.add_argument("--refresh-cache", action="store_true", default=defaults.report_refresh_cache, help="忽略已有 API 缓存并用本次成功响应覆盖缓存")
    p_analyze.set_defaults(func=cmd_analyze)

    p_export = sub.add_parser("export", help="导出可复用的回复蒸馏 JSONL")
    add_common_runtime_args(p_export)
    p_export.add_argument("--out", default=defaults.reply_dataset_path, help="JSONL 输出路径")
    p_export.add_argument("--limit", type=int, default=defaults.export_limit, help="最多导出条数，0 表示不限")
    p_export.add_argument("--min-quality", type=float, default=defaults.export_min_quality, help="最小样本质量分")
    p_export.set_defaults(func=cmd_export)

    p_chat = sub.add_parser("chat", help="进入人格聊天")
    add_common_runtime_args(p_chat)
    p_chat.add_argument("--profile", default=defaults.profile_path, help="画像文件")
    p_chat.add_argument("--reports-dir", default=defaults.reports_dir, help="长期报告目录；为空则禁用报告注入")
    p_chat.add_argument("--env-file", default=defaults.env_file, help="环境变量文件")
    p_chat.add_argument("--once", help="只发送一次输入并返回")
    p_chat.add_argument("--show-trace", action="store_true", default=defaults.chat_show_trace, help="显示公开检索轨迹（不是隐藏推理链）")
    p_chat.add_argument("--disable-tool-calls", action="store_true", default=defaults.chat_disable_tool_calls, help="禁用模型工具调用，仅使用本地扩展检索")
    p_chat.add_argument("--max-tool-rounds", type=int, default=defaults.chat_max_tool_rounds, help="本次聊天最大模型工具调用轮数")
    p_chat.set_defaults(func=cmd_chat)

    p_inspect = sub.add_parser("inspect", help="查看统计信息，不输出聊天原文")
    add_common_runtime_args(p_inspect)
    p_inspect.add_argument("--json-out", help="可选：写入统计 JSON")
    p_inspect.set_defaults(func=cmd_inspect)

    p_query = sub.add_parser("query", help="本地检索调试")
    add_common_runtime_args(p_query)
    p_query.add_argument("text", help="检索文本")
    p_query.add_argument("--limit", type=int, default=defaults.query_limit)
    p_query.set_defaults(func=cmd_query)

    p_doctor = sub.add_parser("doctor", help="检查本地数据库、索引和 API 配置")
    add_common_runtime_args(p_doctor)
    p_doctor.add_argument("--env-file", default=defaults.env_file, help="环境变量文件")
    p_doctor.add_argument("--api", action="store_true", help="发送一次最小 API 探测")
    p_doctor.set_defaults(func=cmd_doctor)

    p_report_doctor = sub.add_parser("report-doctor", help="检查长期报告链路完整性")
    add_common_runtime_args(p_report_doctor)
    p_report_doctor.add_argument("--reports-dir", default=defaults.reports_dir, help="报告目录")
    p_report_doctor.set_defaults(func=cmd_report_doctor)

    return parser


def add_common_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", default=argparse.SUPPRESS, help="SQLite 数据库路径")
    parser.add_argument("--owner-name", default=argparse.SUPPRESS, help="本人昵称")


def open_db(args) -> object:
    conn = connect(Path(args.db))
    init_db(conn)
    return conn


def cmd_import(args) -> int:
    with closing(open_db(args)) as conn:
        stats = import_directory(conn, Path(args.data_dir), owner_name=args.owner_name)
        clean_stats = rebuild_cleaned_messages(conn)
    print(
        "导入完成："
        f"文件 {stats.files_imported}/{stats.files_seen}，"
        f"消息新增 {stats.messages_inserted}，更新 {stats.messages_updated}，"
        f"跳过 {stats.messages_skipped}，清洗保留 {clean_stats.kept_messages}。"
    )
    if stats.errors:
        print(f"有 {len(stats.errors)} 个文件失败，首个错误：{stats.errors[0]}", file=sys.stderr)
        return 1
    return 0


def cmd_build(args) -> int:
    with closing(open_db(args)) as conn:
        import_stats = import_directory(conn, Path(args.data_dir), owner_name=args.owner_name)
        index_stats = rebuild_index(conn, rebuild_clean=True)
        api_config = (
            load_ai_config(Path(args.env_file), require_key=True) if args.use_api else None
        )
        profile_result = build_profile(
            conn,
            owner_name=args.owner_name,
            api_config=api_config,
            use_api=args.use_api,
        )
        save_profile(Path(args.profile_out), profile_result.profile)
    print(
        "构建完成："
        f"文件 {import_stats.files_imported}/{import_stats.files_seen}，"
        f"消息新增 {import_stats.messages_inserted}，更新 {import_stats.messages_updated}，"
        f"清洗 {index_stats.cleaned_messages}，对话样本 {index_stats.conversation_turns}，"
        f"消息词项 {index_stats.message_terms}，回复词项 {index_stats.turn_terms}，"
        f"画像 {args.profile_out}。"
    )
    if import_stats.errors:
        print(
            f"有 {len(import_stats.errors)} 个文件失败，首个错误：{import_stats.errors[0]}",
            file=sys.stderr,
        )
        return 1
    if profile_result.api_error:
        print(f"API 辅助蒸馏失败，已回退本地画像：{profile_result.api_error}")
    return 0


def cmd_index(args) -> int:
    with closing(open_db(args)) as conn:
        reports_dir = None if args.skip_reports else Path(args.reports_dir)
        stats = rebuild_index(conn, rebuild_clean=not args.no_clean, reports_dir=reports_dir)
    if stats.fts_available:
        print(
            "索引完成："
            f"清洗消息 {stats.cleaned_messages}，"
            f"对话样本 {stats.conversation_turns}，"
            f"消息词项 {stats.message_terms}，回复词项 {stats.turn_terms}，"
            f"消息 FTS 行 {stats.fts_rows}，回复 FTS 行 {stats.turn_fts_rows}，"
            f"消息 Trigram FTS 行 {stats.trigram_fts_rows}，回复 Trigram FTS 行 {stats.turn_trigram_fts_rows}，"
            f"报告切块 {stats.report_chunks}，报告词项 {stats.report_terms}。"
        )
    else:
        print(
            "索引完成："
            f"清洗消息 {stats.cleaned_messages}，对话样本 {stats.conversation_turns}；"
            "当前 SQLite 不支持 FTS5，将使用词项和 LIKE 检索。"
        )
    return 0


def cmd_distill(args) -> int:
    with closing(open_db(args)) as conn:
        if args.use_api:
            api_config = load_ai_config(Path(args.env_file), require_key=True)
        else:
            api_config = None
        result = build_profile(
            conn,
            owner_name=args.owner_name,
            api_config=api_config,
            use_api=args.use_api,
        )
        save_profile(Path(args.out), result.profile)
    if result.api_error:
        print(f"画像已生成，但 API 辅助蒸馏失败，已回退本地结果：{result.api_error}")
    else:
        mode = "API 辅助" if result.api_used else "本地启发式"
        print(f"画像已生成：{args.out}（{mode}）")
    return 0


def cmd_analyze(args) -> int:
    with closing(open_db(args)) as conn:
        if not args.dry_run and not args.skip_import:
            print("▶ 预处理：导入 data 目录聊天记录...", file=sys.stderr)
            import_directory(conn, Path(args.data_dir), owner_name=args.owner_name)
        if not args.dry_run and not args.skip_index:
            print("▶ 预处理：重建聊天索引...", file=sys.stderr)
            rebuild_index(conn, rebuild_clean=True)
        api_config = None if args.dry_run else load_ai_config(Path(args.env_file), require_key=True)
        options = ReportBuildOptions(
            reports_dir=Path(args.out_dir),
            owner_name=args.owner_name,
            data_dir=Path(args.data_dir),
            db_path=Path(args.db),
            prompt_path=Path(args.prompt) if args.prompt else None,
            target_chars=args.target_chars,
            group_size=args.group_size,
            nontext_cap=args.nontext_cap,
            max_tokens=args.max_tokens,
            chunk_max_tokens=args.chunk_max_tokens,
            temperature=args.temperature,
            force=args.force,
            dry_run=args.dry_run,
            allow_fallback=not args.no_fallback,
            concurrency=args.concurrency,
            processes=args.processes,
            parallel_mode=args.parallel_mode,
            rpm_limit=args.rpm_limit,
            rate_window=args.rate_window,
            disable_rate_limit=args.disable_rate_limit,
            request_jitter=args.request_jitter,
            refresh_cache=args.refresh_cache,
        )
        result = build_memory_reports(conn, api_config, options)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") != "partial" else 1


def cmd_export(args) -> int:
    with closing(open_db(args)) as conn:
        stats = export_reply_dataset(
            conn,
            Path(args.out),
            owner_name=args.owner_name,
            limit=args.limit,
            min_quality=args.min_quality,
        )
    print(f"导出完成：读取 {stats.rows_seen}，写入 {stats.rows_written}，文件 {stats.output_path}")
    return 0


def cmd_chat(args) -> int:
    with closing(open_db(args)) as conn:
        api_config = load_ai_config(Path(args.env_file), require_key=True)
        if args.disable_tool_calls or args.max_tool_rounds is not None:
            api_config = type(api_config)(
                **{
                    **api_config.__dict__,
                    "enable_tool_calls": not args.disable_tool_calls,
                    "max_tool_rounds": args.max_tool_rounds if args.max_tool_rounds is not None else api_config.max_tool_rounds,
                }
            )
        runtime = ChatRuntime(
            conn=conn,
            profile_path=Path(args.profile),
            api_config=api_config,
            owner_name=args.owner_name,
            reports_dir=Path(args.reports_dir) if args.reports_dir else None,
        )
        if args.once:
            reply = runtime.reply_with_trace(args.once)
            if args.show_trace:
                print(json.dumps({"mode": reply.mode, "trace": reply.trace}, ensure_ascii=False, indent=2), file=sys.stderr)
            print(reply.content)
            return 0
        print("已进入聊天模式。输入 /exit 退出，/help 查看命令。")
        while True:
            text = input("你> ").strip()
            if not text:
                continue
            if text in {"/exit", "/quit"}:
                break
            if text == "/help":
                print("命令：/exit 退出；/trace 开关公开检索轨迹；其他内容会调用外部模型生成回复。")
                continue
            if text == "/trace":
                args.show_trace = not args.show_trace
                print(f"公开检索轨迹：{'开启' if args.show_trace else '关闭'}")
                continue
            reply = runtime.reply_with_trace(text)
            if args.show_trace:
                print(json.dumps({"mode": reply.mode, "trace": reply.trace}, ensure_ascii=False, indent=2))
            print(f"星渊清梦> {reply.content}")
    return 0


def cmd_inspect(args) -> int:
    with closing(open_db(args)) as conn:
        report = inspect_database(conn)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        write_json(Path(args.json_out), report)
    return 0


def cmd_query(args) -> int:
    with closing(open_db(args)) as conn:
        intent = analyze_query(args.text)
        contacts = search_contacts(conn, args.text, limit=min(args.limit, 5)) if intent.is_contact_query else []
        speaker_role = "self" if intent.is_self_query or intent.is_style_query else None
        rows = [] if intent.is_style_query else search_messages(conn, args.text, limit=args.limit, speaker_role=speaker_role)
        examples = search_reply_examples(conn, args.text, limit=args.limit) if intent.is_style_query else []
        report_rows = search_report_chunks(conn, args.text, limit=min(args.limit, 6))
    if contacts:
        print("命中联系人：")
        for item in contacts:
            print(f"- {mask_sensitive_text(item.display_name)}｜{volume_label(item.total_messages, item.cleaned_messages)}｜{item.relationship_hint}")
    for item in rows:
        print(item.as_prompt_line(max_chars=QUERY_OUTPUT_MESSAGE_CHARS))
    if examples:
        print("相似回复样本：")
        for item in examples:
            print(item.as_prompt_block(max_chars=QUERY_OUTPUT_MESSAGE_CHARS))
    if report_rows:
        print("\n命中报告知识库：")
        for item in report_rows:
            snippet = mask_sensitive_text(item.content[:QUERY_OUTPUT_REPORT_SNIPPET_CHARS])
            print(f"- [{item.report_kind}｜{mask_sensitive_text(item.display_name or '长期报告')}｜{mask_sensitive_text(item.title)}] {snippet}")
    if not contacts and not rows and not examples and not report_rows:
        print("未检索到结果。")
    return 0


def cmd_doctor(args) -> int:
    with closing(open_db(args)) as conn:
        report = inspect_database(conn)
    cfg = load_ai_config(Path(args.env_file), require_key=False)
    report["api_config"] = {
        "api_url": cfg.api_url,
        "model": cfg.model,
        "has_key": cfg.has_key,
        "timeout_seconds": cfg.timeout_seconds,
        "max_retries": cfg.max_retries,
        "reasoning_effort": cfg.reasoning_effort,
        "use_max_completion_tokens": cfg.use_max_completion_tokens,
        "thinking": cfg.thinking,
        "enable_tool_calls": cfg.enable_tool_calls,
        "max_tool_rounds": cfg.max_tool_rounds,
        "default_temperature": cfg.default_temperature,
        "default_top_p": cfg.default_top_p,
        "default_max_tokens": cfg.default_max_tokens,
        "retry_token_floors": cfg.retry_token_floors,
        "retry_max_tokens": cfg.retry_max_tokens,
        "tool_planner_max_tokens": cfg.tool_planner_max_tokens,
        "tool_max_calls_per_round": cfg.tool_max_calls_per_round,
    }
    if args.api:
        checked = load_ai_config(Path(args.env_file), require_key=True)
        result = ChatCompletionClient(checked).complete(
            [
                {"role": "system", "content": render_prompt("doctor.probe_system")},
                {"role": "user", "content": render_prompt("doctor.probe_user")},
            ],
            temperature=DOCTOR_PROBE_TEMPERATURE,
            max_tokens=DOCTOR_PROBE_MAX_TOKENS,
        )
        report["api_probe"] = {"ok": bool(result.content.strip())}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_report_doctor(args) -> int:
    with closing(open_db(args)) as conn:
        if Path(args.reports_dir).exists():
            report_index = rebuild_report_knowledge(conn, Path(args.reports_dir))
        report = inspect_reports(conn, Path(args.reports_dir))
        if Path(args.reports_dir).exists():
            report["report_knowledge"] = {
                "chunks": report_index.report_chunks,
                "terms": report_index.report_terms,
                "fts_rows": report_index.report_fts_rows,
                "fts_available": report_index.report_fts_available,
                "indexed_files": report_index.indexed_files,
            }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("ok") else 1
