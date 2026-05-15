from __future__ import annotations

import json
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from .chat import ChatRuntime
from .cli_ui import THINKING_TEXT, ChatConsole, StreamingReplyRenderer
from .config import load_ai_config, load_app_config
from .database import connect, init_db


def cmd_chat(args) -> int:
    chat_defaults = load_app_config(Path(args.env_file))
    if args.show_trace is None:
        args.show_trace = chat_defaults.chat_show_trace
    if args.disable_tool_calls is None:
        args.disable_tool_calls = chat_defaults.chat_disable_tool_calls
    if args.max_tool_rounds is None:
        args.max_tool_rounds = chat_defaults.chat_max_tool_rounds
    if args.stream is None:
        args.stream = chat_defaults.chat_stream
    with closing(open_chat_db(args)) as conn:
        api_config = load_ai_config(Path(args.env_file), require_key=True)
        if args.disable_tool_calls or args.max_tool_rounds is not None:
            api_config = replace(
                api_config,
                enable_tool_calls=not args.disable_tool_calls,
                max_tool_rounds=args.max_tool_rounds if args.max_tool_rounds is not None else api_config.max_tool_rounds,
            )
        runtime = ChatRuntime(
            conn=conn,
            profile_path=Path(args.profile),
            api_config=api_config,
            owner_name=args.owner_name,
            reports_dir=Path(args.reports_dir) if args.reports_dir else None,
        )
        if args.once:
            return run_once(args, runtime)
        return run_interactive(args, runtime)


def open_chat_db(args):
    conn = connect(Path(args.db))
    init_db(conn)
    return conn


def run_once(args, runtime: ChatRuntime) -> int:
    if args.stream:
        renderer = StreamingReplyRenderer(sys.stdout)
        reasoning_shown = False

        def on_reasoning() -> None:
            nonlocal reasoning_shown
            if reasoning_shown:
                return
            reasoning_shown = True
            print(THINKING_TEXT, file=sys.stderr, flush=True)

        reply = runtime.reply_with_trace(args.once, on_delta=renderer.feed, on_reasoning=on_reasoning)
        renderer.close(reply.content)
        print()
    else:
        reply = runtime.reply_with_trace(args.once)
    if args.show_trace:
        print(json.dumps({"mode": reply.mode, "trace": reply.trace}, ensure_ascii=False, indent=2), file=sys.stderr)
    if not args.stream:
        print(reply.content)
    return 0


def run_interactive(args, runtime: ChatRuntime) -> int:
    ui = ChatConsole(args.owner_name, stream_enabled=args.stream, plain=args.plain)
    ui.banner()
    while True:
        text = input(ui.prompt()).strip()
        if not text:
            continue
        if text in {"/exit", "/quit"}:
            break
        if text == "/help":
            ui.help()
            continue
        if text == "/trace":
            args.show_trace = not args.show_trace
            ui.system(f"公开检索轨迹：{'开启' if args.show_trace else '关闭'}")
            continue
        if text == "/stream" or text.startswith("/stream "):
            updated = parse_stream_command(text, args.stream)
            if updated is None:
                ui.warning("用法：/stream、/stream on 或 /stream off")
                continue
            args.stream = updated
            ui.stream_enabled = updated
            ui.system(f"流式输出：{'开启' if args.stream else '关闭'}")
            continue
        reply = reply_interactive(args, runtime, ui, text)
        if args.show_trace:
            ui.trace({"mode": reply.mode, "trace": reply.trace})
        if not args.stream:
            ui.assistant_message(reply.content)
    return 0


def reply_interactive(args, runtime: ChatRuntime, ui: ChatConsole, text: str):
    if not args.stream:
        return runtime.reply_with_trace(text, on_status=ui.status)
    renderer: StreamingReplyRenderer | None = None
    reasoning_shown = False

    def on_delta(delta: str) -> None:
        nonlocal renderer
        if renderer is None:
            renderer = ui.assistant_start()
        renderer.feed(delta)

    def on_reasoning() -> None:
        nonlocal reasoning_shown
        if reasoning_shown:
            return
        reasoning_shown = True
        ui.reasoning()

    reply = runtime.reply_with_trace(
        text,
        on_delta=on_delta,
        on_reasoning=on_reasoning,
        on_status=ui.status,
    )
    if renderer is None:
        ui.assistant_message(reply.content)
    else:
        renderer.close(reply.content)
        ui.finish_line()
    return reply


def parse_stream_command(text: str, current: bool) -> bool | None:
    parts = text.split(maxsplit=1)
    if len(parts) == 1:
        return not current
    value = parts[1].strip().lower()
    if value in {"on", "true", "1", "yes", "y", "开", "开启"}:
        return True
    if value in {"off", "false", "0", "no", "n", "关", "关闭"}:
        return False
    return None

