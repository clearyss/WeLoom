from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from .config import env_int
from .utils import read_json, sha256_file


REPORT_DOCTOR_MIN_REPORT_BYTES = env_int("WELOOM_REPORT_DOCTOR_MIN_REPORT_BYTES", 80, minimum=0)


def inspect_reports(conn: sqlite3.Connection, reports_dir: Path, min_report_bytes: int = REPORT_DOCTOR_MIN_REPORT_BYTES) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    index_path = reports_dir / "report_index.json"
    if not index_path.exists():
        return {"ok": False, "errors": [f"缺少索引文件：{index_path}"], "warnings": warnings}
    try:
        index = read_json(index_path)
    except Exception as exc:
        return {"ok": False, "errors": [f"索引无法读取：{type(exc).__name__}: {exc}"], "warnings": warnings}
    if not isinstance(index, dict):
        return {"ok": False, "errors": ["report_index.json 顶层不是对象"], "warnings": warnings}
    db_sessions = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    person_reports = index.get("person_reports", [])
    if not isinstance(person_reports, list):
        person_reports = []
        errors.append("person_reports 不是列表")
    if len(person_reports) != db_sessions:
        errors.append(f"人物报告数量不匹配：索引 {len(person_reports)}，数据库会话 {db_sessions}")
    seen_sessions: set[str] = set()
    for item in person_reports:
        if not isinstance(item, dict):
            errors.append("人物报告条目不是对象")
            continue
        session_id = str(item.get("session_id", ""))
        if not session_id:
            errors.append("人物报告条目缺少 session_id")
        if session_id in seen_sessions:
            errors.append(f"重复 session_id：{session_id}")
        seen_sessions.add(session_id)
        status = str(item.get("status", ""))
        if status == "error":
            errors.append(f"人物报告生成失败：{item.get('display_name') or session_id}")
        path = resolve_report_path(reports_dir, str(item.get("report_path", "")))
        if not path.exists():
            errors.append(f"人物报告缺失：{path}")
            continue
        if path.stat().st_size < min_report_bytes:
            errors.append(f"人物报告过短：{path}")
        expected_hash = str(item.get("report_hash", ""))
        if expected_hash and sha256_file(path) != expected_hash:
            errors.append(f"人物报告哈希不一致：{path}")
        error_path = str(item.get("error_path", ""))
        if error_path and resolve_report_path(reports_dir, error_path).exists():
            errors.append(f"存在人物报告错误文件：{error_path}")
    main_info = index.get("main_report", {})
    main_path = resolve_report_path(reports_dir, str(main_info.get("path", "") if isinstance(main_info, dict) else ""))
    if not main_path.exists():
        errors.append(f"主报告缺失：{main_path}")
    elif main_path.stat().st_size < min_report_bytes:
        errors.append(f"主报告过短：{main_path}")
    elif isinstance(main_info, dict) and main_info.get("sha256") and sha256_file(main_path) != main_info.get("sha256"):
        errors.append(f"主报告哈希不一致：{main_path}")
    persona_info = index.get("persona_profile", {})
    if isinstance(persona_info, dict) and persona_info:
        persona_path = resolve_report_path(reports_dir, str(persona_info.get("path", "")))
        if not persona_path.exists():
            errors.append(f"人物档案缺失：{persona_path}")
        elif persona_path.stat().st_size < min_report_bytes:
            errors.append(f"人物档案过短：{persona_path}")
        elif persona_info.get("sha256") and sha256_file(persona_path) != persona_info.get("sha256"):
            errors.append(f"人物档案哈希不一致：{persona_path}")
        if str(persona_info.get("status", "")) == "error":
            errors.append("人物档案生成失败")
    else:
        warnings.append("缺少 persona_profile；建议重新运行 analyze 生成聊天代理人物档案控制提示词")
    merge_rounds = index.get("merge_rounds", [])
    if not merge_rounds:
        warnings.append("索引中没有合并轮次；如果只有一个会话则可以忽略")
    else:
        validate_merge_rounds(reports_dir, merge_rounds, errors, min_report_bytes)
    error_files = list(reports_dir.glob("**/*.error.json"))
    if error_files:
        errors.extend(f"存在错误文件：{path}" for path in error_files)
    fallback_files = list(reports_dir.glob("**/*.fallback.json"))
    if fallback_files:
        warnings.extend(f"存在 fallback 报告：{path}" for path in fallback_files)
    return {
        "ok": not errors,
        "reports_dir": str(reports_dir),
        "db_sessions": db_sessions,
        "indexed_person_reports": len(person_reports),
        "main_report": str(main_path),
        "merge_round_count": len(merge_rounds) if isinstance(merge_rounds, list) else 0,
        "errors": errors,
        "warnings": warnings,
    }


def validate_merge_rounds(
    reports_dir: Path,
    merge_rounds: Any,
    errors: list[str],
    min_report_bytes: int,
) -> None:
    if not isinstance(merge_rounds, list):
        errors.append("merge_rounds 不是列表")
        return
    for round_item in merge_rounds:
        if not isinstance(round_item, dict):
            errors.append("合并轮次条目不是对象")
            continue
        groups = round_item.get("groups", [])
        if not isinstance(groups, list) or not groups:
            errors.append(f"合并轮次缺少 groups：{round_item.get('round')}")
            continue
        for group in groups:
            if not isinstance(group, dict):
                errors.append("合并分组条目不是对象")
                continue
            path = resolve_report_path(reports_dir, str(group.get("path", "")))
            if not path.exists():
                errors.append(f"合并报告缺失：{path}")
            elif path.stat().st_size < min_report_bytes:
                errors.append(f"合并报告过短：{path}")
            inputs = group.get("inputs", [])
            if not isinstance(inputs, list) or not inputs:
                errors.append(f"合并报告缺少输入来源：{path}")


def resolve_report_path(reports_dir: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    direct = reports_dir / path
    if direct.exists():
        return direct
    return path
