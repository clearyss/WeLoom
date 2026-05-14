from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from .utils import sha256_file, utc_now_iso


def build_report_index(
    options: Any,
    sessions: list[sqlite3.Row],
    person_results: list[dict[str, Any]],
    merge_rounds: list[dict[str, Any]],
    main_report: Path,
    persona_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "version": 2,
        "generated_at": utc_now_iso(),
        "owner_name": options.owner_name,
        "data_dir": str(options.data_dir) if options.data_dir else "",
        "db_path": str(options.db_path) if options.db_path else "",
        "session_count": len(sessions),
        "main_report": {
            "path": index_path(options.reports_dir, main_report),
            "exists": main_report.exists(),
            "sha256": sha256_file(main_report) if main_report.exists() else "",
            "bytes": main_report.stat().st_size if main_report.exists() else 0,
        },
        "persona_profile": index_persona_profile(options.reports_dir, persona_profile or {}),
        "person_reports": index_person_results(options.reports_dir, person_results),
        "merge_rounds": index_merge_rounds(options.reports_dir, merge_rounds),
    }


def index_person_results(reports_dir: Path, person_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in person_results:
        copied = dict(item)
        if copied.get("report_path"):
            copied["report_path"] = index_path(reports_dir, Path(str(copied["report_path"])))
        if copied.get("error_path"):
            copied["error_path"] = index_path(reports_dir, Path(str(copied["error_path"])))
        out.append(copied)
    return out


def index_persona_profile(reports_dir: Path, persona_profile: dict[str, Any]) -> dict[str, Any]:
    copied = dict(persona_profile)
    if copied.get("path"):
        copied["path"] = index_path(reports_dir, Path(str(copied["path"])))
    if copied.get("error_path"):
        copied["error_path"] = index_path(reports_dir, Path(str(copied["error_path"])))
    return copied


def index_merge_rounds(reports_dir: Path, merge_rounds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for round_item in merge_rounds:
        copied_round = dict(round_item)
        groups = []
        for group in round_item.get("groups", []) if isinstance(round_item.get("groups", []), list) else []:
            if not isinstance(group, dict):
                continue
            copied_group = dict(group)
            if copied_group.get("path"):
                copied_group["path"] = index_path(reports_dir, Path(str(copied_group["path"])))
            inputs = copied_group.get("inputs", [])
            if isinstance(inputs, list):
                copied_group["inputs"] = [index_path(reports_dir, Path(str(value))) for value in inputs]
            groups.append(copied_group)
        copied_round["groups"] = groups
        out.append(copied_round)
    return out


def index_path(reports_dir: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(reports_dir.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())
