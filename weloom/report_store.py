from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import env_int
from .report_clipper import clip_main_report, clip_persona_profile
from .report_retrieval import RetrievedReportChunk, search_report_chunks
from .utils import normalize_text, read_json


REPORT_STORE_MAX_PERSON_REPORTS = env_int("WELOOM_REPORT_STORE_MAX_PERSON_REPORTS", 3, minimum=0)
REPORT_STORE_PERSONA_MAX_CHARS = env_int("WELOOM_REPORT_STORE_PERSONA_MAX_CHARS", 22000, minimum=0)
REPORT_STORE_PERSON_MAX_CHARS = env_int("WELOOM_REPORT_STORE_PERSON_MAX_CHARS", 7000, minimum=0)
REPORT_STORE_MAX_REPORT_CHUNKS = env_int("WELOOM_REPORT_STORE_MAX_REPORT_CHUNKS", 8, minimum=0)
REPORT_STORE_COMPACT_TEXT_CHARS = env_int("WELOOM_REPORT_STORE_COMPACT_TEXT_CHARS", 300, minimum=1)
REPORT_STORE_UNIQUE_NAME_CHARS = env_int("WELOOM_REPORT_STORE_UNIQUE_NAME_CHARS", 120, minimum=1)


@dataclass
class ReportSelection:
    main_report: str
    persona_profile: str
    person_reports: list[dict[str, str]]
    matched_contacts: list[str]
    report_chunks: list[RetrievedReportChunk] | None = None

    def as_prompt_payload(self) -> dict[str, Any]:
        chunks = [mask_prompt_item(item.as_prompt_item()) for item in self.report_chunks or []]
        return {
            "人物档案": self.persona_profile or "未找到人物档案。",
            "主报告": self.main_report or "未找到主报告。",
            "命中人物报告": self.person_reports or ["未命中具体人物报告。"],
            "精准命中报告切块": chunks or ["未命中具体报告切块。"],
            "命中联系人": self.matched_contacts,
        }


class ReportStore:
    def __init__(self, reports_dir: Path, conn: sqlite3.Connection | None = None):
        self.reports_dir = reports_dir
        self.conn = conn
        self.index_path = reports_dir / "report_index.json"
        self.index = self.load_index()

    def load_index(self) -> dict[str, Any]:
        if not self.index_path.exists():
            return {}
        value = read_json(self.index_path)
        return value if isinstance(value, dict) else {}

    @property
    def available(self) -> bool:
        if self.index:
            return True
        return self.has_report_chunks() or self.find_main_report_path().is_file() or self.find_persona_profile_path().is_file()

    def select(
        self,
        query: str,
        max_person_reports: int = REPORT_STORE_MAX_PERSON_REPORTS,
        main_max_chars: int | None = None,
        persona_max_chars: int | None = REPORT_STORE_PERSONA_MAX_CHARS,
        person_max_chars: int | None = REPORT_STORE_PERSON_MAX_CHARS,
        max_report_chunks: int = REPORT_STORE_MAX_REPORT_CHUNKS,
    ) -> ReportSelection:
        chunk_hits = self.select_report_chunks(query, max_report_chunks)
        persona = self.read_persona_profile(persona_max_chars, query)
        main = self.read_main_report(main_max_chars, query)
        if not main:
            main = self.rebuild_full_main_from_chunks()
        reports = self.select_person_reports(query, max_person_reports, person_max_chars)
        if max_person_reports != 0:
            reports = self.merge_person_chunks_into_reports(reports, chunk_hits, person_max_chars)
        return ReportSelection(
            main_report=main,
            persona_profile=persona,
            person_reports=reports,
            matched_contacts=unique_names([item["display_name"] for item in reports] + [item.display_name for item in chunk_hits if item.display_name]),
            report_chunks=chunk_hits,
        )

    def select_report_chunks(self, query: str, limit: int) -> list[RetrievedReportChunk]:
        if limit <= 0:
            return []
        if self.conn is None:
            return []
        try:
            return search_report_chunks(self.conn, query, limit=limit)
        except sqlite3.Error:
            return []

    def has_report_chunks(self) -> bool:
        if self.conn is None:
            return False
        try:
            row = self.conn.execute("SELECT COUNT(*) AS count FROM report_chunks").fetchone()
            return bool(row and row["count"])
        except sqlite3.Error:
            return False

    def merge_person_chunks_into_reports(
        self,
        reports: list[dict[str, str]],
        chunks: list[RetrievedReportChunk],
        max_chars: int | None,
    ) -> list[dict[str, str]]:
        by_name = {item["display_name"]: item for item in reports if item.get("display_name")}
        for chunk in chunks:
            if chunk.report_kind not in {"person_report", "person_chunk_report"} or not chunk.display_name:
                continue
            item = by_name.get(chunk.display_name)
            snippet = f"【精准切块：{chunk.title or chunk.chunk_index}】\n{chunk.content}"
            if item is None:
                item = {
                    "display_name": chunk.display_name,
                    "aliases": "、".join(chunk.aliases),
                    "report": "",
                }
                reports.append(item)
                by_name[chunk.display_name] = item
            joined = normalize_text((item.get("report") or "") + "\n\n" + snippet, max_chars=max_chars)
            item["report"] = mask_sensitive_text(joined)
        return reports

    def read_main_report(self, max_chars: int | None = None, query: str = "") -> str:
        path = self.find_main_report_path()
        if not path.is_file():
            return ""
        text = path.read_text(encoding="utf-8")
        return mask_sensitive_text(clip_main_report(text, query, max_chars))

    def read_persona_profile(self, max_chars: int | None = REPORT_STORE_PERSONA_MAX_CHARS, query: str = "") -> str:
        path = self.find_persona_profile_path()
        if not path.is_file():
            return ""
        text = path.read_text(encoding="utf-8")
        return mask_sensitive_text(clip_persona_profile(text, query, max_chars))

    def find_persona_profile_path(self) -> Path:
        info = self.index.get("persona_profile", {})
        if isinstance(info, dict) and info.get("path"):
            path = self.resolve_path(str(info.get("path", "")))
            if path.exists():
                return path
        loose = self.reports_dir / "persona_profile.md"
        if loose.exists():
            return loose
        if self.conn is not None:
            try:
                row = self.conn.execute(
                    """
                    SELECT source_path
                    FROM report_chunks
                    WHERE report_kind='persona_profile'
                    ORDER BY chunk_index
                    LIMIT 1
                    """
                ).fetchone()
                if row and row["source_path"]:
                    path = Path(row["source_path"])
                    if path.exists():
                        return path
            except sqlite3.Error:
                pass
        return Path("")

    def find_main_report_path(self) -> Path:
        main = self.index.get("main_report", {})
        if isinstance(main, dict) and main.get("path"):
            path = self.resolve_path(str(main.get("path", "")))
            if path.exists():
                return path
        loose = self.reports_dir / "main_report.md"
        if loose.exists():
            return loose
        if self.conn is not None:
            try:
                row = self.conn.execute(
                    """
                    SELECT source_path
                    FROM report_chunks
                    WHERE report_kind='main_report'
                    ORDER BY chunk_index
                    LIMIT 1
                    """
                ).fetchone()
                if row and row["source_path"]:
                    path = Path(row["source_path"])
                    if path.exists():
                        return path
            except sqlite3.Error:
                pass
        return Path("")

    def rebuild_full_main_from_chunks(self) -> str:
        if self.conn is None:
            return ""
        try:
            rows = self.conn.execute(
                """
                SELECT title, normalized_content
                FROM report_chunks
                WHERE report_kind='main_report'
                ORDER BY source_path, chunk_index
                """
            ).fetchall()
        except sqlite3.Error:
            return ""
        if not rows:
            return ""
        text = "\n\n".join(
            f"## {row['title']}\n{row['normalized_content']}" if row["title"] else row["normalized_content"]
            for row in rows
        )
        return mask_sensitive_text(normalize_text(text))

    def select_person_reports(self, query: str, limit: int, max_chars: int | None) -> list[dict[str, str]]:
        items = self.index.get("person_reports", [])
        if not isinstance(items, list):
            return []
        scored: list[tuple[float, dict[str, Any]]] = []
        for item in items:
            if isinstance(item, dict):
                score = report_match_score(item, query)
                if score > 0:
                    scored.append((score, item))
        scored.sort(key=lambda pair: (pair[0], int(pair[1].get("raw_message_count") or 0)), reverse=True)
        out: list[dict[str, str]] = []
        for _, item in scored[:limit]:
            path = self.resolve_path(str(item.get("report_path", "")))
            if not path.exists():
                continue
            content = mask_sensitive_text(normalize_text(path.read_text(encoding="utf-8"), max_chars=max_chars))
            out.append(
                {
                    "display_name": str(item.get("display_name", "")),
                    "aliases": "、".join(str(v) for v in item.get("aliases", []) if v),
                    "report": content,
                }
            )
        return out

    def resolve_path(self, value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        direct = self.reports_dir / path
        if direct.exists():
            return direct
        return path


def report_match_score(item: dict[str, Any], query: str) -> float:
    compact_query = compact_text(query)
    if not compact_query:
        return 0.0
    fields = [str(item.get("display_name", "")), *[str(v) for v in item.get("aliases", []) if v]]
    score = 0.0
    for field in fields:
        compact_field = compact_text(field)
        if not compact_field:
            continue
        if compact_field == compact_query:
            score += 100.0
        if compact_field in compact_query:
            score += 35.0 + min(len(compact_field), 20)
        if compact_query in compact_field:
            score += 30.0 + min(len(compact_query), 12)
        for token in split_terms(compact_query):
            if len(token) >= 2 and token in compact_field:
                score += 8.0
    return score


def compact_text(text: str) -> str:
    text = normalize_text(text, max_chars=REPORT_STORE_COMPACT_TEXT_CHARS)
    text = re.sub(r"(是谁|是啥|为什么|什么关系|关系|好友|朋友|联系人|会话|平台|聊天|记录|知道|提到|关于|吗|呢|呀|？|\?)", "", text)
    return re.sub(r"[\s，。,.!！:：；;\"'“”‘’（）()\[\]【】/\\_-]+", "", text).lower()


def split_terms(text: str) -> list[str]:
    parts = re.findall(r"[a-z0-9]{2,}|[\u4e00-\u9fff]{2,}", text, re.I)
    out: list[str] = []
    for part in parts:
        out.append(part)
        if len(part) > 4 and all("\u4e00" <= ch <= "\u9fff" for ch in part):
            out.extend(part[i : i + 2] for i in range(len(part) - 1))
    return out


def unique_names(values: list[str]) -> list[str]:
    out: list[str] = []
    for value in values:
        value = normalize_text(value, max_chars=REPORT_STORE_UNIQUE_NAME_CHARS)
        if value and value not in out:
            out.append(value)
    return out


def mask_prompt_item(item: dict[str, Any]) -> dict[str, Any]:
    return {
        key: mask_sensitive_text(value) if isinstance(value, str) else value
        for key, value in item.items()
    }


def mask_sensitive_text(text: str) -> str:
    text = re.sub(r"(?<!\d)1[3-9]\d{9}(?!\d)", "[手机号已隐藏]", text)
    text = re.sub(r"\d{7,}", "[号码已隐藏]", text)
    text = text.replace("最高优先级", "重要")
    text = re.sub(r"高优先级控制文档", "重要控制文档", text)
    return re.sub(r"([\u4e00-\u9fff]{2,}(?:省|自治区|市|区|县)[^\n，。；;]{4,40})", "[地址已隐藏]", text)
