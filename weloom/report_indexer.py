from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .config import env_int
from .terms import merge_terms
from .utils import normalize_text, sha256_file, sha256_text, utc_now_iso


REPORT_CHUNK_TARGET = env_int("WELOOM_REPORT_INDEX_CHUNK_TARGET", 2400, minimum=1)
REPORT_CHUNK_HARD_LIMIT = env_int("WELOOM_REPORT_INDEX_CHUNK_HARD_LIMIT", 3600, minimum=1)
REPORT_TERM_LIMIT = env_int("WELOOM_REPORT_INDEX_TERM_LIMIT", 80, minimum=1)
REPORT_SOURCE_DISPLAY_CHARS = env_int("WELOOM_REPORT_SOURCE_DISPLAY_CHARS", 120, minimum=1)


@dataclass(frozen=True)
class ReportIndexStats:
    report_chunks: int
    report_terms: int
    report_fts_rows: int
    report_fts_available: bool
    indexed_files: int


@dataclass(frozen=True)
class ReportSource:
    report_kind: str
    path: Path
    session_id: str = ""
    display_name: str = ""
    aliases: tuple[str, ...] = ()


def rebuild_report_knowledge(
    conn: sqlite3.Connection,
    reports_dir: Path,
    index: dict[str, Any] | None = None,
) -> ReportIndexStats:
    index = index if isinstance(index, dict) else load_report_index(reports_dir)
    sources = collect_report_sources(reports_dir, index)
    conn.execute("DELETE FROM report_terms")
    conn.execute("DELETE FROM report_chunks")
    total_terms = 0
    indexed_files = 0
    for source in sources:
        if not source.path.exists() or not source.path.is_file():
            continue
        text = source.path.read_text(encoding="utf-8", errors="replace")
        chunks = split_report_text(text)
        if not chunks:
            continue
        indexed_files += 1
        source_hash = sha256_file(source.path)
        for idx, chunk in enumerate(chunks, start=1):
            chunk_id = build_report_chunk_id(source.path, source_hash, idx)
            title = chunk["title"]
            content = chunk["content"]
            normalized = normalize_text(content)
            conn.execute(
                """
                INSERT OR REPLACE INTO report_chunks(
                  chunk_id, report_kind, session_id, display_name, aliases_json,
                  title, source_path, source_hash, chunk_index,
                  content, normalized_content, content_chars, generated_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    chunk_id,
                    source.report_kind,
                    source.session_id,
                    source.display_name,
                    json.dumps(list(source.aliases), ensure_ascii=False),
                    title,
                    str(source.path.resolve()),
                    source_hash,
                    idx,
                    content,
                    normalized,
                    len(normalized),
                    utc_now_iso(),
                ),
            )
            total_terms += insert_report_terms(conn, chunk_id, source, title, normalized)
    fts_available, fts_rows = rebuild_report_fts(conn)
    conn.commit()
    return ReportIndexStats(
        report_chunks=conn.execute("SELECT COUNT(*) FROM report_chunks").fetchone()[0],
        report_terms=total_terms,
        report_fts_rows=fts_rows,
        report_fts_available=fts_available,
        indexed_files=indexed_files,
    )


def load_report_index(reports_dir: Path) -> dict[str, Any]:
    path = reports_dir / "report_index.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def collect_report_sources(reports_dir: Path, index: dict[str, Any]) -> list[ReportSource]:
    out: list[ReportSource] = []
    main = index.get("main_report", {})
    if isinstance(main, dict) and main.get("path"):
        path = resolve_report_path(reports_dir, str(main.get("path", "")))
        out.append(ReportSource("main_report", path, display_name="长期主报告"))
    persona = index.get("persona_profile", {})
    if isinstance(persona, dict) and persona.get("path"):
        path = resolve_report_path(reports_dir, str(persona.get("path", "")))
        out.append(ReportSource("persona_profile", path, display_name="人物档案控制提示词"))
    for item in index.get("person_reports", []) if isinstance(index.get("person_reports"), list) else []:
        if not isinstance(item, dict):
            continue
        report_path = resolve_report_path(reports_dir, str(item.get("report_path", "")))
        display = normalize_text(item.get("display_name"), max_chars=REPORT_SOURCE_DISPLAY_CHARS)
        aliases = tuple(
            normalize_text(v, max_chars=REPORT_SOURCE_DISPLAY_CHARS)
            for v in item.get("aliases", [])
            if normalize_text(v, max_chars=REPORT_SOURCE_DISPLAY_CHARS)
        )
        session_id = str(item.get("session_id", ""))
        out.append(ReportSource("person_report", report_path, session_id, display, aliases))
        out.extend(collect_person_chunk_sources(reports_dir, report_path, session_id, display, aliases))
    for round_item in index.get("merge_rounds", []) if isinstance(index.get("merge_rounds"), list) else []:
        if not isinstance(round_item, dict):
            continue
        for group in round_item.get("groups", []) if isinstance(round_item.get("groups"), list) else []:
            if isinstance(group, dict):
                path = resolve_report_path(reports_dir, str(group.get("path", "")))
                out.append(ReportSource("merge_report", path, display_name=f"融合报告第{round_item.get('round')}轮"))
    if not out:
        out = collect_loose_report_sources(reports_dir)
    return dedupe_sources(out)


def collect_loose_report_sources(reports_dir: Path) -> list[ReportSource]:
    out: list[ReportSource] = []
    main = reports_dir / "main_report.md"
    if main.exists():
        out.append(ReportSource("main_report", main, display_name="长期主报告"))
    persona = reports_dir / "persona_profile.md"
    if persona.exists():
        out.append(ReportSource("persona_profile", persona, display_name="人物档案控制提示词"))
    person_dir = reports_dir / "person_reports"
    if person_dir.exists():
        for path in sorted(person_dir.glob("*.md")):
            display = display_name_from_report_file(path)
            out.append(ReportSource("person_report", path, display_name=display))
            out.extend(collect_person_chunk_sources(reports_dir, path, "", display, ()))
    merge_dir = reports_dir / "merge_rounds"
    if merge_dir.exists():
        for path in sorted(merge_dir.glob("round_*/*.md")):
            out.append(ReportSource("merge_report", path, display_name=path.parent.name))
    return out


def display_name_from_report_file(path: Path) -> str:
    stem = path.stem
    stem = re.sub(r"_[0-9a-f]{8}$", "", stem, flags=re.I)
    return stem.replace("_", "/")


def collect_person_chunk_sources(
    reports_dir: Path,
    report_path: Path,
    session_id: str,
    display_name: str,
    aliases: tuple[str, ...],
) -> list[ReportSource]:
    chunk_dir = reports_dir / "work" / "person_chunks" / report_path.stem
    if not chunk_dir.exists():
        return []
    return [
        ReportSource("person_chunk_report", path, session_id, display_name, aliases)
        for path in sorted(chunk_dir.glob("chunk_*.md"), key=chunk_sort_key)
    ]


def dedupe_sources(sources: Iterable[ReportSource]) -> list[ReportSource]:
    seen: set[str] = set()
    out: list[ReportSource] = []
    for source in sources:
        key = str(source.path.resolve()).lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(source)
    return out


def split_report_text(text: str, target_chars: int = REPORT_CHUNK_TARGET) -> list[dict[str, str]]:
    text = normalize_text(text)
    if not text:
        return []
    sections = split_markdown_sections(text)
    chunks: list[dict[str, str]] = []
    for title, content in sections:
        for part in split_long_block(content, target_chars):
            if part:
                chunks.append({"title": title, "content": part})
    return chunks


def split_markdown_sections(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_title = "报告摘要"
    current: list[str] = []
    for line in lines:
        if re.match(r"^#{1,4}\s+\S", line):
            if current:
                sections.append((current_title, current))
            current_title = line.lstrip("#").strip()
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append((current_title, current))
    return [(title, normalize_text("\n".join(part))) for title, part in sections if normalize_text("\n".join(part))]


def split_long_block(text: str, target_chars: int) -> list[str]:
    if len(text) <= REPORT_CHUNK_HARD_LIMIT:
        return [text]
    paragraphs = re.split(r"\n\s*\n", text)
    out: list[str] = []
    buf: list[str] = []
    size = 0
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if size and size + len(paragraph) > target_chars:
            out.append("\n\n".join(buf))
            buf = []
            size = 0
        if len(paragraph) > REPORT_CHUNK_HARD_LIMIT:
            out.extend(split_plain_text(paragraph, target_chars))
            continue
        buf.append(paragraph)
        size += len(paragraph)
    if buf:
        out.append("\n\n".join(buf))
    return out


def split_plain_text(text: str, target_chars: int) -> list[str]:
    return [text[i : i + target_chars].strip() for i in range(0, len(text), target_chars) if text[i : i + target_chars].strip()]


def insert_report_terms(
    conn: sqlite3.Connection,
    chunk_id: str,
    source: ReportSource,
    title: str,
    content: str,
) -> int:
    terms = merge_terms(
        [
            (content, 1.0),
            (title, 0.8),
            (source.display_name, 1.2),
            (" ".join(source.aliases), 0.8),
            (source.report_kind, 0.2),
        ],
        limit=REPORT_TERM_LIMIT,
    )
    batch = [(chunk_id, term, weight) for term, weight in terms.items()]
    if batch:
        conn.executemany(
            "INSERT OR REPLACE INTO report_terms(chunk_id, term, weight) VALUES(?,?,?)",
            batch,
        )
    return len(batch)


def rebuild_report_fts(conn: sqlite3.Connection) -> tuple[bool, int]:
    conn.execute("DROP TABLE IF EXISTS report_fts")
    conn.execute("DROP TABLE IF EXISTS report_fts_trigram")
    try:
        conn.execute(
            """
            CREATE VIRTUAL TABLE report_fts USING fts5(
              chunk_id UNINDEXED,
              report_kind UNINDEXED,
              session_id UNINDEXED,
              display_name,
              aliases_json,
              title,
              normalized_content,
              tokenize='unicode61'
            )
            """
        )
    except sqlite3.OperationalError:
        return False, 0
    conn.execute(
        """
        INSERT INTO report_fts(
          chunk_id, report_kind, session_id, display_name,
          aliases_json, title, normalized_content
        )
        SELECT chunk_id, report_kind, session_id, display_name,
               aliases_json, title, normalized_content
        FROM report_chunks
        """
    )
    rebuild_report_trigram_fts(conn)
    return True, conn.execute("SELECT COUNT(*) FROM report_fts").fetchone()[0]


def rebuild_report_trigram_fts(conn: sqlite3.Connection) -> tuple[bool, int]:
    try:
        conn.execute(
            """
            CREATE VIRTUAL TABLE report_fts_trigram USING fts5(
              chunk_id UNINDEXED,
              report_kind UNINDEXED,
              session_id UNINDEXED,
              display_name,
              aliases_json,
              title,
              normalized_content,
              tokenize='trigram'
            )
            """
        )
    except sqlite3.OperationalError:
        return False, 0
    conn.execute(
        """
        INSERT INTO report_fts_trigram(
          chunk_id, report_kind, session_id, display_name,
          aliases_json, title, normalized_content
        )
        SELECT chunk_id, report_kind, session_id, display_name,
               aliases_json, title, normalized_content
        FROM report_chunks
        """
    )
    return True, conn.execute("SELECT COUNT(*) FROM report_fts_trigram").fetchone()[0]


def build_report_chunk_id(path: Path, source_hash: str, chunk_index: int) -> str:
    return sha256_text(f"{path.resolve()}:{source_hash}:{chunk_index}", 24)


def resolve_report_path(reports_dir: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    direct = reports_dir / path
    if direct.exists():
        return direct
    return path


def chunk_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)", path.stem)
    return (int(match.group(1)) if match else 0, path.name)
