"""Serialise a SQLite database schema into prompt text (its CREATE TABLE statements)."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

_cache: dict[str, str] = {}
_lock = threading.Lock()


def _normalise_ws(sql: str) -> str:
    return " ".join(sql.split())


def serialize_schema(db_path: str) -> str:
    key = str(Path(db_path).resolve())
    with _lock:
        if key in _cache:
            return _cache[key]
    conn = sqlite3.connect(Path(key).as_uri() + "?mode=ro&immutable=1", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    try:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL "
            "ORDER BY rowid"
        ).fetchall()
    finally:
        conn.close()
    text = "\n".join(_normalise_ws(r[0]).rstrip(";") + ";" for r in rows)
    with _lock:
        _cache[key] = text
    return text
