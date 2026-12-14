"""Sandboxed, read-only, time-limited SQLite execution.

Three layers of safety, no keyword blocklist:
1. the statement must start with SELECT or WITH;
2. the connection is opened read-only (mode=ro);
3. an authorizer allows only read actions (SELECT, READ, FUNCTION, RECURSIVE) and denies the rest
   (writes, PRAGMA, ATTACH, ...).
"""

from __future__ import annotations

import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .extract import split_statements

_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}


@dataclass
class ExecResult:
    status: str  # "ok" | "error" | "timeout" | "rejected"
    rows: list[tuple] | None = None
    error: str | None = None
    truncated: bool = False
    elapsed_s: float = field(default=0.0, compare=False)


def _authorizer(action, arg1, arg2, db_name, trigger):
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def strip_leading_comments(sql: str) -> str:
    s = sql
    while True:
        s = s.lstrip()
        if s.startswith("--"):
            nl = s.find("\n")
            s = "" if nl == -1 else s[nl + 1 :]
        elif s.startswith("/*"):
            end = s.find("*/")
            s = "" if end == -1 else s[end + 2 :]
        else:
            return s


def is_read_query(sql: str) -> bool:
    head = strip_leading_comments(sql)[:6].upper()
    return head.startswith("SELECT") or head.startswith("WITH")


def _decode(b: bytes) -> str:
    return b.decode("utf-8", errors="replace")


def execute(db_path: str, sql: str, timeout_s: float = 3.0, max_rows: int = 10_000) -> ExecResult:
    if not sql or not is_read_query(sql):
        return ExecResult("rejected", error="not a SELECT/WITH query")
    if len(split_statements(sql)) != 1:
        return ExecResult("rejected", error="more than one statement")
    start = time.monotonic()
    deadline = start + timeout_s
    uri = Path(db_path).resolve().as_uri() + "?mode=ro&immutable=1"
    conn = None
    try:
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.text_factory = _decode
        conn.set_authorizer(_authorizer)
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        cur = conn.execute(sql)
        rows = cur.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        return ExecResult("ok", rows=rows[:max_rows], truncated=truncated, elapsed_s=time.monotonic() - start)
    except sqlite3.Warning as e:  # e.g. "You can only execute one statement at a time."
        return ExecResult("rejected", error=str(e), elapsed_s=time.monotonic() - start)
    except sqlite3.Error as e:
        msg = str(e)
        if "interrupted" in msg.lower():
            status = "timeout"
        elif "not authorized" in msg.lower():
            status = "rejected"
        else:
            status = "error"
        return ExecResult(status, error=msg, elapsed_s=time.monotonic() - start)
    except Exception as e:  # anything odd from bad bytes etc. should never crash training
        return ExecResult("error", error=f"{type(e).__name__}: {e}", elapsed_s=time.monotonic() - start)
    finally:
        if conn is not None:
            conn.close()


def execute_many(
    jobs: list[tuple[str, str]], timeout_s: float = 3.0, max_rows: int = 10_000, max_workers: int = 4
) -> list[ExecResult]:
    """Execute (db_path, sql) pairs in parallel; results keep input order."""
    if len(jobs) <= 1 or max_workers <= 1:
        return [execute(db, sql, timeout_s, max_rows) for db, sql in jobs]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(lambda j: execute(j[0], j[1], timeout_s, max_rows), jobs))
