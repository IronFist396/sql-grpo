"""Pull a single SQL query out of a model completion."""

from __future__ import annotations

import re

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_SQL_BLOCK_RE = re.compile(r"```[ \t]*sql[ \t]*\n?(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_BLOCK_RE = re.compile(r"```[ \t]*[A-Za-z0-9_+-]*[ \t]*\n(.*?)```", re.DOTALL)


def strip_think(text: str) -> str:
    return _THINK_RE.sub("", text)


def split_statements(sql: str) -> list[str]:
    """Split on ';' outside quotes and comments. Returns non-empty stripped statements."""
    parts, buf = [], []
    i, n = 0, len(sql)
    quote = None
    while i < n:
        ch = sql[i]
        if quote:
            buf.append(ch)
            if ch == quote:
                if i + 1 < n and sql[i + 1] == quote:  # escaped quote ('' or "")
                    buf.append(sql[i + 1])
                    i += 1
                else:
                    quote = None
        elif ch in ("'", '"', "`"):
            quote = ch
            buf.append(ch)
        elif ch == "[":
            j = sql.find("]", i)
            j = n - 1 if j == -1 else j
            buf.append(sql[i : j + 1])
            i = j
        elif sql.startswith("--", i):
            j = sql.find("\n", i)
            j = n if j == -1 else j
            buf.append(sql[i:j])
            i = j - 1
        elif sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            j = n if j == -1 else j + 2
            buf.append(sql[i:j])
            i = j - 1
        elif ch == ";":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


_BARE_SQL_RE = re.compile(r"^\s*(?:sql\s*\n)?\s*((?:SELECT|WITH)\b.*)$", re.DOTALL | re.IGNORECASE)


def extract_sql(text: str | None) -> str | None:
    """Return the single SQL statement in the completion, or None.

    Takes the last ```sql block (fallback: last fenced block of any kind). If there is no fenced block,
    accepts a bare answer that starts with SELECT/WITH (Qwen3 non-thinking often answers with plain SQL
    despite the instruction). Strips a trailing ';' and rejects multi-statement answers.
    """
    if not text:
        return None
    text = strip_think(text)
    blocks = _SQL_BLOCK_RE.findall(text) or _ANY_BLOCK_RE.findall(text)
    if blocks:
        candidate = blocks[-1]
    else:
        m = _BARE_SQL_RE.match(text)
        if not m:
            return None
        candidate = m.group(1)
    statements = split_statements(candidate)
    if len(statements) != 1:
        return None
    return statements[0]
