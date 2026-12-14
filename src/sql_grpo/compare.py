"""Compare predicted and gold result sets.

- Cells are normalised (floats rounded to 4 dp, 1 == 1.0, strings stripped).
- Column order is NOT significant: a prediction matches if some permutation of its columns matches gold.
- Row order matters only if the gold query has ORDER BY; otherwise rows are compared as multisets.
- Empty vs empty counts as a match (training removes empty-gold examples, see data.py).
"""

from __future__ import annotations

import re
from collections import Counter

_ORDER_BY_RE = re.compile(r"\border\s+by\b", re.IGNORECASE)
MAX_COLUMN_MAPPINGS = 1000


def order_matters(gold_sql: str) -> bool:
    return bool(_ORDER_BY_RE.search(gold_sql or ""))


def normalize_cell(v):
    if v is None:
        return None
    if isinstance(v, bool):
        v = int(v)
    if isinstance(v, (int, float)):
        f = round(float(v), 4)
        return 0.0 if f == 0 else f  # fold -0.0
    if isinstance(v, bytes):
        v = v.decode("utf-8", errors="replace")
    if isinstance(v, str):
        return v.strip()
    return v


def normalize_rows(rows) -> list[tuple]:
    return [tuple(normalize_cell(c) for c in r) for r in rows]


def _rows_equal(pred: list[tuple], gold: list[tuple], ordered: bool) -> bool:
    return pred == gold if ordered else Counter(pred) == Counter(gold)


def _candidate_mappings(pred: list[tuple], gold: list[tuple], ncol: int):
    """Yield permutations perm where pred column perm[j] could be gold column j (same value multiset)."""
    pred_cols = [Counter(r[i] for r in pred) for i in range(ncol)]
    gold_cols = [Counter(r[j] for r in gold) for j in range(ncol)]
    options = [[i for i in range(ncol) if pred_cols[i] == gold_cols[j]] for j in range(ncol)]
    if any(not o for o in options):
        return
    perm: list[int] = []
    used: set[int] = set()

    def backtrack(j):
        if j == ncol:
            yield tuple(perm)
            return
        for i in options[j]:
            if i not in used:
                used.add(i)
                perm.append(i)
                yield from backtrack(j + 1)
                perm.pop()
                used.discard(i)

    yield from backtrack(0)


def results_match(pred_rows, gold_rows, order_matters: bool) -> bool:
    pred = normalize_rows(pred_rows or [])
    gold = normalize_rows(gold_rows or [])
    if not pred and not gold:
        return True
    if len(pred) != len(gold):
        return False
    ncol = len(gold[0])
    if any(len(r) != ncol for r in pred) or any(len(r) != ncol for r in gold):
        return False
    if _rows_equal(pred, gold, order_matters):
        return True
    for k, perm in enumerate(_candidate_mappings(pred, gold, ncol)):
        if k >= MAX_COLUMN_MAPPINGS:
            break
        permuted = [tuple(r[i] for i in perm) for r in pred]
        if _rows_equal(permuted, gold, order_matters):
            return True
    return False
