"""Error buckets and base-vs-trained comparison."""

from __future__ import annotations

import csv
import os
from collections import Counter

BUCKETS = ("correct", "wrong_result", "error_schema", "error_other", "timeout", "rejected", "no_sql")
_SCHEMA_ERRORS = ("no such column", "no such table", "ambiguous column")


def bucket(record: dict) -> str:
    status = record["status"]
    if status == "correct":
        return "correct"
    if status == "wrong":
        return "wrong_result"
    if status == "error":
        msg = (record.get("error") or "").lower()
        return "error_schema" if any(s in msg for s in _SCHEMA_ERRORS) else "error_other"
    if status in ("timeout", "rejected", "no_sql"):
        return status
    raise ValueError(f"unknown status {status!r}")


def bucket_fractions(records: list[dict]) -> dict[str, float]:
    counts = Counter(bucket(r) for r in records)
    n = len(records)
    return {b: counts.get(b, 0) / n for b in BUCKETS}


def compare_runs(before: list[dict], after: list[dict]) -> dict[str, list[dict]]:
    """Pair records by idx; return examples fixed (wrong -> right) and broken (right -> wrong)."""
    after_by_idx = {r["idx"]: r for r in after}
    fixed, broken = [], []
    for b in before:
        a = after_by_idx.get(b["idx"])
        if a is None:
            continue
        pair = {
            "idx": b["idx"],
            "db_id": b["db_id"],
            "question": b["question"],
            "gold_sql": b["gold_sql"],
            "before_sql": b.get("pred_sql"),
            "before_bucket": bucket(b),
            "after_sql": a.get("pred_sql"),
            "after_bucket": bucket(a),
        }
        if a["correct"] and not b["correct"]:
            fixed.append(pair)
        elif b["correct"] and not a["correct"]:
            broken.append(pair)
    return {"fixed": fixed, "broken": broken}


def write_comparison_csv(before: list[dict], after: list[dict], path: str) -> dict[str, int]:
    res = compare_runs(before, after)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = ["change", "idx", "db_id", "question", "gold_sql", "before_sql", "before_bucket", "after_sql", "after_bucket"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for change in ("fixed", "broken"):
            for p in res[change]:
                w.writerow({"change": change, **p})
    return {k: len(v) for k, v in res.items()}
