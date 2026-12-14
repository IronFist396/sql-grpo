"""Score predictions (from any model/engine) against Spider gold with the training reward's scorer.

Prediction files are JSONL, one record per example:
    greedy:  {idx, db_id, question, gold_sql, pred_raw, pred_sql, status, error, correct}
    samples: {idx, db_id, gold_sql, n, n_correct, statuses}
"""

from __future__ import annotations

import datetime as _dt
import json
import os

from .reward import score_batch
from .stats import mean_pass_at_k


def score_greedy(rows: list[dict], raw_outputs: list[str], *, max_workers: int = 4, **kw) -> list[dict]:
    assert len(rows) == len(raw_outputs)
    outs = score_batch(raw_outputs, [r["db_path"] for r in rows], [r["gold_sql"] for r in rows],
                       max_workers=max_workers, **kw)
    return [
        {
            "idx": r["idx"],
            "db_id": r["db_id"],
            "question": r["question"],
            "gold_sql": r["gold_sql"],
            "pred_raw": raw,
            "pred_sql": o.pred_sql,
            "status": o.status,
            "error": o.error,
            "correct": o.correct,
        }
        for r, raw, o in zip(rows, raw_outputs, outs)
    ]


def score_samples(rows: list[dict], samples: list[list[str]], *, max_workers: int = 4, **kw) -> list[dict]:
    """Score n samples per row. Returns one record per row with the number correct (for pass@k)."""
    assert len(rows) == len(samples)
    flat_txt, flat_db, flat_gold, owner = [], [], [], []
    for i, (r, ss) in enumerate(zip(rows, samples)):
        for s in ss:
            flat_txt.append(s)
            flat_db.append(r["db_path"])
            flat_gold.append(r["gold_sql"])
            owner.append(i)
    outs = score_batch(flat_txt, flat_db, flat_gold, max_workers=max_workers, **kw)
    per_row: list[list] = [[] for _ in rows]
    for i, o in zip(owner, outs):
        per_row[i].append(o)
    return [
        {
            "idx": r["idx"],
            "db_id": r["db_id"],
            "gold_sql": r["gold_sql"],
            "n": len(os_),
            "n_correct": sum(o.correct for o in os_),
            "rewards": [o.reward for o in os_],
            "statuses": [o.status for o in os_],
        }
        for r, os_ in zip(rows, per_row)
    ]


def greedy_report(records: list[dict], model_id: str, adapter_id: str | None = None) -> dict:
    n = len(records)
    frac = lambda pred: sum(1 for r in records if pred(r)) / n  # noqa: E731
    return {
        "model_id": model_id,
        "adapter_id": adapter_id,
        "n": n,
        "exec_accuracy": frac(lambda r: r["correct"]),
        "executable_rate": frac(lambda r: r["status"] in ("correct", "wrong")),
        "no_sql_rate": frac(lambda r: r["status"] == "no_sql"),
        "timeout_rate": frac(lambda r: r["status"] == "timeout"),
        "error_rate": frac(lambda r: r["status"] == "error"),
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }


def passk_report(sample_records: list[dict], ks=(1, 4, 16)) -> dict[str, float]:
    counts = [(r["n"], r["n_correct"]) for r in sample_records]
    n = min(c[0] for c in counts)
    return {f"pass@{k}": mean_pass_at_k(counts, k) for k in ks if k <= n}


def write_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
