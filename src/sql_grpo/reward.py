"""Execution-based reward for GRPO.

    1.0  SQL extracted, executes, and its result matches gold
    0.1  SQL extracted and executes, but the result differs (exec_bonus)
    0.0  no SQL / rejected / error / timeout

The same scoring is used for evaluation (evaluate.py), so train and eval agree.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .compare import order_matters, results_match
from .executor import ExecResult, execute
from .extract import extract_sql

STATUSES = ("correct", "wrong", "no_sql", "rejected", "error", "timeout")


@dataclass
class Outcome:
    status: str  # one of STATUSES
    reward: float
    pred_sql: str | None = None
    error: str | None = None

    @property
    def correct(self) -> bool:
        return self.status == "correct"

    @property
    def executable(self) -> bool:
        return self.status in ("correct", "wrong")


_gold_cache: dict[tuple[str, str], ExecResult] = {}
_gold_lock = threading.Lock()


GOLD_TIMEOUT_S = 30.0  # gold queries are trusted; a short timeout only fails them when the CPU is busy


def gold_result(db_path: str, gold_sql: str, timeout_s: float = GOLD_TIMEOUT_S, max_rows: int = 10_000) -> ExecResult:
    """Execute (once) and cache the gold query. Failures are not cached, so a transient one is retried."""
    key = (db_path, gold_sql)
    with _gold_lock:
        hit = _gold_cache.get(key)
    if hit is not None:
        return hit
    res = execute(db_path, gold_sql, timeout_s=max(timeout_s, GOLD_TIMEOUT_S), max_rows=max_rows)
    if res.status == "ok":
        with _gold_lock:
            _gold_cache[key] = res
    return res


def warm_gold_cache(rows: list[dict], max_rows: int = 10_000, max_workers: int = 4) -> list[dict]:
    """Run every gold query up front; return the rows whose gold executes (drop the rest, with a message)."""
    jobs = [(r["db_path"], r["gold_sql"]) for r in rows]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        res = list(pool.map(lambda j: gold_result(j[0], j[1], max_rows=max_rows), jobs))
    kept = [r for r, g in zip(rows, res) if g.status == "ok"]
    if len(kept) != len(rows):
        print(f"[reward] dropped {len(rows) - len(kept)} rows whose gold query fails", flush=True)
    return kept


def completion_text(completion) -> str:
    """TRL passes strings (standard format) or [{'role': 'assistant', 'content': ...}] (conversational)."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[0], dict):
        return completion[0].get("content") or ""
    return str(completion)


def score_sql(
    pred_sql: str | None,
    db_path: str,
    gold_sql: str,
    *,
    timeout_s: float = 3.0,
    max_rows: int = 10_000,
    exec_bonus: float = 0.1,
    gold_errors: str = "raise",
) -> Outcome:
    """gold_errors="raise" (eval: must never happen silently) or "zero" (training: reward 0 for the whole
    group, which gives zero advantage, i.e. the prompt is skipped instead of crashing a multi-hour run)."""
    if pred_sql is None:
        return Outcome("no_sql", 0.0)
    gold = gold_result(db_path, gold_sql, max_rows=max_rows)
    if gold.status != "ok":
        if gold_errors == "zero":
            print(f"[reward] WARNING gold query failed ({gold.status}); scoring 0: {gold_sql[:120]}", flush=True)
            return Outcome("error", 0.0, pred_sql, f"gold failed: {gold.status}")
        raise ValueError(f"gold query failed ({gold.status}: {gold.error}); filter such examples out first")
    pred = execute(db_path, pred_sql, timeout_s=timeout_s, max_rows=max_rows)
    if pred.status != "ok":
        return Outcome(pred.status, 0.0, pred_sql, pred.error)
    if results_match(pred.rows, gold.rows, order_matters(gold_sql)):
        return Outcome("correct", 1.0, pred_sql)
    return Outcome("wrong", exec_bonus, pred_sql)


def score_completion(text: str, db_path: str, gold_sql: str, **kw) -> Outcome:
    return score_sql(extract_sql(text), db_path, gold_sql, **kw)


def score_batch(
    texts: list[str], db_paths: list[str], gold_sqls: list[str], *, max_workers: int = 4, **kw
) -> list[Outcome]:
    jobs = list(zip(texts, db_paths, gold_sqls))
    if max_workers <= 1 or len(jobs) <= 1:
        return [score_completion(t, d, g, **kw) for t, d, g in jobs]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(lambda j: score_completion(j[0], j[1], j[2], **kw), jobs))


def make_reward_functions(
    timeout_s: float = 3.0, max_rows: int = 10_000, exec_bonus: float = 0.1, max_workers: int = 4
):
    """Return (reward_funcs, reward_weights) for TRL's GRPOTrainer.

    The first function is the real reward. The others have weight 0: they only exist so TRL logs
    their batch means as side metrics (rewards/frac_correct/mean, ...). They reuse the outcomes the
    main reward just computed, so nothing is executed twice.
    """
    last: dict[tuple[str, str, str], Outcome] = {}
    kw = dict(timeout_s=timeout_s, max_rows=max_rows, exec_bonus=exec_bonus, gold_errors="zero")

    def _outcomes(completions, db_path, gold_sql) -> list[Outcome]:
        texts = [completion_text(c) for c in completions]
        keys = list(zip(texts, db_path, gold_sql))
        missing = [k for k in keys if k not in last]
        if missing:
            outs = score_batch([k[0] for k in missing], [k[1] for k in missing], [k[2] for k in missing],
                               max_workers=max_workers, **kw)
            last.update(zip(missing, outs))
        return [last[k] for k in keys]

    def sql_execution_reward(prompts=None, completions=None, db_path=None, gold_sql=None, **kwargs):
        last.clear()
        return [o.reward for o in _outcomes(completions, db_path, gold_sql)]

    def _metric(name, pred):
        def fn(prompts=None, completions=None, db_path=None, gold_sql=None, **kwargs):
            return [1.0 if pred(o) else 0.0 for o in _outcomes(completions, db_path, gold_sql)]

        fn.__name__ = name
        return fn

    funcs = [
        sql_execution_reward,
        _metric("frac_correct", lambda o: o.correct),
        _metric("frac_executable", lambda o: o.executable),
        _metric("frac_no_sql", lambda o: o.status == "no_sql"),
        _metric("frac_timeout", lambda o: o.status == "timeout"),
    ]
    weights = [1.0, 0.0, 0.0, 0.0, 0.0]
    return funcs, weights
