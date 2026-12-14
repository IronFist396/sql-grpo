"""Load Spider, build prompt rows, apply filters, and save/load row files (JSONL).

A row is a plain dict:
    {idx, db_id, db_path, question, gold_sql, prompt}
`prompt` is the chat-templated string (filled only when a tokenizer is given).
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from .prompts import build_messages, format_prompt
from .reward import gold_result
from .schema import serialize_schema

SPLIT_FILES = {"train": "train_spider.json", "dev": "dev.json"}


def db_path_for(spider_root: str, db_id: str) -> str:
    return os.path.join(spider_root, "database", db_id, f"{db_id}.sqlite")


def load_split(spider_root: str, split: str) -> list[dict]:
    with open(os.path.join(spider_root, SPLIT_FILES[split]), encoding="utf-8") as f:
        return json.load(f)


def build_rows(
    spider_root: str,
    split: str,
    tokenizer=None,
    max_prompt_tokens: int = 1024,
    timeout_s: float = 3.0,
    max_rows: int = 10_000,
    max_workers: int = 4,
    limit: int | None = None,
) -> tuple[list[dict], dict]:
    """Build rows for a split, dropping examples whose gold query fails/times out or whose prompt is too long."""
    raw = load_split(spider_root, split)
    if limit:
        raw = raw[:limit]
    stats = Counter(total=len(raw))

    def gold_ok(ex):
        return gold_result(db_path_for(spider_root, ex["db_id"]), ex["query"], timeout_s, max_rows)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        golds = list(pool.map(gold_ok, raw))

    rows = []
    for idx, (ex, gold) in enumerate(zip(raw, golds)):
        if gold.status != "ok":
            stats[f"dropped_gold_{gold.status}"] += 1
            continue
        db_path = db_path_for(spider_root, ex["db_id"])
        messages = build_messages(serialize_schema(db_path), ex["question"])
        prompt = ""
        if tokenizer is not None:
            prompt = format_prompt(tokenizer, messages)
            if len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) > max_prompt_tokens:
                stats["dropped_prompt_too_long"] += 1
                continue
        rows.append(
            {
                "idx": idx,
                "db_id": ex["db_id"],
                "db_path": db_path,
                "question": ex["question"],
                "gold_sql": ex["query"],
                "prompt": prompt,
            }
        )
    stats["kept"] = len(rows)
    return rows, dict(stats)


def _is_guessable(rows: list[tuple]) -> bool:
    """A single cell that is 0 or NULL can be hit by a lazy query; drop it from training."""
    if len(rows) == 1 and len(rows[0]) == 1:
        v = rows[0][0]
        return v is None or (isinstance(v, (int, float)) and v == 0)
    return False


def apply_training_filters(rows: list[dict], timeout_s: float = 3.0, max_rows: int = 10_000) -> tuple[list[dict], dict]:
    """Remove examples a lazy query could score 1.0 on: empty gold results and single 0/NULL cells."""
    kept, stats = [], Counter(total=len(rows))
    for r in rows:
        gold = gold_result(r["db_path"], r["gold_sql"], timeout_s, max_rows)
        if not gold.rows:
            stats["dropped_empty_gold"] += 1
        elif _is_guessable(gold.rows):
            stats["dropped_single_zero_or_null"] += 1
        else:
            kept.append(r)
    stats["kept"] = len(kept)
    return kept, dict(stats)


def difficulty_filter(rows: list[dict], rewards: list[list[float]], train_size: int, seed: int = 42):
    """Keep prompts whose sampled rewards are not all equal (they give GRPO a learning signal).

    `rewards[i]` are the base model's rewards for rows[i]'s samples. Adds `base_pass_rate` to each kept row.
    """
    assert len(rows) == len(rewards)
    stats = Counter(pool=len(rows))
    kept = []
    for r, rs in zip(rows, rewards):
        if all(x == 1.0 for x in rs):
            stats["all_correct"] += 1
        elif len(set(rs)) == 1:
            stats["all_same_not_correct"] += 1
        else:
            kept.append({**r, "base_pass_rate": sum(x == 1.0 for x in rs) / len(rs)})
    stats["informative"] = len(kept)
    random.Random(seed).shuffle(kept)
    kept = kept[:train_size]
    stats["kept"] = len(kept)
    return kept, dict(stats)


def save_jsonl(rows: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rebase_db_paths(rows: list[dict], spider_root: str) -> list[dict]:
    """Recompute db_path for rows saved on another machine/notebook."""
    return [{**r, "db_path": db_path_for(spider_root, r["db_id"])} for r in rows]


def to_hf_dataset(rows: list[dict]):
    from datasets import Dataset  # optional dependency

    cols = ["prompt", "db_id", "db_path", "gold_sql", "question"]
    return Dataset.from_dict({c: [r[c] for r in rows] for c in cols})
