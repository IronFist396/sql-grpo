import json
import os

import pytest

from sql_grpo.data import apply_training_filters, build_rows, difficulty_filter, load_jsonl, save_jsonl


@pytest.fixture(scope="module")
def spider_like(fixture_root):
    examples = [
        {"db_id": "shop", "question": "Names in Paris?", "query": "SELECT name FROM customer WHERE city = 'Paris'"},
        {"db_id": "shop", "question": "Customers in Rome?", "query": "SELECT name FROM customer WHERE city = 'Rome'"},
        {"db_id": "shop", "question": "How many in Rome?", "query": "SELECT COUNT(*) FROM customer WHERE city = 'Rome'"},
        {"db_id": "shop", "question": "Max age in Rome?", "query": "SELECT MAX(age) FROM customer WHERE city = 'Rome'"},
        {"db_id": "shop", "question": "Broken", "query": "SELECT nope FROM customer"},
        {"db_id": "shop", "question": "How many customers?", "query": "SELECT COUNT(*) FROM customer"},
    ]
    for name in ("train_spider.json", "dev.json"):
        with open(os.path.join(fixture_root, name), "w") as f:
            json.dump(examples, f)
    return fixture_root


def test_build_rows_drops_failing_gold(spider_like):
    rows, stats = build_rows(spider_like, "dev")
    assert stats["dropped_gold_error"] == 1
    assert len(rows) == 5
    assert [r["idx"] for r in rows] == [0, 1, 2, 3, 5]


def test_training_filters(spider_like):
    rows, _ = build_rows(spider_like, "train")
    kept, stats = apply_training_filters(rows)
    assert stats["dropped_empty_gold"] == 1  # Rome names -> empty
    assert stats["dropped_single_zero_or_null"] == 2  # COUNT = 0, MAX = NULL
    assert [r["question"] for r in kept] == ["Names in Paris?", "How many customers?"]


def test_difficulty_filter():
    rows = [{"idx": i} for i in range(4)]
    rewards = [[1.0] * 8, [0.0] * 8, [0.1] * 8, [1.0, 0.0] * 4]
    kept, stats = difficulty_filter(rows, rewards, train_size=10)
    assert stats["all_correct"] == 1 and stats["all_same_not_correct"] == 2
    assert kept == [{"idx": 3, "base_pass_rate": 0.5}]


def test_difficulty_filter_keeps_bonus_only_variation():
    kept, _ = difficulty_filter([{"idx": 0}], [[0.1, 0.0] * 4], train_size=10)
    assert len(kept) == 1  # rewards differ, so GRPO gets a signal


def test_jsonl_roundtrip(tmp_path):
    rows = [{"a": 1, "b": "x"}, {"a": 2, "b": "é"}]
    p = str(tmp_path / "r.jsonl")
    save_jsonl(rows, p)
    assert load_jsonl(p) == rows
