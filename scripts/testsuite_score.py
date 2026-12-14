"""Official Spider test-suite execution accuracy, per example, with difficulty (local CPU).

Setup (once):
    git clone https://github.com/taoyds/test-suite-sql-eval ../test-suite-sql-eval
    pip install -r ../test-suite-sql-eval/requirements.txt   # e.g. nltk, sqlparse
    # download the test-suite databases linked from that repo's README and unzip them

Usage:
    python scripts/testsuite_score.py --pred results/base_greedy.jsonl \
        --testsuite-repo ../test-suite-sql-eval --db-dir ../testsuite_databases/database

Writes results/<name>_testsuite.jsonl ({idx, db_id, hardness, correct}) and prints accuracy by difficulty.

Safety: predictions our sandbox rejected (non-SELECT) or that had no SQL are scored 0 WITHOUT being sent to
the test-suite executor, because that executor runs queries on the test databases without a read-only guard.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

LEVELS = ("easy", "medium", "hard", "extra")


def load_testsuite(repo: str):
    sys.path.insert(0, os.path.abspath(repo))
    # Expected upstream layout: exec_eval.py, process_sql.py, evaluation.py. Not verified against the
    # current repo: if an import fails, check the clone and adjust these names.
    from exec_eval import eval_exec_match  # type: ignore
    from evaluation import Evaluator  # type: ignore
    from process_sql import Schema, get_schema, get_sql  # type: ignore

    return eval_exec_match, Evaluator, Schema, get_schema, get_sql


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="greedy predictions JSONL (from evaluate.score_greedy)")
    ap.add_argument("--testsuite-repo", required=True)
    ap.add_argument("--db-dir", required=True, help="test-suite 'database' folder (contains <db_id>/ dirs)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    eval_exec_match, Evaluator, Schema, get_schema, get_sql = load_testsuite(args.testsuite_repo)
    evaluator = Evaluator()
    out = args.out or args.pred.replace("_greedy.jsonl", "_testsuite.jsonl")
    if out == args.pred:
        out = args.pred + ".testsuite.jsonl"

    with open(args.pred, encoding="utf-8") as f:
        preds = [json.loads(line) for line in f if line.strip()]

    schemas = {}
    results = []
    for i, r in enumerate(preds):
        db = os.path.join(args.db_dir, r["db_id"], r["db_id"] + ".sqlite")
        if r["db_id"] not in schemas:
            schemas[r["db_id"]] = Schema(get_schema(db))
        try:
            hardness = evaluator.eval_hardness(get_sql(schemas[r["db_id"]], r["gold_sql"]))
        except Exception as e:  # a handful of gold queries trip the parser
            print(f"[warn] hardness parse failed for idx {r['idx']}: {e}")
            hardness = "unknown"
        if r["status"] in ("no_sql", "rejected") or not r.get("pred_sql"):
            correct = False
        else:
            try:
                correct = bool(eval_exec_match(db=db, p_str=r["pred_sql"], g_str=r["gold_sql"], plug_value=False,
                                               keep_distinct=False, progress_bar_for_each_datapoint=False))
            except Exception as e:
                print(f"[warn] exec match failed for idx {r['idx']}: {e}")
                correct = False
        results.append({"idx": r["idx"], "db_id": r["db_id"], "hardness": hardness, "correct": correct})
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(preds)}", flush=True)

    with open(out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    by = defaultdict(list)
    for r in results:
        by[r["hardness"]].append(r["correct"])
        by["all"].append(r["correct"])
    for k in (*LEVELS, "unknown", "all"):
        if by[k]:
            print(f"{k:>8}: {sum(by[k]) / len(by[k]):.4f}  (n={len(by[k])})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
