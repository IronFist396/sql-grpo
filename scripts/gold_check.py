"""M2 sanity check: score Spider dev gold SQL as if it were model output. Must give 100%.

    python scripts/gold_check.py --spider-root path/to/spider [--out results/gold_greedy.jsonl]

Also prints 5 random prompts (message form) and the training-filter counts.
The written gold_greedy.jsonl can be fed to testsuite_score.py, which must also give 100%.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sql_grpo.data import apply_training_filters, build_rows, save_jsonl  # noqa: E402
from sql_grpo.evaluate import greedy_report, score_greedy  # noqa: E402
from sql_grpo.prompts import build_messages  # noqa: E402
from sql_grpo.schema import serialize_schema  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spider-root", required=True)
    ap.add_argument("--out", default="results/gold_greedy.jsonl")
    args = ap.parse_args()

    dev, dev_stats = build_rows(args.spider_root, "dev")
    print("dev build:", dev_stats)
    recs = score_greedy(dev, [f"```sql\n{r['gold_sql']}\n```" for r in dev])
    rep = greedy_report(recs, "gold")
    print("gold-vs-gold:", json.dumps(rep, indent=2))
    bad = [r for r in recs if not r["correct"]]
    for r in bad[:10]:
        print("MISMATCH:", r["idx"], r["db_id"], r["status"], r["error"], r["gold_sql"])
    save_jsonl(recs, args.out)

    train, train_stats = build_rows(args.spider_root, "train")
    print("train build:", train_stats)
    _, filt = apply_training_filters(train)
    print("train filters:", filt)

    for r in random.Random(0).sample(dev, 5):
        print("=" * 80)
        for m in build_messages(serialize_schema(r["db_path"]), r["question"]):
            print(f"[{m['role']}]\n{m['content']}\n")
    sys.exit(0 if rep["exec_accuracy"] == 1.0 else 1)


if __name__ == "__main__":
    main()
