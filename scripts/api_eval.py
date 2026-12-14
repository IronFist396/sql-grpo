"""Reference row: greedy predictions from an API model (GLM) with the exact same prompt and scorer.

Config via environment (never commit the key):
    GLM_API_KEY      required
    GLM_BASE_URL     OpenAI-compatible base URL, e.g. https://api.z.ai/api/paas/v4
    GLM_MODEL        exact model id (recorded in the report)
    GLM_EXTRA_BODY   optional JSON merged into the request, e.g. '{"thinking": {"type": "disabled"}}'
    GLM_MAX_TOKENS   optional, default 512

Usage:
    python scripts/api_eval.py --spider-root path/to/spider --rows results/dev_rows.jsonl

--rows (written by notebook 01) guarantees the same dev examples as the Qwen runs. Raw responses are cached in
results/glm_raw.jsonl; rerunning skips finished examples. Only public Spider schemas/questions are sent.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sql_grpo.data import build_rows, load_jsonl, rebase_db_paths, save_jsonl  # noqa: E402
from sql_grpo.evaluate import greedy_report, score_greedy, write_json  # noqa: E402
from sql_grpo.prompts import build_messages  # noqa: E402
from sql_grpo.schema import serialize_schema  # noqa: E402


def chat(base_url: str, key: str, model: str, messages: list[dict], max_tokens: int, extra: dict) -> str:
    body = {"model": model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens, **extra}
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "sql-grpo-eval"},
    )
    delay = 2.0
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())
            return data["choices"][0]["message"].get("content") or ""
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 7:
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            raise RuntimeError(f"HTTP {e.code}: {e.read()[:500]!r}") from e
        except (urllib.error.URLError, TimeoutError):
            if attempt < 7:
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            raise
    raise RuntimeError("unreachable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spider-root", required=True)
    ap.add_argument("--rows", default=None, help="dev_rows.jsonl from notebook 01 (recommended)")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--name", default="glm")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between requests (rate limits)")
    args = ap.parse_args()

    key, base, model = os.environ["GLM_API_KEY"], os.environ["GLM_BASE_URL"], os.environ["GLM_MODEL"]
    extra = json.loads(os.environ.get("GLM_EXTRA_BODY", "{}"))
    max_tokens = int(os.environ.get("GLM_MAX_TOKENS", "512"))

    if args.rows:
        rows = rebase_db_paths(load_jsonl(args.rows), args.spider_root)
    else:
        rows, _ = build_rows(args.spider_root, "dev")
    if args.limit:
        rows = rows[: args.limit]

    raw_path = os.path.join(args.results_dir, f"{args.name}_raw.jsonl")
    cache = {}
    if os.path.exists(raw_path):
        cache = {r["idx"]: r["raw"] for r in load_jsonl(raw_path)}
    os.makedirs(args.results_dir, exist_ok=True)
    with open(raw_path, "a", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            if r["idx"] in cache:
                continue
            msgs = build_messages(serialize_schema(r["db_path"]), r["question"])
            cache[r["idx"]] = chat(base, key, model, msgs, max_tokens, extra)
            f.write(json.dumps({"idx": r["idx"], "model": model, "raw": cache[r["idx"]]}, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(rows)}", flush=True)
            if args.sleep:
                time.sleep(args.sleep)

    recs = score_greedy(rows, [cache[r["idx"]] for r in rows])
    save_jsonl(recs, os.path.join(args.results_dir, f"{args.name}_greedy.jsonl"))
    rep = greedy_report(recs, model_id=model)
    rep["extra_body"] = extra
    write_json(rep, os.path.join(args.results_dir, f"{args.name}_report.json"))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
