"""Notebook 01 pipeline, run as a fresh process: `python -u -m sql_grpo.run_base_sampling [--quick]`.

Running in a fresh process (not the notebook kernel) means the just-installed packages are always the ones
loaded, so there are no stale-module errors and no kernel restarts.

Steps (base model, same vLLM engine the trained model will use):
  1. dev rows                  -> dev_rows.jsonl, dev_stats.json
  2. greedy eval on dev        -> base_greedy.jsonl, base_report.json
  3. pass@k samples on dev     -> base_samples.jsonl, base_passk.json
  4. training-set filter       -> train_filtered.jsonl, filter_stats.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import time


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny run (QUICK_N prompts) to check the pipeline")
    ap.add_argument("--quick-n", type=int, default=50)
    ap.add_argument("--input-root", default="/kaggle/input")
    ap.add_argument("--results-dir", default="/kaggle/working/results")
    ap.add_argument("--skip-greedy", action="store_true")
    ap.add_argument("--skip-passk", action="store_true")
    ap.add_argument("--skip-filter", action="store_true")
    args = ap.parse_args(argv)

    from .analysis import bucket_fractions
    from .config import Config, find_spider_root
    from .data import apply_training_filters, build_rows, difficulty_filter, save_jsonl
    from .evaluate import greedy_report, passk_report, score_greedy, score_samples, write_json
    from . import generate as G

    t0 = time.time()
    cfg = Config(spider_root=find_spider_root(args.input_root), results_dir=args.results_dir)
    R = cfg.results_dir
    os.makedirs(R, exist_ok=True)
    print("Spider root:", cfg.spider_root, "| results:", R, "| quick:", args.quick, flush=True)
    exec_kw = dict(max_workers=cfg.exec_workers, timeout_s=cfg.exec_timeout_s, max_rows=cfg.max_rows,
                   exec_bonus=cfg.exec_bonus)

    model, tokenizer = G.load_model(cfg)
    print(f"model loaded in {time.time() - t0:.0f}s", flush=True)

    # 1. dev rows
    dev_rows, dev_stats = build_rows(cfg.spider_root, "dev", tokenizer, cfg.max_prompt_tokens,
                                     cfg.exec_timeout_s, cfg.max_rows, cfg.exec_workers)
    print("dev:", dev_stats, flush=True)
    if args.quick:
        dev_rows = dev_rows[: args.quick_n]
    save_jsonl(dev_rows, f"{R}/dev_rows.jsonl")
    write_json(dev_stats, f"{R}/dev_stats.json")
    print("example prompt:\n" + dev_rows[0]["prompt"], flush=True)
    prompts = [r["prompt"] for r in dev_rows]

    # 2. greedy
    if not args.skip_greedy:
        t = time.time()
        outs = G.generate(model, prompts, n=1, temperature=0.0, max_tokens=cfg.eval_max_new_tokens,
                          cache_path=f"{R}/cache_base_greedy.jsonl")
        recs = score_greedy(dev_rows, [o[0] for o in outs], **exec_kw)
        save_jsonl(recs, f"{R}/base_greedy.jsonl")
        rep = greedy_report(recs, cfg.model_name)
        rep["buckets"] = bucket_fractions(recs)
        rep["seconds"] = round(time.time() - t)
        write_json(rep, f"{R}/base_report.json")
        print(json.dumps(rep, indent=2), flush=True)
        for r in recs[:3]:
            print("-" * 80, "\nQ:", r["question"], "\nRAW:", r["pred_raw"], "\nSTATUS:", r["status"], r["error"] or "")

    # 3. pass@k samples
    if not args.skip_passk:
        t = time.time()
        outs = G.generate(model, prompts, n=cfg.passk_n, temperature=cfg.temperature,
                          max_tokens=cfg.eval_max_new_tokens, cache_path=f"{R}/cache_base_samples.jsonl")
        srecs = score_samples(dev_rows, outs, **exec_kw)
        save_jsonl(srecs, f"{R}/base_samples.jsonl")
        pk = passk_report(srecs)
        write_json(pk, f"{R}/base_passk.json")
        print("pass@k:", pk, f"({time.time() - t:.0f}s)", flush=True)

    # 4. training-set difficulty filter
    if not args.skip_filter:
        t = time.time()
        train_rows, train_stats = build_rows(cfg.spider_root, "train", tokenizer, cfg.max_prompt_tokens,
                                             cfg.exec_timeout_s, cfg.max_rows, cfg.exec_workers)
        train_rows, tf_stats = apply_training_filters(train_rows, cfg.exec_timeout_s, cfg.max_rows)
        print("train build:", train_stats, "\ntraining filters:", tf_stats, flush=True)
        pool = train_rows[:]
        random.Random(cfg.seed).shuffle(pool)
        if args.quick:
            pool = pool[: args.quick_n]
        elif cfg.filter_pool_size:
            pool = pool[: cfg.filter_pool_size]
        outs = G.generate(model, [r["prompt"] for r in pool], n=cfg.filter_num_samples,
                          temperature=cfg.temperature, max_tokens=cfg.max_completion_length,
                          cache_path=f"{R}/cache_filter.jsonl")
        srecs = score_samples(pool, outs, **exec_kw)
        kept, dstats = difficulty_filter(pool, [r["rewards"] for r in srecs], cfg.train_size, cfg.seed)
        save_jsonl(kept, f"{R}/train_filtered.jsonl")
        stats = {"build": train_stats, "training_filters": tf_stats, "difficulty": dstats,
                 "pool_mean_pass_rate": sum(r["n_correct"] / r["n"] for r in srecs) / len(srecs),
                 "seconds": round(time.time() - t)}
        write_json(stats, f"{R}/filter_stats.json")
        print(json.dumps(stats, indent=2), flush=True)

    for p in glob.glob(f"{R}/cache_*.jsonl"):
        os.remove(p)
    print("outputs:", sorted(os.listdir(R)))
    print(f"DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
