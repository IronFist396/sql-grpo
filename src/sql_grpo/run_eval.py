"""Notebook 03 pipeline, run as a fresh process: `python -u -m sql_grpo.run_eval`.

Evaluates the GRPO adapter on Spider dev with exactly the setup notebook 01 used for the base model
(same prompts, same vLLM engine, same scorer), then prints the base -> GRPO comparison.

  0. base greedy re-run (no adapter)  -> engine check: must agree with notebook 01's base_greedy.jsonl
  1. GRPO greedy                     -> grpo_greedy.jsonl, grpo_report.json
  2. GRPO pass@k (n=16, T=1.0)       -> grpo_samples.jsonl, grpo_passk.json
  3. comparison                      -> comparison.json, base_vs_grpo.csv

Inputs under --input-root: Spider, notebook 01's output (dev_rows.jsonl, base_*), notebook 02's output (final_adapter/).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import time


def _find(root: str, pattern: str) -> str:
    hits = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under {root}: attach notebooks 01 and 02's outputs as inputs")
    return hits[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="", help="adapter dir or HF repo id (default: final_adapter/ under inputs)")
    ap.add_argument("--input-root", default="/kaggle/input")
    ap.add_argument("--results-dir", default="/kaggle/working/results")
    ap.add_argument("--skip-passk", action="store_true")
    args = ap.parse_args(argv)

    from .analysis import bucket_fractions, write_comparison_csv
    from .config import Config, find_spider_root
    from .data import load_jsonl, rebase_db_paths, save_jsonl
    from .evaluate import greedy_report, passk_report, score_greedy, score_samples, write_json
    from .stats import bootstrap_ci, mcnemar_exact, paired_bootstrap_diff
    from . import generate as G

    t0 = time.time()
    cfg = Config(spider_root=find_spider_root(args.input_root), results_dir=args.results_dir)
    R = cfg.results_dir
    os.makedirs(R, exist_ok=True)
    adapter = args.adapter or os.path.dirname(_find(args.input_root, "final_adapter/adapter_config.json"))
    dev_rows = rebase_db_paths(load_jsonl(_find(args.input_root, "dev_rows.jsonl")), cfg.spider_root)
    base_path = _find(args.input_root, "base_greedy.jsonl")
    base = load_jsonl(base_path)
    # carry notebook 01's base files along so this notebook's output holds everything for the report
    for name in ["base_greedy.jsonl", "base_samples.jsonl", "base_report.json", "base_passk.json", "dev_rows.jsonl",
                 "filter_stats.json"]:
        src = os.path.join(os.path.dirname(base_path), name)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(R, name))
    for name in ["train_log.json", "train_summary.json"]:
        hits = glob.glob(os.path.join(args.input_root, "**", name), recursive=True)
        if hits:
            shutil.copy(hits[0], os.path.join(R, name))
    print(f"Spider root: {cfg.spider_root} | dev rows: {len(dev_rows)} | adapter: {adapter}", flush=True)
    assert [r["idx"] for r in base] == [r["idx"] for r in dev_rows], "base_greedy.jsonl and dev_rows.jsonl differ"

    exec_kw = dict(max_workers=cfg.exec_workers, timeout_s=cfg.exec_timeout_s, max_rows=cfg.max_rows,
                   exec_bonus=cfg.exec_bonus)
    model, tokenizer = G.load_model(cfg)
    lora = G.load_adapter(model, adapter)
    print(f"model + adapter loaded in {time.time() - t0:.0f}s", flush=True)
    prompts = [r["prompt"] for r in dev_rows]

    # 0. engine check: base model through this engine must reproduce notebook 01 (else the comparison is unfair)
    outs = G.generate(model, prompts, n=1, temperature=0.0, max_tokens=cfg.eval_max_new_tokens)
    rerun = score_greedy(dev_rows, [o[0] for o in outs], **exec_kw)
    agree = sum(a["correct"] == b["correct"] for a, b in zip(rerun, base)) / len(base)
    rerun_acc = sum(r["correct"] for r in rerun) / len(rerun)
    nb01_acc = sum(r["correct"] for r in base) / len(base)
    print(f"[check] base re-run EX {rerun_acc:.4f} vs notebook 01 {nb01_acc:.4f}; per-example agreement {agree:.4f}",
          flush=True)

    # 1. GRPO greedy
    t = time.time()
    outs = G.generate(model, prompts, n=1, temperature=0.0, max_tokens=cfg.eval_max_new_tokens, lora_request=lora,
                      cache_path=f"{R}/cache_grpo_greedy.jsonl")
    recs = score_greedy(dev_rows, [o[0] for o in outs], **exec_kw)
    save_jsonl(recs, f"{R}/grpo_greedy.jsonl")
    rep = greedy_report(recs, cfg.model_name, adapter)
    rep["buckets"] = bucket_fractions(recs)
    rep["seconds"] = round(time.time() - t)
    write_json(rep, f"{R}/grpo_report.json")
    print(json.dumps(rep, indent=2), flush=True)

    # 2. GRPO pass@k
    pk = None
    if not args.skip_passk:
        t = time.time()
        outs = G.generate(model, prompts, n=cfg.passk_n, temperature=cfg.temperature,
                          max_tokens=cfg.eval_max_new_tokens, lora_request=lora,
                          cache_path=f"{R}/cache_grpo_samples.jsonl")
        srecs = score_samples(dev_rows, outs, **exec_kw)
        save_jsonl(srecs, f"{R}/grpo_samples.jsonl")
        pk = passk_report(srecs)
        write_json(pk, f"{R}/grpo_passk.json")
        print("pass@k:", pk, f"({time.time() - t:.0f}s)", flush=True)

    # 3. comparison (same examples, paired)
    a = [float(r["correct"]) for r in base]
    b = [float(r["correct"]) for r in recs]
    d, lo, hi = paired_bootstrap_diff(a, b)
    mc = mcnemar_exact([x > 0 for x in a], [x > 0 for x in b])
    counts = write_comparison_csv(base, recs, f"{R}/base_vs_grpo.csv")
    base_pk_path = os.path.join(R, "base_passk.json")
    base_pk = json.load(open(base_pk_path)) if os.path.exists(base_pk_path) else None
    comp = {
        "n": len(a),
        "base_ex": bootstrap_ci(a), "grpo_ex": bootstrap_ci(b),
        "diff_pts": 100 * d, "diff_ci_pts": [100 * lo, 100 * hi],
        "mcnemar": mc, "csv_counts": counts,
        "base_buckets": bucket_fractions(base), "grpo_buckets": rep["buckets"],
        "base_passk": base_pk, "grpo_passk": pk,
        "engine_check": {"base_rerun_ex": rerun_acc, "nb01_base_ex": nb01_acc, "agreement": agree},
    }
    write_json(comp, f"{R}/comparison.json")

    print("\n" + "=" * 70)
    print(f"Spider dev, n = {len(a)} (our single-DB scorer; official test-suite scoring is done locally)")
    print(f"  base EX  {100 * comp['base_ex'][0]:.1f}  [{100 * comp['base_ex'][1]:.1f}, {100 * comp['base_ex'][2]:.1f}]")
    print(f"  GRPO EX  {100 * comp['grpo_ex'][0]:.1f}  [{100 * comp['grpo_ex'][1]:.1f}, {100 * comp['grpo_ex'][2]:.1f}]")
    print(f"  diff     {100 * d:+.1f} pts  [{100 * lo:+.1f}, {100 * hi:+.1f}]   "
          f"fixed {mc['fixed']} / broken {mc['broken']}, McNemar p = {mc['p_value']:.3g}")
    if base_pk and pk:
        print("  pass@k   " + "  ".join(f"{k}: {100 * base_pk[k]:.1f} -> {100 * pk[k]:.1f}" for k in pk))
    print("  buckets  " + "  ".join(f"{k}: {100 * comp['base_buckets'][k]:.1f} -> {100 * rep['buckets'][k]:.1f}"
                                    for k in rep["buckets"]))
    print("=" * 70, flush=True)

    for p in glob.glob(f"{R}/cache_*.jsonl"):
        os.remove(p)
    print("outputs:", sorted(os.listdir(R)))
    print(f"DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
