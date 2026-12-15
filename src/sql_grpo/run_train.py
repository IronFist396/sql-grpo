"""Notebook 02 pipeline, run as a fresh process: `python -u -m sql_grpo.run_train [--smoke]`.

--smoke : a few GRPO steps, nothing saved. Prints s/step, peak memory, reward stats and the MAX_STEPS that fits
          the time budget. Run it interactively first.
full    : GRPO for --max-steps (stops early and saves if --time-budget-h runs out), then saves the LoRA adapter,
          the trainer log and a summary to /kaggle/working. Pushes to the HF Hub if --hub-repo-id and HF_TOKEN are set.

Inputs: Spider (for the databases) and notebook 01's output (train_filtered.jsonl), both attached under --input-root.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time


def _find_file(root: str, name: str) -> str:
    hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}. Attach notebook 01's output as an input.")
    if len(hits) > 1:
        print(f"[run_train] several {name} found, using {hits[0]}: {hits}")
    return hits[0]


def _time_guard(budget_s: float, t_start: float):
    from transformers import TrainerCallback

    class TimeGuard(TrainerCallback):
        stopped = False

        def on_step_end(self, args, state, control, **kw):
            if time.time() - t_start > budget_s:
                print(f"[run_train] time budget reached at step {state.global_step}; stopping and saving", flush=True)
                TimeGuard.stopped = True
                control.should_training_stop = True
                control.should_save = True
            return control

    return TimeGuard()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-steps", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=None, help="default: Config.max_steps")
    ap.add_argument("--time-budget-h", type=float, default=10.5, help="training wall-clock budget (full run)")
    ap.add_argument("--hub-repo-id", default="")
    ap.add_argument("--input-root", default="/kaggle/input")
    ap.add_argument("--working", default="/kaggle/working")
    args = ap.parse_args(argv)

    from .config import Config, find_spider_root
    from .data import load_jsonl, rebase_db_paths
    from . import generate as G  # imports unsloth before trl (inside load_model)

    t0 = time.time()
    results = os.path.join(args.working, "results")
    os.makedirs(results, exist_ok=True)
    cfg = Config(spider_root=find_spider_root(args.input_root), results_dir=results,
                 output_dir=os.path.join(args.working, "outputs"), hub_repo_id=args.hub_repo_id)
    if args.max_steps:
        cfg.max_steps = args.max_steps
    if args.smoke:
        cfg.max_steps = args.smoke_steps
        cfg.save_steps = 10 ** 6
        cfg.report_to = "none"
    elif not os.environ.get("WANDB_API_KEY"):
        print("[run_train] no WANDB_API_KEY: logging to stdout and train_log.json only")
        cfg.report_to = "none"
    os.environ.setdefault("WANDB_PROJECT", cfg.wandb_project)

    rows = rebase_db_paths(load_jsonl(_find_file(args.input_root, "train_filtered.jsonl")), cfg.spider_root)
    missing = [r["db_path"] for r in rows if not os.path.exists(r["db_path"])]
    assert not missing, f"{len(missing)} databases missing, e.g. {missing[:3]}"
    from .reward import warm_gold_cache

    t = time.time()
    rows = warm_gold_cache(rows, cfg.max_rows, cfg.exec_workers)  # gold results cached before training starts
    print(f"gold results cached for {len(rows)} rows in {time.time() - t:.0f}s", flush=True)
    print(f"Spider root: {cfg.spider_root} | train prompts: {len(rows)} | smoke: {args.smoke} | "
          f"max_steps: {cfg.max_steps}", flush=True)

    model, tokenizer = G.load_model(cfg)
    print(f"model loaded in {time.time() - t0:.0f}s", flush=True)

    import torch
    from .train import build_trainer, save_and_push, steps_for_budget, summarize_logs

    run_name = "smoke" if args.smoke else f"grpo-{cfg.max_steps}steps"
    trainer, timer = build_trainer(cfg, model, tokenizer, rows, run_name=run_name)
    t_train = time.time()
    guard = None
    if not args.smoke:
        guard = _time_guard(args.time_budget_h * 3600, t_train)
        trainer.add_callback(guard)
    trainer.train(resume_from_checkpoint=cfg.resume_from_checkpoint or None)
    train_s = time.time() - t_train

    times = timer.times[1:] or timer.times  # first step includes compile/warm-up
    s_per_step = sum(times) / max(1, len(times))
    summary = {
        "smoke": args.smoke,
        "steps_done": trainer.state.global_step,
        "max_steps": cfg.max_steps,
        "stopped_by_time_budget": bool(guard and guard.stopped),
        "seconds_per_step": round(s_per_step, 1),
        "train_seconds": round(train_s),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
        "train_prompts": len(rows),
        "last_metrics": summarize_logs(trainer, last=10),
        "config": cfg.to_dict(),
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2), flush=True)

    if args.smoke:
        budget_steps = steps_for_budget(s_per_step, args.time_budget_h)
        epoch_steps = len(rows) * cfg.num_generations // (cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps)
        rec = max(10, min(budget_steps, 2 * epoch_steps) // 10 * 10)
        print(f"\nSMOKE OK. {s_per_step:.1f} s/step -> {budget_steps} steps fit in {args.time_budget_h} h; "
              f"1 epoch = {epoch_steps} steps.\nRecommended MAX_STEPS = {rec}", flush=True)
    else:
        with open(os.path.join(results, "train_log.json"), "w") as f:
            json.dump(trainer.state.log_history, f)
        with open(os.path.join(results, "train_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        save_and_push(cfg, model, tokenizer, os.path.join(args.working, "final_adapter"),
                      hf_token=os.environ.get("HF_TOKEN"))
    print(f"DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
