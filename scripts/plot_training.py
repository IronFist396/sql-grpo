"""Plot the GRPO training curves from results/train_log.json -> results/training_curves.png.

    python scripts/plot_training.py [--results-dir results] [--window 20]

Metrics are measured on the training prompts (8 completions per prompt, 8 prompts per step), smoothed with a
rolling mean.
"""

from __future__ import annotations

import argparse
import json
import os


def rolling(xs, w):
    out = []
    for i in range(len(xs)):
        chunk = xs[max(0, i - w + 1): i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--window", type=int, default=20)
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(os.path.join(args.results_dir, "train_log.json"), encoding="utf-8") as f:
        log = [h for h in json.load(f) if "rewards/frac_correct/mean" in h]
    steps = list(range(1, len(log) + 1))

    def series(key, scale=100.0):
        return rolling([scale * h[key] for h in log], args.window)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    ax = axes[0]
    ax.plot(steps, series("rewards/frac_correct/mean"), label="correct")
    ax.plot(steps, series("rewards/frac_executable/mean"), label="executes")
    ax.set_title("Training completions (%)")
    ax.legend(frameon=False)

    ax = axes[1]
    ax.plot(steps, series("frac_reward_zero_std"), color="tab:gray")
    ax.set_title("Groups with no learning signal (%)")

    ax = axes[2]
    ax.plot(steps, series("completion_length", 1.0), color="tab:green")
    ax.set_title("Completion length (tokens)")

    for ax in axes:
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
    fig.suptitle(f"GRPO training on Spider train (rolling mean over {args.window} steps)", fontsize=10)
    fig.tight_layout()
    out = os.path.join(args.results_dir, "training_curves.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
