"""Build results/summary.md (+ passk.png) from the files in results/.

Expects, per model name in --models (default: base grpo glm), whichever of these exist:
    <name>_greedy.jsonl      fast-scored greedy predictions (required for a model to appear)
    <name>_testsuite.jsonl   official test-suite per-example scores (headline metric if present)
    <name>_samples.jsonl     n samples per example (pass@k; Qwen models only)
All comparisons use the examples common to every model shown.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sql_grpo.analysis import BUCKETS, bucket_fractions, write_comparison_csv  # noqa: E402
from sql_grpo.data import load_jsonl  # noqa: E402
from sql_grpo.evaluate import passk_report  # noqa: E402
from sql_grpo.stats import bootstrap_ci, mcnemar_exact, paired_bootstrap_diff  # noqa: E402

LEVELS = ("easy", "medium", "hard", "extra")
KS = (1, 4, 16)


def pct(x):
    return f"{100 * x:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--models", nargs="+", default=["base", "grpo", "glm"])
    args = ap.parse_args()
    R = args.results_dir

    def path(name, kind):
        return os.path.join(R, f"{name}_{kind}.jsonl")

    models = [m for m in args.models if os.path.exists(path(m, "greedy"))]
    greedy = {m: {r["idx"]: r for r in load_jsonl(path(m, "greedy"))} for m in models}
    ts = {m: {r["idx"]: r for r in load_jsonl(path(m, "testsuite"))} for m in models if os.path.exists(path(m, "testsuite"))}
    common = set.intersection(*(set(g) for g in greedy.values()))
    for m in ts:
        common &= set(ts[m])
    idxs = sorted(common)
    use_ts = len(ts) == len(models)
    metric_name = "Test-suite EX" if use_ts else "EX (single DB, our scorer)"

    def correct_vec(m):
        src = ts[m] if use_ts else greedy[m]
        return [float(src[i]["correct"]) for i in idxs]

    lines = [f"# Results (Spider dev, n = {len(idxs)})", ""]
    if not use_ts:
        lines += ["> Test-suite scores missing for some model; table uses the single-DB scorer.", ""]
    head = f"| Model | {metric_name} [95% CI] | EX (single DB) | Executable |"
    sep = "|---|---|---|---|"
    if use_ts:
        head += " " + " | ".join(LEVELS) + " |"
        sep += "---|" * len(LEVELS)
    lines += [head, sep]
    for m in models:
        mean, lo, hi = bootstrap_ci(correct_vec(m))
        g = [greedy[m][i] for i in idxs]
        ex = sum(r["correct"] for r in g) / len(g)
        exe = sum(r["status"] in ("correct", "wrong") for r in g) / len(g)
        row = f"| {m} | {pct(mean)} [{pct(lo)}, {pct(hi)}] | {pct(ex)} | {pct(exe)} |"
        if use_ts:
            for lv in LEVELS:
                v = [ts[m][i]["correct"] for i in idxs if ts[m][i]["hardness"] == lv]
                row += f" {pct(sum(v) / len(v)) if v else '-'} |"
        lines.append(row)

    if "base" in models and "grpo" in models:
        a, b = correct_vec("base"), correct_vec("grpo")
        d, lo, hi = paired_bootstrap_diff(a, b)
        mc = mcnemar_exact([x > 0 for x in a], [x > 0 for x in b])
        lines += ["", "## Base → GRPO", "",
                  f"- Difference: **{100 * d:+.1f} pts** (paired bootstrap 95% CI [{100 * lo:+.1f}, {100 * hi:+.1f}])",
                  f"- Fixed: {mc['fixed']}, broken: {mc['broken']}, exact McNemar p = {mc['p_value']:.3g}"]
        counts = write_comparison_csv([greedy["base"][i] for i in idxs], [greedy["grpo"][i] for i in idxs],
                                      os.path.join(R, "base_vs_grpo.csv"))
        lines.append(f"- Examples written to `base_vs_grpo.csv` ({counts})")

    lines += ["", "## Error buckets (greedy, single-DB scorer)", "", "| Model | " + " | ".join(BUCKETS) + " |",
              "|---|" + "---|" * len(BUCKETS)]
    for m in models:
        fr = bucket_fractions([greedy[m][i] for i in idxs])
        lines.append(f"| {m} | " + " | ".join(pct(fr[b]) for b in BUCKETS) + " |")

    passk = {}
    for m in models:
        if os.path.exists(path(m, "samples")):
            recs = [r for r in load_jsonl(path(m, "samples")) if r["idx"] in common]
            passk[m] = passk_report(recs, KS)
    if passk:
        ks = [k for k in KS if all(f"pass@{k}" in p for p in passk.values())]
        lines += ["", "## pass@k (temperature 1.0, n = 16, single-DB scorer)", "",
                  "| Model | " + " | ".join(f"pass@{k}" for k in ks) + " |", "|---|" + "---|" * len(ks)]
        for m, p in passk.items():
            lines.append(f"| {m} | " + " | ".join(pct(p[f'pass@{k}']) for k in ks) + " |")
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(4.5, 3.2))
            for m, p in passk.items():
                ax.plot(ks, [100 * p[f"pass@{k}"] for k in ks], marker="o", label=m)
            ax.set_xscale("log", base=2)
            ax.set_xticks(ks, [str(k) for k in ks])
            ax.set_xlabel("k")
            ax.set_ylabel("pass@k (%)")
            ax.set_title("Spider dev pass@k")
            ax.grid(alpha=0.3)
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(os.path.join(R, "passk.png"), dpi=200)
            lines += ["", "![pass@k](passk.png)"]
        except ImportError:
            print("matplotlib not installed; skipping passk.png")

    out = os.path.join(R, "summary.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
