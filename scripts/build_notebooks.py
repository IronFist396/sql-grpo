"""Generate the Kaggle notebooks from shared cells (so setup stays identical across notebooks).

    python scripts/build_notebooks.py

Notebooks are added one at a time, each after the previous one has run cleanly on Kaggle.
"""

from __future__ import annotations

import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "notebooks")

# ---------------------------------------------------------------- shared cells

ENV = '''\
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"    # Kaggle gives 2x T4; we use one
os.environ["UNSLOTH_VLLM_STANDBY"] = "1"    # as in Unsloth's official Kaggle GRPO notebook
'''

# Mirrors the install cell of Unsloth's Kaggle Qwen3 GRPO notebook (T4 branch), then installs our package
# with --no-deps so it can't disturb the pinned stack.
#
# Stale-module protection (general, not per-package): any distribution whose modules this kernel has
# ALREADY imported is pinned to its current version via a uv constraints file. Upgrading such a package on
# disk would leave the old code in memory and mix it with new files on disk (seen so far with pyarrow and
# packaging). numpy/pillow/pyarrow/packaging are always pinned (Unsloth pins numpy/pillow too, for binary
# compatibility with Kaggle's preinstalled scientific stack). A final check reports anything that still
# changed while imported.
INSTALL = r'''
assert "YOUR_GITHUB_USER" not in REPO_URL, "Set REPO_URL in the settings cell"
import os, sys, subprocess, importlib.metadata as md

def sh(cmd, check=True):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True,
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})  # never hang on a git prompt
    if r.returncode != 0 and check:
        print(r.stdout[-3000:], r.stderr[-6000:], sep="\n")
        raise RuntimeError(f"command failed (exit {r.returncode}): {cmd}")
    return r

# 1. Pin everything this kernel has already imported (+ the always-pinned set)
before = {d.metadata["Name"].lower(): d.version for d in md.distributions() if d.metadata["Name"]}
dist_of = md.packages_distributions()
loaded = {m.split(".")[0] for m in list(sys.modules)}
kernel_pins = sorted({d.lower() for m in loaded for d in dist_of.get(m, []) if d.lower() in before})
always = [n for n in ("numpy", "pillow", "pyarrow", "packaging") if n in before]
PINS = "/tmp/kernel_pins.txt"
with open(PINS, "w") as f:
    f.writelines(f"{n}=={before[n]}\n" for n in sorted(set(kernel_pins) | set(always)))
print(f"pinned {len(set(kernel_pins) | set(always))} packages already loaded or always pinned:",
      ", ".join(sorted(set(kernel_pins) | set(always))))

# 2. Install the stack (versions from Unsloth's official Kaggle T4 notebook)
sh("pip install -q --upgrade uv")
torch_v = tuple(int(p) for p in md.version("torch").split("+")[0].split(".")[:2]) if "torch" in before else ()
torchao = "torchao>=0.16.0" if torch_v >= (2, 10) else "torchao>=0.16.0,<0.18.0"
main = "vllm==0.11.2 torchvision bitsandbytes xformers unsloth"
r = sh(f"uv pip install -q -c {PINS} --upgrade {main}", check=False)
if r.returncode != 0:
    print(r.stderr[-4000:])
    print("!!! Install conflicts with a package this kernel already imported (see above).")
    print("!!! Retrying with only the always-pinned set; if the final check reports stale modules,")
    print("!!! restart the kernel and run from the settings cell, skipping this one.")
    with open(PINS, "w") as f:
        f.writelines(f"{n}=={before[n]}\n" for n in always)
    sh(f"uv pip install -q -c {PINS} --upgrade {main}")
sh(f'uv pip install -q -c {PINS} triton "huggingface_hub>=0.34.0" "datasets==4.3.0"')
sh("pip uninstall -y -q torchcodec", check=False)  # unused audio/video lib; its broken FFmpeg link is noisy
sh(f'uv pip install -q --no-deps --upgrade "{torchao}"')
sh(f"uv pip install -q -c {PINS} transformers==4.57.6")
sh("uv pip install -q --no-deps trl==0.22.2")
sh(f'pip install -q --no-deps --force-reinstall "git+{REPO_URL}"')

# 3. Sanity checks
print(sh('python -c "import pyarrow.parquet, datasets, trl, vllm, unsloth, sql_grpo; '
         'print(\'imports OK in a fresh process\')"').stdout.strip()[-300:])
after = {d.metadata["Name"].lower(): d.version for d in md.distributions() if d.metadata["Name"]}
changed = {n for n, v in after.items() if before.get(n) != v}
loaded_now = {m.split(".")[0] for m in list(sys.modules)}
stale = sorted({d.lower() for m in loaded_now for d in dist_of.get(m, []) if d.lower() in changed})
if stale:
    print("!!! Upgraded while already imported:", stale)
    print("!!! Restart the kernel, then run from the settings cell, SKIPPING this install cell.")
else:
    print("No stale modules: safe to continue without a restart.")
'''

VERSIONS = '''\
import importlib.metadata as md, subprocess
pkgs = ["unsloth", "unsloth_zoo", "vllm", "torch", "transformers", "trl", "peft", "xformers", "triton",
        "bitsandbytes", "datasets", "wandb", "sql_grpo"]
versions = {}
for p in pkgs:
    try: versions[p] = md.version(p)
    except Exception: versions[p] = "not installed"
os.makedirs("/kaggle/working/results", exist_ok=True)
with open("/kaggle/working/results/versions.txt", "w") as f:
    f.writelines(f"{k}=={v}\\n" for k, v in versions.items())
print("\\n".join(f"{k:14s} {v}" for k, v in versions.items()))
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
'''

CONFIG = '''\
from sql_grpo.config import Config, find_spider_root
SPIDER_ROOT = find_spider_root("/kaggle/input")
print("Spider root:", SPIDER_ROOT)
cfg = Config(spider_root=SPIDER_ROOT, output_dir="/kaggle/working/outputs", results_dir="/kaggle/working/results")
R = cfg.results_dir
EXEC_KW = dict(max_workers=cfg.exec_workers, timeout_s=cfg.exec_timeout_s, max_rows=cfg.max_rows, exec_bonus=cfg.exec_bonus)
'''


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


def write(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True},
    }
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    nbf.write(nb, path)
    print("wrote", path)


# ---------------------------------------------------------------- notebook 01

NB01 = [
    md("""\
# 01 · Base-model sampling: baseline eval, pass@k, training-set filter

**Kaggle settings:** Accelerator **GPU T4 x2**, Internet **on**, input dataset **spider** attached.

What it does (all with the *base* Qwen3-1.7B, through the same vLLM engine the trained model will use later):
1. Builds dev rows → `dev_rows.jsonl`
2. Greedy eval on dev → `base_greedy.jsonl`, `base_report.json`
3. pass@k samples on dev (n=16, T=1.0) → `base_samples.jsonl`
4. Difficulty filter on the training pool (8 samples/prompt, keep prompts with mixed rewards) → `train_filtered.jsonl`, `filter_stats.json`

**First run interactively with `QUICK = True`** (~15 min: install + 50 dev / 50 train prompts) to check everything works.
Then set `QUICK = False` and **Save Version → Save & Run All (commit)** for the full run (~3–4 h).
Outputs land in `/kaggle/working/results/`; attach this notebook's output to notebooks 02 and 03.
"""),
    code('''\
# ---- settings ----
REPO_URL = "https://github.com/YOUR_GITHUB_USER/sql-grpo.git"   # <- set this
QUICK = True          # True: tiny smoke run to check the pipeline; False: full run (commit)
DO_GREEDY = True
DO_PASSK = True
DO_FILTER = True
QUICK_N = 50
'''),
    code(ENV),
    code(INSTALL),
    code(VERSIONS),
    code(CONFIG),
    code('''\
import json, random, time
from sql_grpo.generate import load_model, generate
from sql_grpo.data import build_rows, apply_training_filters, difficulty_filter, save_jsonl
from sql_grpo.evaluate import score_greedy, score_samples, greedy_report, passk_report, write_json
from sql_grpo.analysis import bucket_fractions

t0 = time.time()
model, tokenizer = load_model(cfg)
print(f"model loaded in {time.time() - t0:.0f}s")
'''),
    md("## 1. Dev rows"),
    code('''\
dev_rows, dev_stats = build_rows(cfg.spider_root, "dev", tokenizer, cfg.max_prompt_tokens,
                                 cfg.exec_timeout_s, cfg.max_rows, cfg.exec_workers)
print(dev_stats)
if QUICK:
    dev_rows = dev_rows[:QUICK_N]
save_jsonl(dev_rows, f"{R}/dev_rows.jsonl")
write_json(dev_stats, f"{R}/dev_stats.json")
print(dev_rows[0]["prompt"])
'''),
    md("## 2. Greedy baseline"),
    code('''\
if DO_GREEDY:
    t = time.time()
    outs = generate(model, [r["prompt"] for r in dev_rows], n=1, temperature=0.0,
                    max_tokens=cfg.eval_max_new_tokens, cache_path=f"{R}/cache_base_greedy.jsonl")
    recs = score_greedy(dev_rows, [o[0] for o in outs], **EXEC_KW)
    save_jsonl(recs, f"{R}/base_greedy.jsonl")
    rep = greedy_report(recs, cfg.model_name)
    rep["buckets"] = bucket_fractions(recs)
    rep["seconds"] = round(time.time() - t)
    write_json(rep, f"{R}/base_report.json")
    print(json.dumps(rep, indent=2))
    for r in recs[:3]:
        print("-" * 80, "\\nQ:", r["question"], "\\nRAW:", r["pred_raw"], "\\nSTATUS:", r["status"], r["error"] or "")
'''),
    md("## 3. pass@k samples (n=16, T=1.0)"),
    code('''\
if DO_PASSK:
    t = time.time()
    outs = generate(model, [r["prompt"] for r in dev_rows], n=cfg.passk_n, temperature=cfg.temperature,
                    max_tokens=cfg.eval_max_new_tokens, cache_path=f"{R}/cache_base_samples.jsonl")
    srecs = score_samples(dev_rows, outs, **EXEC_KW)
    save_jsonl(srecs, f"{R}/base_samples.jsonl")
    pk = passk_report(srecs)
    write_json(pk, f"{R}/base_passk.json")
    print(pk, f"({time.time() - t:.0f}s)")
'''),
    md("## 4. Training-set difficulty filter"),
    code('''\
if DO_FILTER:
    t = time.time()
    train_rows, train_stats = build_rows(cfg.spider_root, "train", tokenizer, cfg.max_prompt_tokens,
                                         cfg.exec_timeout_s, cfg.max_rows, cfg.exec_workers)
    train_rows, tf_stats = apply_training_filters(train_rows, cfg.exec_timeout_s, cfg.max_rows)
    print("build:", train_stats, "\\ntraining filters:", tf_stats)
    pool = train_rows[:]
    random.Random(cfg.seed).shuffle(pool)
    if QUICK:
        pool = pool[:QUICK_N]
    elif cfg.filter_pool_size:
        pool = pool[:cfg.filter_pool_size]
    outs = generate(model, [r["prompt"] for r in pool], n=cfg.filter_num_samples, temperature=cfg.temperature,
                    max_tokens=cfg.max_completion_length, cache_path=f"{R}/cache_filter.jsonl")
    srecs = score_samples(pool, outs, **EXEC_KW)
    kept, dstats = difficulty_filter(pool, [r["rewards"] for r in srecs], cfg.train_size, cfg.seed)
    save_jsonl(kept, f"{R}/train_filtered.jsonl")
    stats = {"build": train_stats, "training_filters": tf_stats, "difficulty": dstats,
             "pool_mean_pass_rate": sum(r["n_correct"] / r["n"] for r in srecs) / len(srecs),
             "seconds": round(time.time() - t)}
    write_json(stats, f"{R}/filter_stats.json")
    print(json.dumps(stats, indent=2))
'''),
    code('''\
# Drop generation caches from the output (they only help interactive reruns)
import glob
for p in glob.glob(f"{R}/cache_*.jsonl"):
    os.remove(p)
print(sorted(os.listdir(R)))
print(f"total {time.time() - t0:.0f}s")
'''),
]

if __name__ == "__main__":
    write("01_base_sampling.ipynb", NB01)
