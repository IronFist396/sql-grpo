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
INSTALL = '''\
assert "YOUR_GITHUB_USER" not in REPO_URL, "Set REPO_URL in the settings cell"
!pip install --upgrade -qqq uv
try: import numpy, PIL; _numpy = f"numpy=={numpy.__version__}"; _pil = f"pillow=={PIL.__version__}"
except Exception: _numpy, _pil = "numpy", "pillow"
# Keep Kaggle's preinstalled pyarrow: upgrading it mid-session mixes old/new binaries
# ("pyarrow.lib.Array size changed"). Read the version without importing pyarrow.
import importlib.metadata as _md
try: _pyarrow = f"pyarrow=={_md.version('pyarrow')}"
except Exception: _pyarrow = "pyarrow"
!uv pip install -qqq --upgrade vllm==0.11.2 {_numpy} {_pil} {_pyarrow} torchvision bitsandbytes xformers unsloth
!uv pip install -qqq triton "huggingface_hub>=0.34.0" "datasets==4.3.0" {_pyarrow}
# torchcodec (audio/video) is unused here and its broken FFmpeg link only produces noisy tracebacks
!pip uninstall -y -q torchcodec
try:
    import importlib.metadata as _md
    _torch_v = tuple(int(p) for p in _md.version("torch").split("+")[0].split(".")[:2])
except Exception:
    _torch_v = ()
_torchao = "torchao>=0.16.0" if _torch_v >= (2, 10) else "torchao>=0.16.0,<0.18.0"
!uv pip install -qqq --no-deps --upgrade "{_torchao}"
!uv pip install -qqq transformers==4.57.6
!uv pip install -qqq --no-deps trl==0.22.2
# GIT_TERMINAL_PROMPT=0: fail fast instead of hanging on a username prompt if the repo URL is wrong or private
!GIT_TERMINAL_PROMPT=0 pip install -q --no-deps --force-reinstall "git+{REPO_URL}"
# Check the stack imports cleanly in a fresh process. If this passes but a later cell fails with
# binary-incompatibility errors, the kernel holds stale modules: restart the kernel and skip this cell.
!python -c "import pyarrow.parquet, datasets, trl, vllm; print('imports OK: datasets', datasets.__version__, '| trl', trl.__version__, '| vllm', vllm.__version__)"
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
