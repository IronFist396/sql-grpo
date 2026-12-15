"""Generate the Kaggle notebooks from shared cells (so setup stays identical across notebooks).

    python scripts/build_notebooks.py

Design: the notebook KERNEL only installs packages; all GPU work runs in a fresh `python` process
(sql_grpo.run_* modules). Upgrading packages the kernel already imported (packaging, setuptools, pyarrow, ...)
then can't cause stale-module errors, and no kernel restart is ever needed, including in committed runs.

Notebooks are added one at a time, each after the previous one has run cleanly on Kaggle.
"""

from __future__ import annotations

import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "notebooks")

# ---------------------------------------------------------------- shared cells

ENV = """\
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"    # Kaggle gives 2x T4; we use one (inherited by the subprocess)
os.environ["UNSLOTH_VLLM_STANDBY"] = "1"    # as in Unsloth's official Kaggle GRPO notebook
"""

# Versions mirror Unsloth's official Kaggle Qwen3 GRPO notebook (T4 branch).
INSTALL = r"""
assert "YOUR_GITHUB_USER" not in REPO_URL, "Set REPO_URL in the settings cell"
import os, subprocess, importlib.metadata as md

def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True,
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})  # never hang on a git prompt
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-6000:], sep="\n")
        raise RuntimeError(f"command failed (exit {r.returncode}): {cmd}")
    return r.stdout

def ver(name):
    try: return md.version(name)
    except Exception: return None

numpy_pin = f"numpy=={ver('numpy')}" if ver("numpy") else "numpy"      # as Unsloth does
pillow_pin = f"pillow=={ver('pillow')}" if ver("pillow") else "pillow"
torch_v = tuple(int(p) for p in ver("torch").split("+")[0].split(".")[:2]) if ver("torch") else ()
torchao = "torchao>=0.16.0" if torch_v >= (2, 10) else "torchao>=0.16.0,<0.18.0"

sh("pip install -q --upgrade uv")
sh(f"uv pip install -q --upgrade vllm==0.11.2 {numpy_pin} {pillow_pin} torchvision bitsandbytes xformers unsloth")
sh('uv pip install -q triton "huggingface_hub>=0.34.0" "datasets==4.3.0"')
sh(f'uv pip install -q --no-deps --upgrade "{torchao}"')
sh("uv pip install -q transformers==4.57.6")
sh("uv pip install -q --no-deps trl==0.22.2")
sh("pip uninstall -y -q torchcodec || true")  # unused audio/video lib; its broken FFmpeg link is noisy
sh(f'pip install -q --no-deps --force-reinstall "git+{REPO_URL}"')
print(sh('python -c "import pyarrow.parquet, datasets, trl, vllm, sql_grpo; print(\'imports OK\')"'))
PKGS = ["unsloth", "unsloth_zoo", "vllm", "torch", "transformers", "trl", "peft", "xformers", "triton",
        "datasets", "pyarrow", "packaging", "wandb", "sql_grpo"]
for p in PKGS:
    print(f"{p:14s} {ver(p)}")
os.makedirs("/kaggle/working/results", exist_ok=True)
with open("/kaggle/working/results/versions.txt", "w") as f:
    f.writelines(f"{p}=={ver(p)}\n" for p in PKGS)
"""


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n") + "\n")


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
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print("wrote", path)


# ---------------------------------------------------------------- notebook 01

NB01 = [
    md("""\
# 01 · Base-model sampling: baseline eval, pass@k, training-set filter

**Kaggle settings:** Accelerator **GPU T4 x2**, Internet **on**, Spider dataset attached.

All with the *base* Qwen3-1.7B, through the same vLLM engine the trained model will use:
1. dev rows → `dev_rows.jsonl`
2. greedy eval on dev → `base_greedy.jsonl`, `base_report.json`
3. pass@k samples on dev (n=16, T=1.0) → `base_samples.jsonl`
4. training-set difficulty filter (8 samples/prompt, keep mixed-reward prompts) → `train_filtered.jsonl`, `filter_stats.json`

Run once interactively with `QUICK = True` (~15 min). Then set `QUICK = False` and
**Save Version → Save & Run All (commit)** (~3–4 h). Outputs: `/kaggle/working/results/`.
"""),
    code("""\
# ---- settings ----
REPO_URL = "https://github.com/YOUR_GITHUB_USER/sql-grpo.git"   # <- set this
QUICK = True        # True: 50-prompt check run; False: full run (commit)
"""),
    code(ENV),
    code(INSTALL),
    code("""\
# Runs in a fresh process so the freshly installed packages are the ones loaded (no stale modules).
flags = "--quick" if QUICK else ""
!python -u -m sql_grpo.run_base_sampling {flags}
assert _exit_code == 0, f"run failed (exit {_exit_code}): see the error above"
"""),
]

# ---------------------------------------------------------------- notebook 02

NB02 = [
    md("""\
# 02 · GRPO training

**Kaggle settings:** Accelerator **GPU T4 x2**, Internet **on**. **Inputs:** the Spider dataset **and** notebook 01's
output (Add Input → Your Work → Notebooks → `01_base_sampling`). Optional secrets (Add-ons → Secrets):
`WANDB_API_KEY` (W&B logging), `HF_TOKEN` (push the adapter to the Hub).

1. Run interactively with `SMOKE = True` (~20 min): 10 GRPO steps, prints s/step, peak memory, rewards and the
   recommended `MAX_STEPS`.
2. Set `SMOKE = False`, `MAX_STEPS` = the recommendation, then **Save Version → Save & Run All (commit)**.
   Training stops by itself at `TIME_BUDGET_H` and saves, so the commit finishes inside Kaggle's 12 h limit.

Outputs: `/kaggle/working/final_adapter/` (LoRA), `results/train_log.json`, `results/train_summary.json`,
`outputs/checkpoint-*`.
"""),
    code("""\
# ---- settings ----
REPO_URL = "https://github.com/IronFist396/sql-grpo.git"
SMOKE = True            # True: 10-step check (nothing saved); False: full run (commit)
MAX_STEPS = 400         # set from the smoke test's recommendation
TIME_BUDGET_H = 10.5    # training stops and saves after this many hours
HUB_REPO_ID = ""        # e.g. "your-hf-user/qwen3-1.7b-spider-grpo"; empty = don't push
"""),
    code("""\
# Secrets -> environment of the training subprocess (never printed).
import os
try:
    from kaggle_secrets import UserSecretsClient
    _s = UserSecretsClient()
    for _k in ["WANDB_API_KEY", "HF_TOKEN"]:
        try:
            os.environ[_k] = _s.get_secret(_k)
            print(f"{_k}: set")
        except Exception:
            print(f"{_k}: not set")
except ImportError:
    print("not on Kaggle: no secrets")
"""),
    code(ENV),
    code(INSTALL),
    code("""\
# Runs in a fresh process so the freshly installed packages are the ones loaded (no stale modules).
flags = "--smoke" if SMOKE else f"--max-steps {MAX_STEPS} --time-budget-h {TIME_BUDGET_H}"
if HUB_REPO_ID:
    flags += f" --hub-repo-id {HUB_REPO_ID}"
!python -u -m sql_grpo.run_train {flags}
assert _exit_code == 0, f"run failed (exit {_exit_code}): see the error above"
"""),
]

# ---------------------------------------------------------------- notebook 03

NB03 = [
    md("""\
# 03 · Evaluate the GRPO model on Spider dev

**Kaggle settings:** Accelerator **GPU T4 x2**, Internet **on**. **Inputs:** the Spider dataset, notebook 01's output
and notebook 02's output (Add Input → Your Work → Notebooks).

Same prompts, same vLLM engine and same scorer as the base-model run in notebook 01:
0. base re-run through this engine (must agree with notebook 01; makes the comparison fair)
1. GRPO greedy → `grpo_greedy.jsonl`, `grpo_report.json`
2. GRPO pass@k (n=16, T=1.0) → `grpo_samples.jsonl`, `grpo_passk.json`
3. base → GRPO comparison → `comparison.json`, `base_vs_grpo.csv`

~40 min. **Save Version → Save & Run All (commit)**. Outputs: `/kaggle/working/results/` (also holds copies of
notebook 01/02's result files, so this one output has everything for the report).
"""),
    code("""\
# ---- settings ----
REPO_URL = "https://github.com/IronFist396/sql-grpo.git"
ADAPTER = ""    # empty = final_adapter/ from notebook 02's output; or a HF repo id
"""),
    code(ENV),
    code(INSTALL),
    code("""\
# Runs in a fresh process so the freshly installed packages are the ones loaded (no stale modules).
flags = f"--adapter {ADAPTER}" if ADAPTER else ""
!python -u -m sql_grpo.run_eval {flags}
assert _exit_code == 0, f"run failed (exit {_exit_code}): see the error above"
"""),
]

# ---------------------------------------------------------------- notebook 04

NB04 = [
    md("""\
# 04 · GLM reference row (API, no GPU)

**Kaggle settings:** Accelerator **None**, Internet **on**. **Inputs:** the Spider dataset and notebook 01's output.
**Secrets** (Add-ons → Secrets): `GLM_API_KEY`, `GLM_BASE_URL`, `GLM_MODEL`.

Same 1,034 dev prompts and same scorer as the Qwen runs, greedy (temperature 0). ~20 min.
Outputs: `/kaggle/working/results/glm_greedy.jsonl`, `glm_report.json`, `glm_raw.jsonl`.
"""),
    code("""\
REPO_URL = "https://github.com/IronFist396/sql-grpo.git"
"""),
    code("""\
# Secrets -> environment of the subprocess (never printed).
import os
from kaggle_secrets import UserSecretsClient
_s = UserSecretsClient()
for _k in ["GLM_API_KEY", "GLM_BASE_URL", "GLM_MODEL"]:
    os.environ[_k] = _s.get_secret(_k)
print("model:", os.environ["GLM_MODEL"])
"""),
    code("""\
import glob, os, subprocess, sys
subprocess.run(["git", "clone", "-q", "--depth", "1", REPO_URL, "/kaggle/working/sql-grpo"], check=True,
               env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
sys.path.insert(0, "/kaggle/working/sql-grpo/src")
from sql_grpo.config import find_spider_root
SPIDER = find_spider_root("/kaggle/input")
ROWS = sorted(glob.glob("/kaggle/input/**/dev_rows.jsonl", recursive=True))[0]
print(SPIDER, ROWS)
"""),
    code("""\
!cd /kaggle/working/sql-grpo && python -u scripts/api_eval.py --spider-root {SPIDER} --rows {ROWS} --results-dir /kaggle/working/results
assert _exit_code == 0, f"run failed (exit {_exit_code}): see the error above"
!rm -rf /kaggle/working/sql-grpo
"""),
]

NOTEBOOKS = {"01": ("01_base_sampling.ipynb", NB01), "02": ("02_grpo_train.ipynb", NB02),
             "03": ("03_eval.ipynb", NB03), "04": ("04_glm_reference.ipynb", NB04)}

if __name__ == "__main__":
    import sys

    # python scripts/build_notebooks.py 02   (default: all; careful, overwrites run notebooks)
    for key in sys.argv[1:] or NOTEBOOKS:
        write(*NOTEBOOKS[key])
