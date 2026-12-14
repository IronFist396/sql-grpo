# GRPO for Text-to-SQL (Qwen3-1.7B on Spider, trained on Kaggle)

> **Handover doc for Claude Code.** Read this whole file before writing code.
> Claude Code builds and tests everything locally on CPU, then produces Kaggle-ready notebooks.

---

## 0. Goal and non-goals

**Goal:** a small, defensible study of GRPO post-training. Take a small open model, train it with GRPO and an
**execution-based reward** to write SQL, and measure the before/after change on Spider dev with official metrics,
confidence intervals, pass@k and an error breakdown. Every number in the README must be defensible.

**Deliverables**
1. GitHub repo with a small Python package (`sql_grpo`), unit tests and a README.
2. Three Kaggle notebooks: base-model sampling (baseline eval + pass@k + training-set filtering), GRPO training,
   trained eval (+ pass@k).
3. LoRA adapter pushed to the Hugging Face Hub.
4. README results:
   - One results table: **Base / GRPO / GLM (API reference)**, with test-suite execution accuracy and its 95% CI,
     executable rate, and accuracy per Spider difficulty level (easy/medium/hard/extra).
   - Significance of base → GRPO (paired bootstrap CI of the difference + McNemar p-value).
   - pass@k plot (k ∈ {1, 4, 16}) for base vs GRPO.
   - Error breakdown (base vs GRPO) plus short notes from manually reading ~30 GRPO failures.
   - W&B reward curve, reward design rationale, limitations.

**Non-goals (do NOT build these):** SFT baselines or SFT warm-up, out-of-domain eval sets (BIRD, Spider-Syn/DK/Realistic),
ablation runs, hyperparameter sweeps, multi-turn agents, partial-credit rewards, custom RL algorithms, multi-GPU training,
paid GPUs, a UI. **One** committed training run is the plan. A second run happens only if §5's bonus-farming
failure actually shows up. Keep the code small and readable. Prefer the standard library over new dependencies.

---

## 1. Fixed decisions

| Item | Decision |
|---|---|
| Base model | `Qwen/Qwen3-1.7B` (via Unsloth: `unsloth/Qwen3-1.7B`), **non-thinking mode** (`enable_thinking=False` in chat template) |
| Fine-tuning | LoRA, 16-bit base weights (not 4-bit), rank 16, alpha 32, all attention + MLP projections |
| RL algorithm | GRPO via TRL `GRPOTrainer`, accelerated with Unsloth + vLLM (`fast_inference=True`) |
| KL / loss | `beta = 0.0` (no reference model, so one less forward pass per step on a slow T4); `loss_type` set explicitly (§8) |
| Dataset | Spider 1.0: train on a **filtered** subset of `train_spider.json` (§7), evaluate on `dev.json` |
| Reward | Execution-based: **1.0** correct result, **0.1** executes but wrong, **0.0** otherwise (§5) |
| Headline metric | Official Spider **test-suite execution accuracy** (Zhong et al. 2020), scored locally on CPU (§10.3) |
| Hardware | Kaggle notebook, GPU T4 ×2 (use **one** T4), fp16, 12 h session cap, ~30 GPU-h/week. No paid compute. |
| API reference | GLM via the human's free API key, run once with greedy decoding, CPU/local only (§10.5) |
| Logging | Weights & Biases |
| Python | 3.10+ (match Kaggle image) |

---

## 2. Background facts Claude Code must know

### 2.1 Spider layout (official zip)
```
spider/
  train_spider.json      # ~7,000 examples: {db_id, question, query, ...}
  train_others.json      # ~1,659 extra examples (NOT used)
  dev.json               # ~1,034 examples (evaluation)
  tables.json            # schema metadata per db_id
  database/
    <db_id>/
      <db_id>.sqlite     # the actual SQLite database, already populated
      schema.sql         # (present for most DBs, not all)
```
- **No tables need to be created.** Every `db_id` ships as a ready-made, populated `.sqlite` file. We only *read* from them.
- Spider is **cross-database**: dev databases are mostly not seen in training, so the eval measures generalisation to
  new schemas.
- The human will upload the official zip as a **private Kaggle Dataset** named `spider`. On Kaggle the path will be
  `/kaggle/input/spider/...` (verify the exact nesting in notebook 1 and make the root path a config variable).

### 2.2 Test-suite evaluation (official metric)
- Repo: `taoyds/test-suite-sql-eval`. It ships extra "test-suite" databases for each dev `db_id` (separate download,
  linked from its README). A query counts as correct only if it matches gold on **all** of them, which removes most of
  the false positives a single DB allows. The repo also classifies each example's difficulty (easy/medium/hard/extra).
- Used **only for final scoring, locally on CPU**, from saved prediction files. Not a package dependency: the human
  clones it next to the repo; our wrapper script imports from it by path (§10.3).

### 2.3 Kaggle constraints
- T4 GPUs have **no bf16** → use fp16 (Unsloth picks this automatically; never hard-code bf16). No FlashAttention-2 on T4.
- `/kaggle/input` is read-only. `/kaggle/working` persists as notebook output, **max 20 GB**.
- Long runs must use **Save Version → Save & Run All (commit)**, which runs headless for up to 12 h. Interactive sessions
  time out when idle.
- Quota counts wall-clock session time, so don't leave sessions idle.
- Internet must be switched ON in notebook settings for pip/HF downloads.
- Secrets (Add-ons → Secrets): `WANDB_API_KEY`, `HF_TOKEN`. Read them with `kaggle_secrets.UserSecretsClient`.
- A previous notebook's output can be attached as input (used to pass the filtered train set from notebook 01 → 02, and
  the adapter from 02 → 03).
- **Install fragility is the biggest practical risk.** Unsloth + vLLM on Turing (T4) breaks across versions. Day 1 =
  get pinned installs + 5 training steps working before anything else (§11 M3).

### 2.4 GPU budget (one Kaggle week)
| Stage | Notebook | Est. GPU time |
|---|---|---|
| Install + smoke test | 02 (interactive) | ~1.5 h |
| Baseline greedy eval + pass@k sampling + train filtering | 01 (commit) | ~3–4 h |
| GRPO training | 02 (commit) | ~8–10 h |
| Trained greedy eval + pass@k sampling | 03 (commit) | ~1.5 h |
| **Total** | | **~15–17 h**, leaving room for one retry |

GLM eval, test-suite scoring, stats and error analysis all run locally (CPU / API), costing no GPU.

---

## 3. Repository structure

```
sql-grpo/
  README.md
  PLAN.md                     # this file
  pyproject.toml              # package: sql_grpo; deps kept minimal (see §9)
  requirements-kaggle.txt     # pinned versions for Kaggle GPU notebooks
  src/sql_grpo/
    __init__.py
    config.py                 # dataclass with all paths/hyperparams; env overrides
    data.py                   # load Spider JSON, gold cache, training filters, build HF Dataset of prompts
    schema.py                 # serialize a DB schema into prompt text (CREATE TABLE ...)
    prompts.py                # system prompt + chat-template formatting
    extract.py                # pull SQL out of model output
    executor.py               # sandboxed, read-only, time-limited SQLite execution
    compare.py                # result-set comparison (gold vs predicted), column-permutation aware
    reward.py                 # GRPO reward function (uses extract/executor/compare)
    generate.py               # vLLM generation helpers: greedy and n-sample, base (LoRA off) or adapter (LoRA on)
    evaluate.py               # score predictions → per-example records + JSON report (engine-agnostic)
    stats.py                  # pass@k estimator, paired bootstrap, McNemar (stdlib only)
    analysis.py               # error buckets, base-vs-trained comparison CSV
    train.py                  # GRPO training entrypoint (called from Kaggle notebook)
  scripts/
    api_eval.py               # GLM reference predictions via API (local, cached, resumable)
    testsuite_score.py        # per-example official test-suite scoring + difficulty (local, CPU)
    make_report.py            # final table, CIs, pass@k plot, error breakdown → results/
  tests/
    fixtures/make_fixture_db.py   # builds a tiny SQLite DB for tests
    test_extract.py
    test_executor.py
    test_compare.py
    test_reward.py
    test_schema.py
    test_data_filters.py
    test_stats.py
    test_analysis.py
  notebooks/
    01_base_sampling.ipynb    # baseline greedy eval + pass@k samples + training-set filter
    02_grpo_train.ipynb
    03_eval_trained.ipynb
  results/                    # prediction files and reports (committed; small)
```

Notebooks should be **thin**: install the package from GitHub
(`pip install git+https://github.com/<user>/sql-grpo.git`), set config, call package functions.
All logic lives in `src/` so it's tested locally.

---

## 4. The SQL pipeline: extraction, sandbox, comparison

There's no need to fully parse SQL into an AST. The pipeline is **extract → sandboxed execute → compare results**.
The database engine is the real judge of validity.

### 4.1 Extraction (`extract.py`)
- The model is instructed to answer with exactly one fenced block: ```` ```sql ... ``` ````.
- Strip any `<think>...</think>` first (Qwen3 non-thinking mode may still emit an empty one).
- Take the **last** ```` ```sql ```` block. Fallback: a bare ```` ``` ```` block. If neither exists, accept the
  whole answer **if it starts with `SELECT`/`WITH`**, else `None` (reward 0).
  *Why (found in the first Kaggle run):* Qwen3-1.7B in non-thinking mode answers with plain SQL and ignores the
  "use a ```sql block" instruction. Requiring fences scored 0% on everything, which also leaves GRPO with no
  learning signal (every group all-zero).
- Strip whitespace and a trailing `;`. If more than one statement remains (split on `;` outside quotes; a simple
  check is fine) → `None`.

### 4.2 Sandboxed execution (`executor.py`)
```
execute(db_path: str, sql: str, timeout_s: float = 3.0, max_rows: int = 10_000)
  -> ExecResult(status: "ok"|"error"|"timeout"|"rejected", rows: list[tuple] | None, error: str | None)
```
Safety comes from three layers, none of them keyword blocklists (a blocklist wrongly rejects valid reads such as the
`REPLACE()` string function):
1. **Prefix check:** after stripping comments and leading whitespace, the statement must start with `SELECT` or `WITH`
   (case-insensitive), else `rejected`.
2. **Read-only connection:** `sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)`.
3. **Authorizer:** `conn.set_authorizer(fn)` returning `SQLITE_OK` only for `SQLITE_SELECT`, `SQLITE_READ`,
   `SQLITE_FUNCTION` and `SQLITE_RECURSIVE`, and `SQLITE_DENY` for everything else (writes, `PRAGMA`, `ATTACH`, …).
   A denied action raises `DatabaseError: not authorized`; map that to `rejected`.

Other rules:
- **Timeout:** `conn.set_progress_handler(handler, 10_000)`; `handler` returns non-zero once `time.monotonic()` passes
  the deadline → `OperationalError: interrupted` → status `timeout`. No subprocess overhead.
- **Row cap:** `cursor.fetchmany(max_rows + 1)`; if over the cap, treat as `ok` but truncated (still compared).
- `conn.text_factory = lambda b: b.decode("utf-8", errors="replace")`, because some Spider DBs contain bad bytes.
- Open a fresh connection per call and always close it in `finally`.
- **Parallelism:** the reward function receives a batch of completions. Execute them with a
  `concurrent.futures.ThreadPoolExecutor(max_workers=4)`. sqlite3 releases the GIL during query execution.
- **Gold result cache:** execute each gold query once and cache results keyed by `(db_id, gold_sql)`. Precompute at
  dataset-build time.

### 4.3 Result comparison (`compare.py`)
`results_match(pred_rows, gold_rows, order_matters: bool) -> bool`
- Normalise each cell: floats rounded to 4 decimal places; `None` stays `None`; strings stripped;
  ints and equal-valued floats treated the same (`1 == 1.0`).
- **Column order is NOT significant.** Must have the same number of columns. Find candidate mappings of pred columns →
  gold columns by matching each column's value multiset, then accept if any candidate mapping makes the rows match.
  Cap the number of candidate mappings tried (e.g. 1,000); if exceeded, fall back to strict column order. Extra or
  missing columns = mismatch.
- If `order_matters` (gold SQL contains `ORDER BY`, case-insensitive): compare row lists in order. Else compare as
  **multisets** (`collections.Counter` of row tuples).
- **Empty vs empty counts as a match.** This is acceptable for evaluation only; training examples with empty gold
  results are removed (§7) because otherwise a query like `... WHERE 1=0` earns full reward.
- This comparison is the **training reward and the fast dev metric**. Headline numbers come from the official
  test-suite eval (§10.3).

---

## 5. Reward function (`reward.py`)

```
reward = 1.0  if SQL extracted AND executes AND results_match(pred, gold)
reward = 0.1  if SQL extracted AND executes (status ok) but results differ
reward = 0.0  if no SQL extracted, rejected, error, or timeout
```

Implement as a TRL-compatible reward function:
`sql_execution_reward(prompts, completions, db_id, gold_sql, **kwargs) -> list[float]`
(extra dataset columns are passed by TRL as kwargs; check the installed TRL version's signature and adapt).
Completions arrive in conversational format: take `completion[0]["content"]`.

Log **side metrics** each step (via a module-level counter that `train.py` pushes to W&B, or via zero-weight reward
functions, whichever is simpler with the installed TRL version):
- `frac_correct`, `frac_executable`, `frac_no_sql`, `frac_timeout`
- **`frac_zero_std_groups`**: fraction of prompts where all `num_generations` completions got the same reward
  (TRL may already log this as `frac_reward_zero_std`; use it if present).
- Mean completion length (TRL logs it), used to spot rambling.

### Why this reward (design rationale, also goes in README)
- **Execution-based, not string match.** Many different SQL strings are equally correct (aliases, join order,
  `COUNT(*)` vs `COUNT(id)`). Comparing *results* rewards what we actually care about. Column-permutation matching
  avoids penalising a correct answer that lists columns in a different order.
- **Mostly binary.** Correct/incorrect is the clean, verifiable signal GRPO was designed around (RLVR).
- **The small 0.1 for "executes but wrong".** Small models produce many queries that don't run (wrong column names,
  syntax). If a whole group scores 0, every advantage is 0 and that prompt teaches nothing. A small executability bonus
  gives a gradient toward "valid SQL against this schema". It's 10× below correct so it can't become the main objective.
- **Known hacking risk:** a lazy `SELECT * FROM t` always executes and earns 0.1. If `frac_executable` → ~100% while
  `frac_correct` stalls, the model is farming the bonus. That is the **only** trigger for a second run (bonus → 0.05 or
  0). If it happens, write it up.
- **No separate format reward.** A missing ```` ```sql ```` block already means reward 0.
- **Not chosen:** LLM-as-judge (slow, costly, noisy, hackable); dense cell-overlap partial credit (rewards
  over-selecting rows); length penalties (completion length is capped).

---

## 6. Prompt format (`schema.py`, `prompts.py`)

**Schema serialisation:** read `CREATE TABLE` statements from the DB itself:
`SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'`.
Normalise whitespace. No sample rows. Cache serialized schemas per `db_id`.

**System prompt (fixed):**
```
You are an expert SQLite assistant. Given a database schema and a question,
write one SQLite query that answers the question.
Return only the query inside a ```sql code block. Do not explain.
```

**User message:**
```
Database schema:
<CREATE TABLE statements>

Question: <question>
```

Apply `tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)`.
Use the **identical** prompt for training, both Qwen evals and the GLM reference (GLM gets the same system + user
messages via its chat API).

---

## 7. Data (`data.py`)

**Base filters (train and dev):**
- Build rows `{prompt, db_id, gold_sql, question}`.
- Drop examples whose gold query errors or times out, or whose prompt exceeds 1,024 tokens. Log the counts.
- DB path helper: `database/<db_id>/<db_id>.sqlite` under the configured Spider root.
- Dev: all of `dev.json` after the base filters (report the dropped count; expected ~0).

**Training-only filters (stop easy reward hacking):**
- Drop examples whose gold result is **empty**.
- Drop examples whose gold result is a **single cell equal to 0 or NULL** (guessable).
- Log counts for each rule.

**Difficulty filter (built in notebook 01, used by notebook 02):**
GRPO learns nothing from a prompt where all 8 samples get the same reward. Spider train is easy for this model, so many
prompts would be all-correct. Before training:
1. Take the training pool (all of `train_spider.json` after the filters above; config `filter_pool_size` to cap it if
   sampling is too slow).
2. Sample 8 completions per prompt from the **base** model with the **training** sampling settings (temperature 1.0,
   max 256 tokens) using vLLM.
3. Score them with the training reward. Keep prompts whose 8 rewards are **not all equal**.
4. Shuffle (seed 42), cap at `train_size = 3000`, and save as `train_filtered.jsonl` with each prompt's base pass rate.
5. Log: pool size, fraction all-correct, fraction all-zero, fraction kept. (These numbers go in the README.)

This is part of the method (as in DAPO's dynamic sampling), not an ablation.

---

## 8. Training config (`train.py`)

Starting values. All live in `config.py` and are overridable:

| Param | Value | Note |
|---|---|---|
| `max_seq_length` | 1536 | prompt 1024 + completion 256 + margin |
| `max_prompt_length` | 1024 | |
| `max_completion_length` | 256 | SQL is short; caps runaway generations |
| `num_generations` | 8 | group size |
| `per_device_train_batch_size` | 16 | counts **completions**, not prompts → 2 prompts per micro-batch |
| `gradient_accumulation_steps` | 4 | → **8 prompts (64 completions) per optimizer step** |
| `learning_rate` | 1e-5 | LoRA wants a higher LR than full fine-tuning. Raise to 2e-5 only if the smoke test shows a flat reward. No sweep. |
| `lr_scheduler_type` | cosine, `warmup_ratio` 0.05 | |
| `beta` (KL) | 0.0 | no reference model: saves a forward pass per step |
| `loss_type` | `"dapo"` (token-level normalisation) | set explicitly; if the installed TRL lacks it, use `"dr_grpo"`. The README must explain the choice in two lines. |
| `temperature` (rollouts) | 1.0 | |
| `max_steps` | set from the smoke test so training fits in ~9 h | expect roughly 300–600 |
| `save_steps` | 50, `save_total_limit` 3 | keep /kaggle/working < 20 GB |
| `logging_steps` | 1 | |
| `gpu_memory_utilization` (vLLM) | 0.6 to start | lower if OOM |
| `seed` | 42 | |
| `report_to` | wandb | |

- **Check TRL batch semantics** in the installed version (`generation_batch_size` / `steps_per_generation` in newer
  versions). The target is ~8 distinct prompts per optimizer step; adjust the knobs to hit it and log the effective
  value at startup.
- If micro-batch 16 OOMs on T4: use 8 × accumulation 8 (same prompts per step).
- Support `resume_from_checkpoint` (path from config) so a run killed at the 12 h cap can resume in a new commit.
- At the end: save the adapter to `/kaggle/working/final_adapter` and push to HF Hub (`<user>/qwen3-1.7b-spider-grpo`).

---

## 9. Dependencies

- **Package core (`pyproject.toml`):** standard library only for `extract`, `executor`, `compare`, `reward`, `schema`,
  `stats`, `analysis`. `datasets` for `data.py`. Optional extras: `[train]` = `unsloth`, `trl`, `vllm`, `wandb`;
  `[report]` = `matplotlib` (for the pass@k plot).
- `scripts/api_eval.py`: standard library HTTP (`urllib.request`) against the API's chat endpoint if it is
  OpenAI-compatible. Otherwise use the provider's SDK as a local-only extra.
- `scripts/testsuite_score.py`: imports from a local clone of `test-suite-sql-eval` (path from config/env). Install
  that repo's own requirements locally (e.g. `nltk`, `sqlparse`); they are not package deps.
- **`requirements-kaggle.txt`:** pin exact versions of `unsloth`, `unsloth_zoo`, `trl`, `vllm`, `transformers`, `peft`,
  `datasets`, `wandb` known to work together on T4. Claude Code: pick a set from the Unsloth docs and their Kaggle GRPO
  notebooks; the human confirms on day 1. Fallback if vLLM won't run on T4: Unsloth without `fast_inference` (much
  slower generation, so fewer steps). Note it in the README if used.
- Local tests must run **without a GPU** and without the training deps installed.

---

## 10. Evaluation

### 10.1 Generation (`generate.py`, GPU, Kaggle)
- **Same vLLM engine for base and trained:** base = LoRA off, trained = same base + adapter via `lora_request`. This
  keeps engine differences out of the before/after comparison.
- **Greedy** (temperature 0, `max_new_tokens` 256) → one prediction per dev example. Headline metric.
- **pass@k samples:** n = 16 per dev example at temperature 1.0 (same as training), `max_new_tokens` 256.
- Save raw outputs + extracted SQL to `results/<model>_greedy.jsonl` and `results/<model>_samples.jsonl`.

### 10.2 Fast scoring (`evaluate.py`, CPU, works on any predictions file)
- Per-example record: `db_id, question, gold_sql, pred_raw, pred_sql, status, error, correct`.
- Report JSON: `exec_accuracy`, `executable_rate`, `no_sql_rate`, `timeout_rate`, `n`, model id, adapter id, timestamp.
- Used inside notebooks for quick feedback and for pass@k (§10.4).

### 10.3 Official scoring (`scripts/testsuite_score.py`, local CPU)
- For each greedy prediction file, compute **per-example** test-suite execution correctness using the test-suite
  repo's exec-match function, plus each example's difficulty from its hardness classifier. Claude Code: verify the
  exact function names in the cloned repo and wrap them; don't reimplement them.
- Output `results/<model>_testsuite.jsonl` (per-example correct + hardness) and the overall/per-difficulty accuracy.
- These are the **headline numbers**. The per-example results feed the stats.

### 10.4 Stats (`stats.py`, stdlib only)
- **95% CI for each model's accuracy:** bootstrap over examples (10,000 resamples, seed 42).
- **Base vs GRPO:** paired bootstrap CI of the accuracy difference + **exact McNemar test** (binomial on discordant
  pairs, `math.comb`).
- **pass@k:** standard unbiased estimator `1 - C(n-c, k) / C(n, k)` averaged over examples, k ∈ {1, 4, 16}, n = 16,
  scored with the fast scorer (§10.2). Reported for base and GRPO only.

### 10.5 GLM reference (`scripts/api_eval.py`, local)
- Same prompt (§6), greedy/temperature 0, thinking/reasoning mode **off** if the API exposes that (if it can't be
  turned off, label the row accordingly). Pin and record the exact model id.
- Config via env: `GLM_API_KEY`, `GLM_BASE_URL`, `GLM_MODEL`. Never commit the key.
- Cache every response to `results/glm_greedy.jsonl` keyed by example index; on restart, skip done examples. Retry
  with exponential backoff on rate limits.
- Same extraction → same fast + test-suite scoring. **Greedy only; no pass@k.** It's a reference row, not part of the
  experiment.
- Only public Spider data (schemas + questions) is sent to the API.

### 10.6 Error analysis (`analysis.py`)
- Bucket every greedy prediction: `correct`, `wrong_result`, `error_schema` (SQLite error mentions
  `no such column` / `no such table` / `ambiguous column`), `error_other` (syntax and the rest), `timeout`, `rejected`,
  `no_sql`. Report the bucket fractions per model (base, GRPO, GLM).
- Comparison CSV from two prediction files: **fixed** (wrong before, right after) and **broken** (right before, wrong
  after), for picking README examples.
- Manual: the human reads ~30 random GRPO failures and writes 3–5 bullet observations. No invented taxonomy.

### 10.7 Final report (`scripts/make_report.py`)
Produces `results/summary.md` (results table with CIs and per-difficulty columns, base→GRPO significance, error
buckets) and `results/passk.png`.

---

## 11. Milestones and acceptance criteria

### M1: Local core (Claude Code, CPU only)
- Implement `extract`, `executor`, `compare`, `reward`, `schema`, `prompts`, `config`, `stats`, `analysis`.
- `tests/fixtures/make_fixture_db.py` creates a tiny SQLite DB (2 tables, ~10 rows).
- Tests must cover:
  - extract: last sql block / missing block / think-tag stripping / multi-statement rejection.
  - executor: `INSERT` and `PRAGMA` attempts are rejected; a `SELECT REPLACE(name, 'a', 'b') ...` query is **allowed**;
    a recursive CTE works; timeout on a deliberately slow query; row-cap behaviour.
  - compare: order vs no order, float rounding, int/float equality, empty-vs-empty, **swapped columns match**, extra
    column doesn't match, duplicate rows counted (multiset).
  - reward: values 1.0 / 0.1 / 0.0.
  - data filters: empty gold and single-cell 0/NULL gold are dropped from training only.
  - stats: pass@k on hand-computed cases (c = 0, c = n, k = 1 equals c/n); McNemar on a known table.
  - analysis: error messages map to the right buckets.
- **Done when:** `pytest` passes locally.

### M2: Data + scoring on Spider (Claude Code, CPU)
- Implement `data.py`, `evaluate.py`, `scripts/testsuite_score.py`, `scripts/make_report.py`.
- **Gold-vs-gold sanity check:** score dev gold as predictions → must give 100% with the fast scorer (apart from
  dropped examples) **and** with the test-suite scorer.
- Print prompts for 5 random examples; report training-filter drop counts.
- **Done when:** both gold-vs-gold checks give 100% and prompts print correctly.

### M3: Kaggle notebooks (Claude Code writes; human runs)
- **Day 1, before anything else:** `02_grpo_train.ipynb` with `SMOKE_TEST = True`: installs from
  `requirements-kaggle.txt`, then 5 steps on 32 unfiltered prompts → prints seconds/step, peak GPU memory and the reward
  distribution. If installs fail, fix pins or switch to the no-vLLM fallback (§9) before going further.
- `01_base_sampling.ipynb` (commit): baseline greedy eval on dev, pass@k samples on dev, difficulty filter on the
  training pool → saves `base_greedy.jsonl`, `base_samples.jsonl`, `train_filtered.jsonl`, filter stats.
- `02_grpo_train.ipynb`: reads `train_filtered.jsonl` from notebook 01's attached output. `SMOKE_TEST=True` runs 20 steps
  on the filtered set; `False` runs the full training.
- `03_eval_trained.ipynb`: load base + adapter (HF Hub or attached output), greedy + pass@k samples on dev, quick
  comparison to the baseline.
- **Done when:** notebooks run top-to-bottom on Kaggle (human confirms).

### M4: Full run (human)
1. Day-1 install smoke test (above).
2. Commit notebook 01.
3. Run notebook 02 with `SMOKE_TEST=True` on the filtered set. Check: reward not stuck at 0, `frac_no_sql` low or
   falling, no OOM. Set `max_steps` so the full run fits in ~9 h.
4. Commit notebook 02 with `SMOKE_TEST=False`. Watch for bonus farming (§5).
5. Commit notebook 03.
6. Locally: `api_eval.py` (GLM), `testsuite_score.py` on all three greedy files, `make_report.py`. Read ~30 GRPO failures.

### M5: README (Claude Code, from results the human provides)
- Results table (Base / GRPO / GLM): test-suite exec accuracy ± 95% CI, executable rate, per-difficulty accuracy.
- Base → GRPO: difference with paired CI and McNemar p-value. State plainly if the gain is not significant.
- pass@k plot, plus one sentence on what it shows (does GRPO raise pass@1 only, or pass@16 too?).
- Error buckets table + manual observations + 3–4 fixed and 1–2 broken examples.
- Training-filter stats, W&B reward curve, reward design rationale (§5), `beta=0` / `loss_type` choice in two lines.
- **Limitations:** Spider dev is very likely in Qwen3's pretraining data (contamination); single run, single seed;
  empty-vs-empty counted as a match in eval; GLM is an API model with unknown training data.
- How to reproduce on Kaggle.

---

## 12. Debugging guide (for the smoke test)

| Symptom | Likely cause | Fix |
|---|---|---|
| Install / import errors on T4 | Version mismatch (Unsloth/vLLM/TRL) | Re-pin from Unsloth's current Kaggle notebook; last resort: no-vLLM fallback |
| Reward ≈ 0 everywhere | Extraction failing; model not emitting ```` ```sql ```` | Print 5 raw completions; check think-tag stripping and chat template |
| `frac_zero_std_groups` high even after filtering | Model moved past the filtered set's difficulty | Fine late in training; if high from the start, check the filter ran on the right settings |
| Reward flat after ~100 steps | LR too low | Raise LR to 2e-5 (once; no sweep) |
| `frac_executable` ↑ but `frac_correct` flat | Farming the 0.1 bonus | Lower bonus to 0.05 or 0 (the one allowed second run) |
| Completions hit 256-token cap | Model rambling / thinking anyway | Confirm `enable_thinking=False`; tighten system prompt |
| Completion length collapsing / outputs degenerate | No KL anchor (`beta=0`) and LR too high | Lower LR; if it persists, set `beta=0.01` |
| OOM | vLLM memory too high, or micro-batch too large | Lower `gpu_memory_utilization`; micro-batch 8 × accumulation 8 |
| NaN loss | fp16 overflow | Lower LR; make sure the Unsloth fp16 path is used, not forced bf16 |
| Training slow | Timeouts in reward | Check `frac_timeout`; lower timeout to 2 s |

---

## 13. Things Claude Code should ask the human about (don't guess)
- GitHub repo name/URL and HF Hub username.
- The exact Spider folder nesting once uploaded to Kaggle.
- GLM: exact model id, API base URL, whether it's OpenAI-compatible, whether thinking mode can be disabled, rate limits.
- Where the `test-suite-sql-eval` clone and its test-suite databases live locally.
- Whether to commit `results/*` to the repo (default: yes, they're small; never commit API keys).
