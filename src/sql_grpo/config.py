"""All paths and hyperparameters in one place.

Every field can be overridden by an environment variable named SQL_GRPO_<FIELD_NAME_UPPER>,
e.g. SQL_GRPO_LEARNING_RATE=2e-5, or by passing keyword arguments to Config(...).
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, fields


@dataclass
class Config:
    # --- paths ---
    spider_root: str = ""  # folder containing dev.json, train_spider.json, database/
    output_dir: str = "outputs"  # trainer checkpoints
    results_dir: str = "results"

    # --- model ---
    model_name: str = "unsloth/Qwen3-1.7B"
    lora_rank: int = 16
    lora_alpha: int = 32
    max_seq_length: int = 1536
    gpu_memory_utilization: float = 0.6
    seed: int = 42

    # --- data ---
    max_prompt_tokens: int = 1024
    train_size: int = 3000  # cap after difficulty filtering
    filter_pool_size: int = 0  # 0 = whole training pool
    filter_num_samples: int = 8

    # --- execution ---
    exec_timeout_s: float = 3.0
    max_rows: int = 10_000
    exec_workers: int = 4

    # --- reward ---
    exec_bonus: float = 0.1  # reward for SQL that executes but gives the wrong result

    # --- GRPO ---
    max_prompt_length: int = 1024
    max_completion_length: int = 256
    num_generations: int = 8
    per_device_train_batch_size: int = 16  # counts completions, not prompts
    gradient_accumulation_steps: int = 4  # -> 8 prompts (64 completions) per optimizer step
    learning_rate: float = 1e-5
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    beta: float = 0.0
    loss_type: str = "dapo"
    temperature: float = 1.0
    max_steps: int = 400  # set from the smoke test so training fits in ~9 h
    save_steps: int = 50
    save_total_limit: int = 3
    logging_steps: int = 1
    resume_from_checkpoint: str = ""
    report_to: str = "wandb"
    wandb_project: str = "sql-grpo"
    hub_repo_id: str = ""  # e.g. "<hf-user>/qwen3-1.7b-spider-grpo"; empty = don't push

    # --- eval ---
    eval_max_new_tokens: int = 256
    passk_n: int = 16

    def __post_init__(self) -> None:
        for f in fields(self):
            env = os.environ.get(f"SQL_GRPO_{f.name.upper()}")
            if env is None:
                continue
            setattr(self, f.name, _cast(env, f.type, getattr(self, f.name)))

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _cast(value: str, type_name, current):
    kind = type(current)
    if kind is bool:
        return value.strip().lower() in {"1", "true", "yes", "y"}
    if kind is int:
        return int(value)
    if kind is float:
        return float(value)
    return value


def find_spider_root(start: str, max_depth: int = 6) -> str:
    """Find the folder under `start` that holds dev.json and database/ (Kaggle nesting varies)."""
    start = os.path.abspath(start)
    base_depth = start.rstrip(os.sep).count(os.sep)
    for dirpath, dirnames, filenames in os.walk(start):
        if dirpath.count(os.sep) - base_depth > max_depth:
            dirnames[:] = []
            continue
        if "dev.json" in filenames and "train_spider.json" in filenames and "database" in dirnames:
            return dirpath
    raise FileNotFoundError(f"No Spider root (dev.json + train_spider.json + database/) under {start}")
