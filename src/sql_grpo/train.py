"""GRPO training entrypoint (called from notebooks/02_grpo_train.ipynb).

Uses Unsloth's patched TRL GRPOTrainer with vLLM generation. Version differences between TRL releases are
handled by dropping config keys the installed GRPOConfig does not accept (and printing them).
"""

from __future__ import annotations

import inspect
import math
import time

from .config import Config
from .data import to_hf_dataset
from .reward import make_reward_functions


def _supported_loss_type(preferred: str) -> str:
    try:
        import trl.trainer.grpo_trainer as gt

        src = inspect.getsource(gt)
    except Exception:
        return preferred
    if f'"{preferred}"' in src or f"'{preferred}'" in src:
        return preferred
    fallback = "dr_grpo"
    print(f"[train] loss_type={preferred!r} not found in installed TRL; using {fallback!r}")
    return fallback


def _filter_kwargs(cls, kwargs: dict) -> dict:
    params = inspect.signature(cls.__init__).parameters
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return kwargs
    dropped = sorted(k for k in kwargs if k not in params)
    if dropped:
        print(f"[train] GRPOConfig in this TRL version does not accept: {dropped} (ignored)")
    return {k: v for k, v in kwargs.items() if k in params}


def make_grpo_config(cfg: Config, run_name: str | None = None):
    import torch
    from trl import GRPOConfig
    from vllm import SamplingParams

    _, weights = make_reward_functions()
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    kwargs = dict(
        output_dir=cfg.output_dir,
        run_name=run_name,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type=cfg.lr_scheduler_type,
        warmup_ratio=cfg.warmup_ratio,
        optim="adamw_8bit",
        weight_decay=0.0,
        max_grad_norm=1.0,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_generations=cfg.num_generations,
        max_prompt_length=cfg.max_prompt_length,
        max_completion_length=cfg.max_completion_length,
        max_steps=cfg.max_steps,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        logging_steps=cfg.logging_steps,
        report_to=cfg.report_to,
        seed=cfg.seed,
        beta=cfg.beta,
        loss_type=_supported_loss_type(cfg.loss_type),
        temperature=cfg.temperature,
        reward_weights=weights,
        # No seed here: a fixed per-request seed would make the 8 samples of a group identical.
        vllm_sampling_params=SamplingParams(temperature=cfg.temperature, top_p=1.0, top_k=-1,
                                            max_tokens=cfg.max_completion_length),
        bf16=bf16,
        fp16=not bf16,  # T4 has no bf16
    )
    return GRPOConfig(**_filter_kwargs(GRPOConfig, kwargs))


def _timing_callback():
    from transformers import TrainerCallback

    class StepTimer(TrainerCallback):
        def __init__(self):
            self.times: list[float] = []
            self._t = None

        def on_step_begin(self, args, state, control, **kw):
            self._t = time.time()

        def on_step_end(self, args, state, control, **kw):
            if self._t is not None:
                self.times.append(time.time() - self._t)
            if state.global_step % 10 == 0 and self.times:
                recent = self.times[-10:]
                print(f"[train] step {state.global_step}: {sum(recent) / len(recent):.1f} s/step", flush=True)

    return StepTimer()


def build_trainer(cfg: Config, model, tokenizer, train_rows: list[dict], run_name: str | None = None):
    from trl import GRPOTrainer

    funcs, _ = make_reward_functions(cfg.exec_timeout_s, cfg.max_rows, cfg.exec_bonus, cfg.exec_workers)
    args = make_grpo_config(cfg, run_name)
    prompts_per_step = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps // cfg.num_generations
    print(f"[train] {len(train_rows)} train prompts; ~{prompts_per_step} prompts "
          f"({prompts_per_step * cfg.num_generations} completions) per optimizer step; "
          f"~{cfg.max_steps * prompts_per_step / max(1, len(train_rows)):.2f} epochs")
    timer = _timing_callback()
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=funcs,
        args=args,
        train_dataset=to_hf_dataset(train_rows),
        callbacks=[timer],
    )
    return trainer, timer


def summarize_logs(trainer, last: int = 20) -> dict:
    """Average the last `last` logged steps of the key metrics (for smoke-test printing)."""
    hist = [h for h in trainer.state.log_history if "reward" in h or any(k.startswith("rewards/") for k in h)]
    hist = hist[-last:]
    if not hist:
        return {}
    keys = sorted({k for h in hist for k in h if k.startswith(("reward", "rewards/", "frac_", "completion", "kl"))})
    return {k: sum(h[k] for h in hist if k in h) / max(1, sum(1 for h in hist if k in h)) for k in keys}


def steps_for_budget(seconds_per_step: float, hours: float = 9.0) -> int:
    return int(math.floor(hours * 3600 / seconds_per_step))


def save_and_push(cfg: Config, model, tokenizer, final_dir: str, hf_token: str | None = None) -> None:
    model.save_pretrained(final_dir)  # LoRA adapter only
    tokenizer.save_pretrained(final_dir)
    print(f"[train] adapter saved to {final_dir}")
    if cfg.hub_repo_id:
        model.push_to_hub(cfg.hub_repo_id, token=hf_token, private=False)
        tokenizer.push_to_hub(cfg.hub_repo_id, token=hf_token)
        print(f"[train] pushed to https://huggingface.co/{cfg.hub_repo_id}")
