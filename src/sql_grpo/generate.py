"""GPU-side model loading and vLLM generation (Kaggle). Imports unsloth/vllm lazily.

Base and trained models go through the same engine: the base is the LoRA model with lora_request=None,
the trained model is the same with the adapter loaded via model.load_lora(...).
"""

from __future__ import annotations

import json
import os
import time

from .config import Config

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def setup_env(single_gpu: bool = True) -> None:
    """Call before importing torch/unsloth. Kaggle gives 2x T4; we use one."""
    if single_gpu:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")  # as in Unsloth's official Kaggle GRPO notebook


def load_model(cfg: Config):
    from unsloth import FastLanguageModel  # must be imported before trl/transformers

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg.model_name,
        max_seq_length=cfg.max_seq_length,
        load_in_4bit=False,  # 16-bit LoRA
        fast_inference=True,  # vLLM
        max_lora_rank=cfg.lora_rank,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_rank,
        target_modules=TARGET_MODULES,
        lora_alpha=cfg.lora_alpha,
        use_gradient_checkpointing="unsloth",
        random_state=cfg.seed,
    )
    _check_lm_head(model)
    return model, tokenizer


def _check_lm_head(model) -> None:
    """Qwen3-1.7B ties lm_head to the input embeddings. transformers may warn 'lm_head.weight newly
    initialized' while loading; verify the HF-side head really equals the embeddings (training uses it)."""
    try:
        import torch

        emb = model.get_input_embeddings().weight
        head = model.get_output_embeddings().weight
        tied = emb.data_ptr() == head.data_ptr() or (emb.shape == head.shape and torch.equal(emb, head))
        print(f"[load_model] lm_head tied to input embeddings: {tied}", flush=True)
        if not tied:
            print("[load_model] WARNING: lm_head differs from embeddings; training logprobs would be wrong", flush=True)
    except Exception as e:  # diagnostic only
        print(f"[load_model] lm_head check skipped: {e}", flush=True)


def load_adapter(model, adapter: str):
    """Return a vLLM LoRARequest for a local adapter dir or a HF Hub repo id."""
    path = adapter
    if not os.path.isdir(path):
        from huggingface_hub import snapshot_download

        path = snapshot_download(adapter)
    return model.load_lora(path)


def generate(
    model,
    prompts: list[str],
    *,
    n: int = 1,
    temperature: float = 0.0,
    max_tokens: int = 256,
    seed: int | None = 42,
    lora_request=None,
    chunk_size: int = 256,
    cache_path: str | None = None,
) -> list[list[str]]:
    """Generate n completions per prompt. Returns texts[i][j].

    With cache_path, finished chunks are appended to a JSONL file and skipped on rerun, so an interrupted
    session can resume.
    """
    from vllm import SamplingParams

    params = SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=max_tokens, seed=seed)
    done: dict[int, list[str]] = {}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                done[rec["i"]] = rec["texts"]
    t0 = time.time()
    for start in range(0, len(prompts), chunk_size):
        idxs = [i for i in range(start, min(start + chunk_size, len(prompts))) if i not in done]
        if not idxs:
            continue
        outs = model.fast_generate([prompts[i] for i in idxs], sampling_params=params, lora_request=lora_request)
        new = {i: [o.text for o in out.outputs] for i, out in zip(idxs, outs)}
        done.update(new)
        if cache_path:
            with open(cache_path, "a", encoding="utf-8") as f:
                for i, texts in new.items():
                    f.write(json.dumps({"i": i, "texts": texts}, ensure_ascii=False) + "\n")
        print(f"  generated {len(done)}/{len(prompts)} prompts ({time.time() - t0:.0f}s)", flush=True)
    return [done[i] for i in range(len(prompts))]
