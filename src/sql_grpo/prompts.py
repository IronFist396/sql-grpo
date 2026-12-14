"""The one prompt used for training, both Qwen evals and the API reference model."""

from __future__ import annotations

SYSTEM_PROMPT = (
    "You are an expert SQLite assistant. Given a database schema and a question,\n"
    "write one SQLite query that answers the question.\n"
    "Return only the query inside a ```sql code block. Do not explain."
)


def build_messages(schema_text: str, question: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Database schema:\n{schema_text}\n\nQuestion: {question}"},
    ]


def format_prompt(tokenizer, messages: list[dict]) -> str:
    """Chat-template the messages for Qwen3 in non-thinking mode."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
