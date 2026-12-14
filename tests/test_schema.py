from sql_grpo.prompts import SYSTEM_PROMPT, build_messages
from sql_grpo.schema import serialize_schema


def test_schema_has_both_tables(db_path):
    s = serialize_schema(db_path)
    lines = s.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("CREATE TABLE customer")
    assert lines[1].startswith("CREATE TABLE orders")
    assert "  " not in s  # whitespace normalised


def test_messages(db_path):
    m = build_messages(serialize_schema(db_path), "How many customers?")
    assert m[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert m[1]["content"].startswith("Database schema:\nCREATE TABLE customer")
    assert m[1]["content"].endswith("\n\nQuestion: How many customers?")
