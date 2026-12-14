from sql_grpo.extract import extract_sql, split_statements


def test_single_sql_block():
    assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"


def test_takes_last_sql_block():
    text = "```sql\nSELECT 1\n```\nActually:\n```sql\nSELECT 2\n```"
    assert extract_sql(text) == "SELECT 2"


def test_bare_block_fallback():
    assert extract_sql("```\nSELECT name FROM t\n```") == "SELECT name FROM t"


def test_missing_block_returns_none():
    assert extract_sql("The answer is the singer table.") is None
    assert extract_sql("") is None
    assert extract_sql(None) is None


def test_bare_sql_accepted():
    # what Qwen3-1.7B actually emits in non-thinking mode
    assert extract_sql("SELECT COUNT(*) FROM singer;") == "SELECT COUNT(*) FROM singer"
    assert extract_sql("<think>\n\n</think>\n\nselect a from t") == "select a from t"
    assert extract_sql("WITH x AS (SELECT 1) SELECT * FROM x") == "WITH x AS (SELECT 1) SELECT * FROM x"
    assert extract_sql("SELECT 1; SELECT 2;") is None  # still single statement only
    assert extract_sql("Here is the query: SELECT 1") is None  # prose before SQL is not accepted


def test_think_tags_are_stripped():
    text = "<think>\n```sql\nSELECT wrong\n```\n</think>\n\n```sql\nSELECT right\n```"
    assert extract_sql(text) == "SELECT right"
    assert extract_sql("<think></think>\n```sql\nSELECT 1\n```") == "SELECT 1"


def test_multi_statement_rejected():
    assert extract_sql("```sql\nSELECT 1; DROP TABLE t;\n```") is None


def test_semicolon_inside_string_is_not_a_split():
    assert extract_sql("```sql\nSELECT * FROM t WHERE a = 'x;y';\n```") == "SELECT * FROM t WHERE a = 'x;y'"


def test_empty_block_is_none():
    assert extract_sql("```sql\n\n```") is None


def test_split_statements_handles_comments_and_escaped_quotes():
    assert len(split_statements("SELECT 'it''s;' -- c;\n")) == 1
    assert len(split_statements("SELECT 'it''s;' FROM t /* ; */")) == 1
    assert len(split_statements("SELECT 1; SELECT 2")) == 2
