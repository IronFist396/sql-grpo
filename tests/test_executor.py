import sqlite3

from sql_grpo.executor import execute, execute_many, is_read_query


def test_simple_select(db_path):
    r = execute(db_path, "SELECT name FROM customer WHERE city = 'Paris' ORDER BY name")
    assert r.status == "ok"
    assert r.rows == [("Alice",), ("Cara",)]


def test_insert_is_rejected_and_db_unchanged(db_path):
    assert execute(db_path, "INSERT INTO customer VALUES (9,'X','Y',1)").status == "rejected"
    # even if smuggled behind WITH, the authorizer / read-only connection refuses the write
    r = execute(db_path, "WITH x AS (SELECT 1) INSERT INTO customer VALUES (9,'X','Y',1)")
    assert r.status in ("rejected", "error")
    assert execute(db_path, "SELECT COUNT(*) FROM customer").rows == [(5,)]


def test_pragma_and_attach_rejected(db_path):
    assert execute(db_path, "PRAGMA table_info(customer)").status == "rejected"
    assert execute(db_path, "SELECT * FROM pragma_table_info('customer')").status == "rejected"
    assert execute(db_path, "ATTACH DATABASE 'x.db' AS x").status == "rejected"


def test_replace_function_allowed(db_path):
    r = execute(db_path, "SELECT REPLACE(name, 'A', 'a') FROM customer WHERE id = 1")
    assert r.status == "ok" and r.rows == [("alice",)]


def test_leading_comment_ok(db_path):
    assert execute(db_path, "-- hi\n/* x */ SELECT 1").status == "ok"


def test_recursive_cte_works(db_path):
    r = execute(db_path, "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x < 5) SELECT SUM(x) FROM c")
    assert r.status == "ok" and r.rows == [(15,)]


def test_syntax_error(db_path):
    r = execute(db_path, "SELECT FROM WHERE")
    assert r.status == "error" and r.error


def test_unknown_column_error(db_path):
    r = execute(db_path, "SELECT nope FROM customer")
    assert r.status == "error" and "no such column" in r.error


def test_timeout_on_slow_query(db_path):
    slow = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT COUNT(*) FROM c"
    r = execute(db_path, slow, timeout_s=0.3)
    assert r.status == "timeout"
    assert r.elapsed_s < 3


def test_row_cap(db_path):
    q = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x < 50) SELECT x FROM c"
    r = execute(db_path, q, max_rows=10)
    assert r.status == "ok" and r.truncated and len(r.rows) == 10


def test_multiple_statements_rejected(db_path):
    assert execute(db_path, "SELECT 1; SELECT 2").status == "rejected"


def test_is_read_query():
    assert is_read_query("  select 1")
    assert is_read_query("WITH a AS (SELECT 1) SELECT * FROM a")
    assert not is_read_query("DELETE FROM t")


def test_execute_many_keeps_order(db_path):
    jobs = [(db_path, f"SELECT {i}") for i in range(20)]
    res = execute_many(jobs, max_workers=4)
    assert [r.rows[0][0] for r in res] == list(range(20))


def test_missing_db_is_error(tmp_path):
    r = execute(str(tmp_path / "nope.sqlite"), "SELECT 1")
    assert r.status == "error"
    assert isinstance(r.error, str)
    assert sqlite3  # keep import used
