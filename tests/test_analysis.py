import csv

from sql_grpo.analysis import bucket, bucket_fractions, write_comparison_csv
from sql_grpo.evaluate import greedy_report, passk_report, score_greedy, score_samples


def test_buckets():
    assert bucket({"status": "correct"}) == "correct"
    assert bucket({"status": "wrong"}) == "wrong_result"
    assert bucket({"status": "error", "error": "no such column: foo"}) == "error_schema"
    assert bucket({"status": "error", "error": "no such table: bar"}) == "error_schema"
    assert bucket({"status": "error", "error": "ambiguous column name: id"}) == "error_schema"
    assert bucket({"status": "error", "error": 'near "FROM": syntax error'}) == "error_other"
    assert bucket({"status": "no_sql"}) == "no_sql"
    assert bucket({"status": "timeout"}) == "timeout"


def test_fractions_sum_to_one():
    recs = [{"status": "correct"}, {"status": "wrong"}, {"status": "error", "error": "no such column: x"}, {"status": "no_sql"}]
    fr = bucket_fractions(recs)
    assert abs(sum(fr.values()) - 1) < 1e-9 and fr["correct"] == 0.25


def _rows(db_path):
    base = {"db_id": "shop", "db_path": db_path, "question": "q"}
    return [
        {**base, "idx": 0, "gold_sql": "SELECT name FROM customer WHERE city = 'Paris'"},
        {**base, "idx": 1, "gold_sql": "SELECT COUNT(*) FROM customer"},
    ]


def test_end_to_end_scoring_and_comparison(db_path, tmp_path):
    rows = _rows(db_path)
    before = score_greedy(rows, ["```sql\nSELECT name FROM customer\n```", "```sql\nSELECT COUNT(*) FROM customer\n```"])
    after = score_greedy(rows, ["```sql\nSELECT name FROM customer WHERE city='Paris'\n```", "oops"])
    assert [r["correct"] for r in before] == [False, True]
    assert [r["correct"] for r in after] == [True, False]
    rep = greedy_report(after, "m")
    assert rep["exec_accuracy"] == 0.5 and rep["no_sql_rate"] == 0.5
    counts = write_comparison_csv(before, after, str(tmp_path / "cmp.csv"))
    assert counts == {"fixed": 1, "broken": 1}
    with open(tmp_path / "cmp.csv") as f:
        assert [r["change"] for r in csv.DictReader(f)] == ["fixed", "broken"]


def test_samples_passk(db_path):
    rows = _rows(db_path)
    good0 = "```sql\nSELECT name FROM customer WHERE city='Paris'\n```"
    good1 = "```sql\nSELECT COUNT(id) FROM customer\n```"
    recs = score_samples(rows, [[good0, "x", "x", "x"], [good1] * 4], max_workers=2)
    assert [r["n_correct"] for r in recs] == [1, 4]
    rep = passk_report(recs, ks=(1, 4, 16))
    assert rep["pass@1"] == 0.625 and rep["pass@4"] == 1.0 and "pass@16" not in rep
