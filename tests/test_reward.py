from sql_grpo.reward import make_reward_functions, score_completion

GOLD = "SELECT name FROM customer WHERE city = 'Paris'"


def block(sql):
    return f"```sql\n{sql}\n```"


def test_reward_values(db_path):
    assert score_completion(block("SELECT name FROM customer WHERE city='Paris'"), db_path, GOLD).reward == 1.0
    wrong = score_completion(block("SELECT name FROM customer"), db_path, GOLD)
    assert wrong.reward == 0.1 and wrong.status == "wrong"
    assert score_completion(block("SELECT nope FROM customer"), db_path, GOLD).reward == 0.0
    assert score_completion("no sql here", db_path, GOLD).reward == 0.0
    assert score_completion(block("DELETE FROM customer"), db_path, GOLD).reward == 0.0


def test_exec_bonus_configurable(db_path):
    o = score_completion(block("SELECT name FROM customer"), db_path, GOLD, exec_bonus=0.0)
    assert o.reward == 0.0


def test_trl_reward_functions(db_path):
    funcs, weights = make_reward_functions(max_workers=2)
    assert len(funcs) == len(weights) and weights[0] == 1.0 and not any(weights[1:])
    completions = [
        [{"role": "assistant", "content": block("SELECT name FROM customer WHERE city = 'Paris'")}],
        block("SELECT name FROM customer"),  # standard (string) format also accepted
        "nothing",
        block("SELECT nope FROM t"),
    ]
    kw = dict(prompts=["p"] * 4, completions=completions, db_path=[db_path] * 4, gold_sql=[GOLD] * 4, db_id=["shop"] * 4)
    assert funcs[0](**kw) == [1.0, 0.1, 0.0, 0.0]
    by_name = {f.__name__: f(**kw) for f in funcs[1:]}
    assert by_name["frac_correct"] == [1, 0, 0, 0]
    assert by_name["frac_executable"] == [1, 1, 0, 0]
    assert by_name["frac_no_sql"] == [0, 0, 1, 0]
    assert by_name["frac_timeout"] == [0, 0, 0, 0]
    assert funcs[0].__name__ == "sql_execution_reward"


def test_gold_failure_raises_in_eval_and_scores_zero_in_training(db_path):
    import pytest

    bad_gold = "SELECT nope FROM customer"
    with pytest.raises(ValueError):
        score_completion(block("SELECT name FROM customer"), db_path, bad_gold)
    o = score_completion(block("SELECT name FROM customer"), db_path, bad_gold, gold_errors="zero")
    assert o.reward == 0.0 and o.status == "error"
    funcs, _ = make_reward_functions(max_workers=1)
    kw = dict(prompts=["p"], completions=[block("SELECT name FROM customer")], db_path=[db_path], gold_sql=[bad_gold])
    assert funcs[0](**kw) == [0.0]


def test_warm_gold_cache_drops_failing_rows(db_path):
    from sql_grpo.reward import warm_gold_cache

    rows = [{"db_path": db_path, "gold_sql": GOLD}, {"db_path": db_path, "gold_sql": "SELECT nope FROM customer"}]
    assert warm_gold_cache(rows, max_workers=2) == rows[:1]
