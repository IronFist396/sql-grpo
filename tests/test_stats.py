import pytest

from sql_grpo.stats import bootstrap_ci, mcnemar_exact, mean_pass_at_k, paired_bootstrap_diff, pass_at_k


def test_pass_at_k_edges():
    assert pass_at_k(16, 0, 4) == 0.0
    assert pass_at_k(16, 16, 4) == 1.0
    assert pass_at_k(16, 5, 1) == pytest.approx(5 / 16)
    assert pass_at_k(4, 1, 2) == pytest.approx(1 - 3 / 6)  # 1 - C(3,2)/C(4,2)
    assert pass_at_k(16, 13, 4) == 1.0  # fewer than k wrong samples


def test_mean_pass_at_k():
    assert mean_pass_at_k([(4, 0), (4, 4)], 1) == pytest.approx(0.5)


def test_mcnemar_known_table():
    # 10 fixed, 2 broken -> exact two-sided p = 2 * P(X <= 2), X ~ Bin(12, 0.5) = 2 * 79/4096
    a = [False] * 10 + [True] * 2 + [True] * 50
    b = [True] * 10 + [False] * 2 + [True] * 50
    res = mcnemar_exact(a, b)
    assert res["fixed"] == 10 and res["broken"] == 2
    assert res["p_value"] == pytest.approx(2 * 79 / 4096)


def test_mcnemar_no_discordant():
    assert mcnemar_exact([True, False], [True, False])["p_value"] == 1.0


def test_bootstrap_ci_contains_mean():
    vals = [1.0] * 60 + [0.0] * 40
    mean, lo, hi = bootstrap_ci(vals, n_boot=2000)
    assert mean == pytest.approx(0.6)
    assert lo < 0.6 < hi
    assert 0.45 < lo and hi < 0.75


def test_paired_diff():
    a = [0.0] * 50 + [1.0] * 50
    b = [1.0] * 100
    mean, lo, hi = paired_bootstrap_diff(a, b, n_boot=2000)
    assert mean == pytest.approx(0.5) and lo > 0.3
