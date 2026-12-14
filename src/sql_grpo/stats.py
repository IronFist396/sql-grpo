"""Small, dependency-free statistics: pass@k, bootstrap CIs, exact McNemar."""

from __future__ import annotations

import random
from math import comb


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al. 2021): 1 - C(n-c, k) / C(n, k)."""
    if k > n:
        raise ValueError("k must be <= n")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def mean_pass_at_k(counts: list[tuple[int, int]], k: int) -> float:
    """counts = [(n_samples, n_correct), ...] per example."""
    return sum(pass_at_k(n, c, k) for n, c in counts) / len(counts)


def _percentile(sorted_vals: list[float], q: float) -> float:
    idx = q * (len(sorted_vals) - 1)
    lo, hi = int(idx), min(int(idx) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def bootstrap_ci(values: list[float], n_boot: int = 10_000, alpha: float = 0.05, seed: int = 42):
    """Mean and percentile-bootstrap CI over examples."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return sum(values) / n, _percentile(means, alpha / 2), _percentile(means, 1 - alpha / 2)


def paired_bootstrap_diff(a: list[float], b: list[float], n_boot: int = 10_000, alpha: float = 0.05, seed: int = 42):
    """Mean of (b - a) with a paired percentile-bootstrap CI. a, b are per-example scores on the same examples."""
    assert len(a) == len(b)
    diffs = [y - x for x, y in zip(a, b)]
    return bootstrap_ci(diffs, n_boot, alpha, seed)


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    """Exact two-sided McNemar test on paired binary outcomes (binomial test on discordant pairs)."""
    assert len(a) == len(b)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)  # fixed
    only_a = sum(1 for x, y in zip(a, b) if x and not y)  # broken
    n = only_a + only_b
    if n == 0:
        return {"fixed": 0, "broken": 0, "p_value": 1.0}
    k = min(only_a, only_b)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n
    return {"fixed": only_b, "broken": only_a, "p_value": min(1.0, p)}
