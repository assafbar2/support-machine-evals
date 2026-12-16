"""Unbiased pass@k and pass^k reliability metrics (after Chen et al. & tau-bench)."""

from __future__ import annotations

import math


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k: probability at least 1 of k samples passes.

    Args:
        n: Total number of independent trials executed for a case.
        c: Number of passing trials (0 <= c <= n).
        k: Target k (1 <= k <= n).
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if k < 1 or k > n:
        raise ValueError(f"k must satisfy 1 <= k <= n (got k={k}, n={n})")
    if c < 0 or c > n:
        raise ValueError(f"c must satisfy 0 <= c <= n (got c={c}, n={n})")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def pass_pow_k(n: int, c: int, k: int) -> float:
    """Empirical pass^k: probability that ALL k independent runs pass.

    Useful for operational support tasks where one unsafe slip breaks trust.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if k < 1:
        raise ValueError("k must be >= 1")
    if c < 0 or c > n:
        raise ValueError(f"c must satisfy 0 <= c <= n (got c={c}, n={n})")
    return (c / n) ** k
