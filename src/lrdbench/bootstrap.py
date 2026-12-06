"""Circular block bootstrap resampling and percentile/basic confidence interval helpers."""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np


def circular_block_resample(x: np.ndarray, rng: np.random.Generator, block_len: int) -> np.ndarray:
    """Circular block bootstrap resample of the same length as ``x``.

    The series is treated as circular (wrap-around at the boundaries) to
    avoid edge artefacts. Blocks are concatenated until the desired length
    is reached, then truncated.

    Args:
        x: 1-D input array.
        rng: NumPy random generator instance.
        block_len: Block length in samples. Clamped to ``[1, len(x)]``.

    Returns:
        A resampled array of the same shape as ``x``.
    """
    n = int(x.size)
    if n == 0:
        return x
    bl = max(1, min(block_len, n))
    n_blocks = (n + bl - 1) // bl
    starts = rng.integers(0, n, size=n_blocks)
    idx = (starts[:, None] + np.arange(bl)[None, :]).ravel()[:n] % n
    return np.asarray(x[idx], dtype=np.float64)


def bootstrap_statistic_distribution(
    x: np.ndarray,
    rng: np.random.Generator,
    statistic: Callable[[np.ndarray], float | None],
    *,
    n_boot: int,
    block_len: int,
    diagnostics: dict[str, object] | None = None,
) -> np.ndarray:
    """Compute a bootstrap distribution for ``statistic`` using circular block resampling.

    Only finite replicate values are retained. Every attempted draw is counted;
    invalid values and exceptions are recorded separately in ``diagnostics``.
    When no diagnostics sink is supplied, discarded draws emit a warning.
    This accounting does not establish statistical validity of the bootstrap.

    Args:
        x: 1-D input array (the original time series).
        rng: NumPy random generator instance.
        statistic: Function that takes a 1-D array and returns a scalar or ``None``.
        n_boot: Nonnegative number of bootstrap replicates; zero disables resampling.
        block_len: Block length in samples. A common pragmatic default is
            ``max(4, n // 10)``.
        diagnostics: Optional mutable mapping populated in place with attempt,
            used, invalid, failed, and failure-reason counts.

    Returns:
        1-D ``float64`` array of finite bootstrap replicates.

    Raises:
        ValueError: If ``n_boot`` is negative.
    """
    if n_boot < 0:
        raise ValueError("n_boot must be nonnegative")
    reps: list[float] = []
    invalid = failed = 0
    reasons: dict[str, int] = {}
    for _ in range(n_boot):
        xb = circular_block_resample(x, rng, block_len)
        try:
            s = statistic(xb)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            reason = f"exception:{type(exc).__name__}"
            reasons[reason] = reasons.get(reason, 0) + 1
            continue
        if s is not None and np.isfinite(s):
            reps.append(float(s))
        else:
            invalid += 1
            reason = "none" if s is None else "nonfinite"
            reasons[reason] = reasons.get(reason, 0) + 1
    if diagnostics is not None:
        diagnostics.update(
            {
                "bootstrap_replicates_attempted": n_boot,
                "bootstrap_replicates_used": len(reps),
                "bootstrap_replicates_invalid": invalid,
                "bootstrap_replicates_failed": failed,
                "bootstrap_failure_reasons": reasons,
            }
        )
    elif invalid or failed:
        warnings.warn(
            f"bootstrap discarded {invalid} invalid and {failed} failed draws of {n_boot}",
            RuntimeWarning,
            stacklevel=2,
        )
    return np.asarray(reps, dtype=np.float64)


def symmetric_percentile_cis(
    samples: np.ndarray, alphas: tuple[float, ...]
) -> tuple[tuple[float, float, float], ...]:
    """Symmetric percentile confidence intervals from bootstrap samples.

    For each nominal level ``alpha`` the interval is
    ``[q_{(1-alpha)/2}, q_{1-(1-alpha)/2}]`` where ``q`` denotes the sample
    quantile of the bootstrap distribution.

    Args:
        samples: 1-D array of bootstrap replicates (e.g. from
            :func:`bootstrap_statistic_distribution`).
        alphas: Nominal coverage levels (e.g. ``(0.95, 0.99)``). Invalid
            values outside ``(0, 1)`` are skipped.

    Returns:
        Tuple of ``(alpha, lower, upper)`` for each valid, deduplicated alpha.
        Empty if ``samples`` has no elements.
    """
    if samples.size == 0:
        return ()
    out: list[tuple[float, float, float]] = []
    for alpha in sorted({float(a) for a in alphas}):
        if not 0.0 < alpha < 1.0:
            continue
        tail = (1.0 - alpha) / 2.0
        lo = float(np.quantile(samples, tail))
        hi = float(np.quantile(samples, 1.0 - tail))
        out.append((alpha, lo, hi))
    return tuple(out)


def basic_bootstrap_cis(
    samples: np.ndarray, point: float, alphas: tuple[float, ...]
) -> tuple[tuple[float, float, float], ...]:
    """Compute basic (reverse-percentile / pivotal) bootstrap confidence intervals.

    Uses ``[2 * point - q_hi, 2 * point - q_lo]`` for each nominal coverage level.

    Args:
        samples: 1-D array of finite bootstrap replicates.
        point: Finite full-sample point estimate.
        alphas: Nominal coverage levels in ``(0, 1)``.

    Returns:
        Tuple of ``(alpha, lower, upper)`` intervals for finite inputs and valid alphas.
    """
    if samples.size == 0 or not np.isfinite(point):
        return ()
    out: list[tuple[float, float, float]] = []
    p = float(point)
    for alpha in sorted({float(a) for a in alphas}):
        if not 0.0 < alpha < 1.0:
            continue
        tail = (1.0 - alpha) / 2.0
        q_lo = float(np.quantile(samples, tail))
        q_hi = float(np.quantile(samples, 1.0 - tail))
        out.append((alpha, 2.0 * p - q_hi, 2.0 * p - q_lo))
    return tuple(out)
