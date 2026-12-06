"""Shared numerical helpers for normalization, scale grids, OLS regression, and QR DFA."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def standardize_1d(
    x: np.ndarray,
    *,
    zero_if_constant: bool = False,
    eps: float = 1e-12,
) -> np.ndarray:
    """Centre and scale a 1-D array to zero mean and approximate unit standard deviation.

    Args:
        x: Input numeric array.
        zero_if_constant: When ``True``, return zeros if ``std < eps``.
        eps: Small denominator safeguard for near-constant inputs.

    Returns:
        1-D standardised ``float64`` array.
    """
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return arr
    centered = arr - float(np.mean(arr))
    sd = float(np.std(centered))
    if zero_if_constant:
        if sd < eps:
            return np.zeros_like(centered, dtype=float)
        return np.asarray(centered / sd, dtype=float)
    return np.asarray(centered / (sd + eps), dtype=float)


def ols_slope(
    xs: Sequence[float] | np.ndarray,
    ys: Sequence[float] | np.ndarray,
    *,
    min_points: int = 3,
) -> float | None:
    """Return the ordinary least-squares slope of ``ys`` against ``xs``, or ``None``.

    Args:
        xs: Predictor coordinates.
        ys: Response values aligned to ``xs``.
        min_points: Minimum number of observations required for regression.

    Returns:
        Finite fitted linear slope, or ``None`` if insufficient or degenerate.
    """
    x_arr = np.asarray(xs, dtype=float)
    y_arr = np.asarray(ys, dtype=float)
    if x_arr.size < min_points or y_arr.size < min_points or x_arr.size != y_arr.size:
        return None
    xm = float(np.mean(x_arr))
    ym = float(np.mean(y_arr))
    denom = float(np.sum((x_arr - xm) ** 2))
    if denom < 1e-20:
        return None
    slope = float(np.sum((x_arr - xm) * (y_arr - ym)) / denom)
    return slope if np.isfinite(slope) else None


def generate_log_scales(
    min_scale: int,
    max_scale: int,
    *,
    ratio: float = 1.25,
) -> list[int]:
    """Generate monotonically increasing integer scales spaced by multiplicative ``ratio``.

    Args:
        min_scale: Minimum integer window/box size.
        max_scale: Inclusive upper scale bound.
        ratio: Multiplicative growth factor between successive scales (``>= 1.01``).

    Returns:
        Strictly increasing list of integer scales in ``[min_scale, max_scale]``.
    """
    scales: list[int] = []
    s = int(min_scale)
    hi = int(max_scale)
    step_ratio = max(1.01, float(ratio))
    while s <= hi:
        scales.append(s)
        s = int(max(s + 1, round(s * step_ratio)))
    return scales


def dfa_fluctuation_curve(
    x: np.ndarray,
    *,
    detrend_order: int = 1,
    min_scale: int = 8,
    max_scale: int | None = None,
    ratio: float = 1.25,
    min_points: int = 4,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(log_scale, log_fluctuation)`` pairs using per-scale reduced QR detrending.

    Args:
        x: 1-D finite input signal array.
        detrend_order: Local polynomial detrending degree ``m >= 0``.
        min_scale: Minimum box size in samples.
        max_scale: Optional maximum box size (defaults to ``n // 4``).
        ratio: Multiplicative spacing factor between scales.
        min_points: Minimum number of valid scale points required.

    Returns:
        Tuple ``(log_s, log_f)`` of ``float64`` arrays, or ``None`` when
        inputs are non-finite or too short.
    """
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1 or not np.isfinite(arr).all():
        return None
    n = arr.size
    if n < 64:
        return None
    y = np.cumsum(arr - float(np.mean(arr)))
    hi = (max(min_scale + 4, n // 4) if min_scale >= 16 else n // 4) if max_scale is None else int(max_scale)
    hi = min(hi, n // 2)
    if hi <= min_scale:
        return None

    scales = generate_log_scales(min_scale, hi, ratio=ratio)
    order = max(0, int(detrend_order))
    log_s: list[float] = []
    log_f: list[float] = []
    for box in scales:
        if box < order + 2:
            continue
        n_seg = n // box
        if n_seg < 2:
            continue
        segs = y[: n_seg * box].reshape(n_seg, box)
        if order == 0:
            resid = segs - np.mean(segs, axis=1, keepdims=True)
        else:
            # Orthonormalise polynomial basis [1, t, ..., t^m] on [-1, 1] once per
            # scale via reduced QR so all n_seg windows detrend with one matrix multiply.
            t = np.linspace(-1.0, 1.0, box)
            design = np.vander(t, order + 1, increasing=True)
            q, _ = np.linalg.qr(design, mode="reduced")
            resid = segs - (segs @ q) @ q.T
        rss = float(np.sum(resid * resid))
        count = n_seg * box
        if count == 0 or rss <= 0.0:
            continue
        rms = math.sqrt(rss / count)
        if rms <= 0.0:
            continue
        log_s.append(math.log(float(box)))
        log_f.append(math.log(rms))
    if len(log_s) < min_points:
        return None
    return np.asarray(log_s, dtype=float), np.asarray(log_f, dtype=float)
