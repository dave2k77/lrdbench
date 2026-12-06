"""Empirical and oracle preprocessing operators for nonstationary time series."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

from lrdbench.interfaces import BasePreprocessing
from lrdbench.preprocessing._common import build_preprocessed_series, standardize
from lrdbench.schema import SeriesRecord


def _rolling_mean_std(
    x: np.ndarray,
    *,
    window: int,
    center: bool,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    if window < 2:
        raise ValueError("rolling window must be at least 2")
    if window > x.size:
        raise ValueError("rolling window must not exceed record length")
    if center:
        pad_left = window // 2
        pad_right = window - 1 - pad_left
    else:
        pad_left = window - 1
        pad_right = 0
    arr = np.asarray(x, dtype=float)
    offset = float(np.mean(arr)) if arr.size else 0.0
    shifted = arr - offset
    mode: Literal["reflect", "edge"] = "reflect" if arr.size > 1 else "edge"
    xp = np.pad(shifted, (pad_left, pad_right), mode=mode)
    c1 = np.concatenate(([0.0], np.cumsum(xp)))
    c2 = np.concatenate(([0.0], np.cumsum(xp * xp)))
    sums = c1[window:] - c1[:-window]
    sums2 = c2[window:] - c2[:-window]
    mean_shifted = sums / float(window)
    var = np.maximum(sums2 / float(window) - mean_shifted * mean_shifted, 0.0)
    return mean_shifted + offset, np.sqrt(var + eps)


def _latent_array(record: SeriesRecord, key: str) -> np.ndarray:
    value = record.latent_components.get(key)
    if value is None:
        raise ValueError(f"record {record.record_id!r} has no latent component {key!r}")
    arr = np.asarray(value, dtype=float)
    if arr.shape != record.values.shape:
        raise ValueError(
            f"latent component {key!r} shape {arr.shape} does not match values {record.values.shape}"
        )
    return arr


class RollingZScorePreprocessing(BasePreprocessing):
    """Empirical rolling-window mean/standard-deviation normalisation."""

    VERSION = "0.2.0"

    @property
    def name(self) -> str:
        """Registry identifier for rolling z-score preprocessing."""
        return "rolling_zscore"

    @property
    def family(self) -> str:
        """Correction family (``'empirical_variance'``)."""
        return "empirical_variance"

    @property
    def kind(self) -> str:
        """Operator kind (``'empirical'``)."""
        return "empirical"

    @property
    def version(self) -> str:
        """Implementation version string."""
        return self.VERSION

    def apply(
        self,
        record: SeriesRecord,
        *,
        params: Mapping[str, Any],
        seed: int | None,
        manifest_id: str | None,
        new_record_id: str,
    ) -> SeriesRecord:
        """Normalise ``record.values`` by local rolling mean and standard deviation.

        Args:
            record: Input :class:`SeriesRecord`.
            params: Operator parameters (``window``, ``eps``, ``center``).
            seed: Unused RNG seed recorded for provenance uniformity.
            manifest_id: Manifest identifier for provenance.
            new_record_id: Identifier assigned to the corrected record.

        Returns:
            Corrected :class:`SeriesRecord`.
        """
        _ = seed
        x = np.asarray(record.values, dtype=float)
        window = int(params.get("window", 128))
        eps = float(params.get("eps", 1e-8))
        center = bool(params.get("center", True))
        offset = float(np.mean(x)) if x.size else 0.0
        x_shifted = x - offset
        mean_rel, std = _rolling_mean_std(x_shifted, window=window, center=center, eps=eps)
        corrected = standardize((x_shifted - mean_rel) / std)
        return build_preprocessed_series(
            record,
            new_record_id=new_record_id,
            values=corrected,
            manifest_id=manifest_id,
            op_name=self.name,
            op_family=self.family,
            op_kind=self.kind,
            op_params=params,
            op_version=self.version,
            correction_target="local_mean_variance",
            seed=seed,
        )


class PolynomialDetrendPreprocessing(BasePreprocessing):
    """Empirical global polynomial detrending and variance standardisation."""

    VERSION = "0.1.0"

    @property
    def name(self) -> str:
        """Registry identifier for polynomial detrending."""
        return "polynomial_detrend"

    @property
    def family(self) -> str:
        """Correction family (``'empirical_trend'``)."""
        return "empirical_trend"

    @property
    def kind(self) -> str:
        """Operator kind (``'empirical'``)."""
        return "empirical"

    @property
    def version(self) -> str:
        """Implementation version string."""
        return self.VERSION

    def apply(
        self,
        record: SeriesRecord,
        *,
        params: Mapping[str, Any],
        seed: int | None,
        manifest_id: str | None,
        new_record_id: str,
    ) -> SeriesRecord:
        """Subtract a global degree-``order`` polynomial fit from ``record.values``.

        Args:
            record: Input :class:`SeriesRecord`.
            params: Operator parameters containing non-negative integer ``order``.
            seed: Unused RNG seed recorded for provenance uniformity.
            manifest_id: Manifest identifier for provenance.
            new_record_id: Identifier assigned to the corrected record.

        Returns:
            Detrended and standardised :class:`SeriesRecord`.

        Raises:
            ValueError: If ``order < 0``.
        """
        _ = seed
        x = np.asarray(record.values, dtype=float)
        order = int(params.get("order", 1))
        if order < 0:
            raise ValueError("polynomial detrend order must be non-negative")
        t = np.linspace(-1.0, 1.0, x.size, dtype=float)
        coef = np.polyfit(t, x, deg=order)
        trend = np.polyval(coef, t)
        corrected = standardize(x - trend)
        return build_preprocessed_series(
            record,
            new_record_id=new_record_id,
            values=corrected,
            manifest_id=manifest_id,
            op_name=self.name,
            op_family=self.family,
            op_kind=self.kind,
            op_params=params,
            op_version=self.version,
            correction_target="trend",
            seed=seed,
        )


class OracleGainPreprocessing(BasePreprocessing):
    """Simulation oracle inverting latent time-varying multiplicative gain modulation."""

    VERSION = "0.2.0"

    @property
    def name(self) -> str:
        """Registry identifier for oracle gain demodulation."""
        return "oracle_gain"

    @property
    def family(self) -> str:
        """Correction family (``'oracle_gain'``)."""
        return "oracle_gain"

    @property
    def kind(self) -> str:
        """Operator kind (``'oracle'``)."""
        return "oracle"

    @property
    def version(self) -> str:
        """Implementation version string."""
        return self.VERSION

    def apply(
        self,
        record: SeriesRecord,
        *,
        params: Mapping[str, Any],
        seed: int | None,
        manifest_id: str | None,
        new_record_id: str,
    ) -> SeriesRecord:
        """Divide out the stored latent ``gain`` envelope prior to restandardisation.

        Args:
            record: Input :class:`SeriesRecord` exposing ``latent_components['gain']``.
            params: Operator parameters (optional ``eps`` denominator guard).
            seed: Unused RNG seed recorded for provenance uniformity.
            manifest_id: Manifest identifier for provenance.
            new_record_id: Identifier assigned to the oracle-corrected record.

        Returns:
            Gain-demodulated :class:`SeriesRecord`.
        """
        _ = seed
        eps = float(params.get("eps", 1e-8))
        gain = _latent_array(record, "gain")
        x = np.asarray(record.values, dtype=float)
        pre_mean = record.latent_components.get("pre_standardized_mean")
        pre_std = record.latent_components.get("pre_standardized_std")
        if pre_mean is not None and pre_std is not None:
            sigma_raw = float(record.annotations.get("sigma", 1.0))
            sigma = sigma_raw if (np.isfinite(sigma_raw) and sigma_raw > 0.0) else 1.0
            z = (x / sigma) * float(pre_std) + float(pre_mean)
            corrected = standardize(z / (gain + eps))
        else:
            corrected = standardize((x - float(np.mean(x))) / (gain + eps))
        return build_preprocessed_series(
            record,
            new_record_id=new_record_id,
            values=corrected,
            manifest_id=manifest_id,
            op_name=self.name,
            op_family=self.family,
            op_kind=self.kind,
            op_params=params,
            op_version=self.version,
            correction_target="gain",
            seed=seed,
        )


class OracleDriftPreprocessing(BasePreprocessing):
    """Simulation oracle subtracting the known latent additive drift component."""

    VERSION = "0.1.0"

    @property
    def name(self) -> str:
        """Registry identifier for oracle drift subtraction."""
        return "oracle_drift"

    @property
    def family(self) -> str:
        """Correction family (``'oracle_drift'``)."""
        return "oracle_drift"

    @property
    def kind(self) -> str:
        """Operator kind (``'oracle'``)."""
        return "oracle"

    @property
    def version(self) -> str:
        """Implementation version string."""
        return self.VERSION

    def apply(
        self,
        record: SeriesRecord,
        *,
        params: Mapping[str, Any],
        seed: int | None,
        manifest_id: str | None,
        new_record_id: str,
    ) -> SeriesRecord:
        """Subtract ``latent_components['observed_drift']`` from ``record.values``.

        Args:
            record: Input :class:`SeriesRecord` carrying ``observed_drift``.
            params: Operator parameter mapping.
            seed: Unused RNG seed recorded for provenance uniformity.
            manifest_id: Manifest identifier for provenance.
            new_record_id: Identifier assigned to the oracle-corrected record.

        Returns:
            Drift-subtracted :class:`SeriesRecord`.
        """
        _ = seed
        drift = _latent_array(record, "observed_drift")
        corrected = standardize(np.asarray(record.values, dtype=float) - drift)
        return build_preprocessed_series(
            record,
            new_record_id=new_record_id,
            values=corrected,
            manifest_id=manifest_id,
            op_name=self.name,
            op_family=self.family,
            op_kind=self.kind,
            op_params=params,
            op_version=self.version,
            correction_target="drift",
            seed=seed,
        )


class OracleStateZScorePreprocessing(BasePreprocessing):
    """Simulation oracle applying state-conditioned z-scoring across latent regimes."""

    VERSION = "0.1.0"

    @property
    def name(self) -> str:
        """Registry identifier for oracle state-wise standardisation."""
        return "oracle_state_zscore"

    @property
    def family(self) -> str:
        """Correction family (``'oracle_state'``)."""
        return "oracle_state"

    @property
    def kind(self) -> str:
        """Operator kind (``'oracle'``)."""
        return "oracle"

    @property
    def version(self) -> str:
        """Implementation version string."""
        return self.VERSION

    def apply(
        self,
        record: SeriesRecord,
        *,
        params: Mapping[str, Any],
        seed: int | None,
        manifest_id: str | None,
        new_record_id: str,
    ) -> SeriesRecord:
        """Standardise samples within discrete or quantile-binned latent states.

        Args:
            record: Input :class:`SeriesRecord` carrying ``latent_components['state']``.
            params: Operator parameters (optional integer ``bins`` count).
            seed: Unused RNG seed recorded for provenance uniformity.
            manifest_id: Manifest identifier for provenance.
            new_record_id: Identifier assigned to the oracle-corrected record.

        Returns:
            State-normalised :class:`SeriesRecord`.
        """
        _ = seed
        state = _latent_array(record, "state")
        x = np.asarray(record.values, dtype=float)
        bins = int(params.get("bins", 2))
        corrected = np.empty_like(x, dtype=float)
        unique = np.unique(state)
        if unique.size <= max(2, bins) and np.allclose(unique, np.round(unique)):
            labels = state
        else:
            qs = np.linspace(0.0, 1.0, bins + 1)
            edges = np.quantile(state, qs)
            labels = np.digitize(state, edges[1:-1], right=False)
        for label in np.unique(labels):
            mask = labels == label
            corrected[mask] = standardize(x[mask]) if int(np.sum(mask)) > 1 else 0.0
        return build_preprocessed_series(
            record,
            new_record_id=new_record_id,
            values=standardize(corrected),
            manifest_id=manifest_id,
            op_name=self.name,
            op_family=self.family,
            op_kind=self.kind,
            op_params=params,
            op_version=self.version,
            correction_target="state",
            seed=seed,
        )
