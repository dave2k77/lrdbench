"""Data-driven ML (Random Forest, SVR) and PyTorch sequence (1D CNN, LSTM) estimators."""

from __future__ import annotations

import pickle
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from lrdbench._numerics import standardize_1d
from lrdbench.interfaces import BaseEstimator
from lrdbench.schema import EstimateResult, EstimatorSpec, SeriesRecord
from lrdbench.validation import truth_for

DATA_DRIVEN_ESTIMATORS = frozenset({"MLRandomForest", "MLSVR", "MLCNN", "MLLSTM"})
_TRAINING_DATA_CACHE: ContextVar[dict[tuple[Any, ...], tuple[Any, ...]] | None] = ContextVar(
    "_TRAINING_DATA_CACHE", default=None
)


@contextmanager
def training_feature_cache() -> Iterator[None]:
    """Scope an in-memory feature/sequence cache across variants in one training run.

    Shares extracted scikit-learn feature matrices and fixed-length PyTorch
    sequence tensors across variants using the same ``(records, target_estimand)``
    inputs without changing training function call signatures.

    Yields:
        Context scope during which repeated feature extraction hits cache.
    """
    cache: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    token = _TRAINING_DATA_CACHE.set(cache)
    try:
        yield
    finally:
        _TRAINING_DATA_CACHE.reset(token)


def is_data_driven_estimator(name: str) -> bool:
    """Return whether ``name`` (or its ``base::variant`` stem) is a data-driven estimator.

    Args:
        name: Estimator or variant identifier.

    Returns:
        ``True`` if the base estimator is in :data:`DATA_DRIVEN_ESTIMATORS`.
    """
    return name.split("::", 1)[0] in DATA_DRIVEN_ESTIMATORS


def _base_name(spec: EstimatorSpec) -> str:
    params = dict(spec.parameter_schema)
    return str(params.get("_base_estimator_name", spec.name)).split("::", 1)[0]


def _as_clean_1d(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=float).reshape(-1)
    if x.size == 0:
        return x
    finite = np.isfinite(x)
    if np.all(finite):
        return x
    if not np.any(finite):
        return np.asarray([], dtype=float)
    med = float(np.median(x[finite]))
    return np.where(finite, x, med)


def standardize_series(values: np.ndarray) -> np.ndarray:
    """Clean non-finite values and standardise a 1-D series to zero mean/unit variance.

    Args:
        values: Raw numeric signal values.

    Returns:
        Standardised 1-D ``float64`` array (all zeros when constant or degenerate).
    """
    x = _as_clean_1d(values)
    return standardize_1d(x, zero_if_constant=True, eps=1e-12)


def fixed_length_sequence(values: np.ndarray, *, length: int) -> np.ndarray:
    """Coerce a series of length ``>= length`` to ``length`` samples preserving scaling.

    Long-range dependence is a *scaling* property, so resampling must not introduce
    low-pass interpolation attenuation or discard series tails.

    - ``n == length``: returned unchanged (after cleaning/standardisation).
    - ``n > length`` (downsampling): exact step-integral bin averaging across the full
      ``[0, n]`` span divided into ``length`` equal-width intervals. When ``n`` is an
      exact multiple of ``length``, this equals block-mean aggregation
      ``x.reshape(length, n // length).mean(axis=1)``.
    - ``n < length``: returns an empty ``float32`` array rather than manufacturing
      sub-sample detail via linear upsampling.

    The output is standardised (mean 0, unit variance).

    Args:
        values: Input 1-D signal values.
        length: Target sequence length (``>= 8``).

    Returns:
        Standardised ``float32`` array of length ``length``, or empty when ``n < length``.

    Raises:
        ValueError: If ``length < 8``.
    """
    target = int(length)
    if target < 8:
        raise ValueError("sequence_length must be >= 8")
    x = _as_clean_1d(values)
    n_in = int(x.size)
    if n_in == 0 or n_in < target:
        return np.asarray([], dtype=np.float32)
    if n_in > target:
        if n_in % target == 0:
            factor = n_in // target
            x = x.reshape(target, factor).mean(axis=1)
        else:
            csum = np.concatenate((np.zeros(1, dtype=float), np.cumsum(x, dtype=float)))
            edges = np.linspace(0.0, float(n_in), num=target + 1)
            k = np.floor(edges).astype(int)
            k_safe = np.minimum(k, n_in - 1)
            integrals = csum[k] + (edges - k) * x[k_safe]
            x = (integrals[1:] - integrals[:-1]) * (float(target) / float(n_in))
    return standardize_series(x).astype(np.float32)


def feature_vector(values: np.ndarray, *, max_lag: int = 16) -> np.ndarray:
    """Extract summary statistics, quantiles, ACF lags, block scaling, and spectral features.

    Args:
        values: Input 1-D signal array (must have at least 16 samples).
        max_lag: Maximum autocorrelation lag included in the feature vector.

    Returns:
        1-D ``float32`` feature array (empty when input length ``< 16``).
    """
    x = standardize_series(values)
    n = x.size
    if n < 16:
        return np.asarray([], dtype=np.float32)

    dx = np.diff(x)
    abs_x = np.abs(x)
    qs = np.quantile(x, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    base = [
        float(np.mean(abs_x)),
        float(np.std(abs_x)),
        float(np.mean(dx)) if dx.size else 0.0,
        float(np.std(dx)) if dx.size else 0.0,
        float(np.mean(np.abs(dx))) if dx.size else 0.0,
    ]
    feats: list[float] = [*base, *(float(q) for q in qs)]

    denom = float(np.dot(x, x))
    for lag in range(1, int(max_lag) + 1):
        if lag >= n or denom < 1e-12:
            feats.append(0.0)
        else:
            feats.append(float(np.dot(x[:-lag], x[lag:]) / denom))

    for block in (8, 16, 32, 64, 128):
        if n < block * 2:
            feats.extend([0.0, 0.0])
            continue
        trimmed = x[: n - (n % block)]
        blocks = trimmed.reshape(-1, block)
        means = np.mean(blocks, axis=1)
        variances = np.var(blocks, axis=1)
        feats.extend([float(np.var(means)), float(np.mean(variances))])

    spec = np.abs(np.fft.rfft(x)) ** 2
    n_spec = spec.size
    if n_spec > 4 and float(np.sum(spec)) > 1e-12:
        total = float(np.sum(spec))
        end0 = max(2, n_spec // 32)
        end1 = max(end0 + 1, n_spec // 16)
        end2 = max(end1 + 1, n_spec // 8)
        end3 = max(end2 + 1, n_spec // 4)
        bands = (
            spec[1:end0],
            spec[end0:end1],
            spec[end1:end2],
            spec[end2:end3],
        )
        feats.extend(float(np.sum(b) / total) if b.size else 0.0 for b in bands)
    else:
        feats.extend([0.0, 0.0, 0.0, 0.0])

    arr = np.asarray(feats, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def sklearn_available() -> bool:
    """Return ``True`` if ``scikit-learn`` can be imported in the active environment.

    Returns:
        Availability boolean.
    """
    try:
        import sklearn  # noqa: F401
    except ImportError:
        return False
    return True


def torch_available() -> bool:
    """Return ``True`` if ``torch`` can be imported in the active environment.

    Returns:
        Availability boolean.
    """
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _resolve_torch_device(device: Any = "auto") -> str:
    raw = "auto" if device is None else str(device).strip().lower()
    if raw == "auto":
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    if raw == "cpu":
        return "cpu"
    if raw == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise ValueError("device='cuda' requested but CUDA is not available")
        return "cuda"
    raise ValueError(f"unsupported torch device: {device!r} (expected 'auto', 'cpu', or 'cuda')")


def _batched_torch_predict(
    model: Any, x_cpu: Any, *, device: str, batch_size: int = 256
) -> np.ndarray:
    import torch

    n = int(x_cpu.shape[0])
    if n == 0:
        return np.empty(0, dtype=float)
    bs = max(1, int(batch_size))
    preds: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, n, bs):
            xb = x_cpu[start : start + bs].to(device)
            out = model(xb).detach().cpu().numpy().reshape(-1)
            preds.append(out)
    return np.asarray(np.concatenate(preds), dtype=float)


def _load_pickle(path: str | Path) -> Any:
    with Path(path).open("rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=32)
def _cached_pickle(path: str, mtime_ns: int) -> Any:
    del mtime_ns
    return _load_pickle(path)


@lru_cache(maxsize=8)
def _cached_torch_model(
    path: str, mtime_ns: int, device: str = "cpu"
) -> tuple[Any, int, dict[str, Any], dict[str, Any]]:
    """Load + build a torch model once per (path, mtime, device)."""
    import torch

    del mtime_ns  # cache-key only
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    seq_len = int(bundle["sequence_length"])
    arch_cfg = dict(bundle.get("architecture", {}))
    model = _build_torch_model(str(bundle["model_kind"]), seq_len, cfg=arch_cfg)
    model.load_state_dict(bundle["state_dict"])
    model.to(device)
    model.eval()
    training_summary = dict(bundle.get("training_summary", {}))
    return model, seq_len, arch_cfg, training_summary


def _write_pickle(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def _dependency_failure(
    record: SeriesRecord,
    spec: EstimatorSpec,
    *,
    version: str,
    package: str,
    extra: str,
    t0: float,
) -> EstimateResult:
    return EstimateResult(
        record_id=record.record_id,
        estimator_name=spec.name,
        point=None,
        runtime_seconds=time.perf_counter() - t0,
        valid=False,
        failure_reason=f"missing_optional_dependency:{package}:install lrdbench[{extra}]",
        estimator_version=version,
    )


def _validate_dd_input(
    record: SeriesRecord,
    *,
    estimator_name: str,
    version: str,
    min_length: int,
    empty_reason: str,
    short_reason: str,
    t0: float,
) -> EstimateResult | None:
    raw = np.asarray(record.values, dtype=float).reshape(-1)
    if raw.size == 0:
        reason = empty_reason
    elif not np.all(np.isfinite(raw)):
        reason = "nonfinite_input_series"
    elif raw.size < min_length:
        reason = short_reason
    elif float(np.std(raw)) < 1e-12:
        reason = "constant_input_series"
    else:
        return None
    return EstimateResult(
        record_id=record.record_id,
        estimator_name=estimator_name,
        point=None,
        runtime_seconds=time.perf_counter() - t0,
        valid=False,
        failure_reason=reason,
        estimator_version=version,
    )


class _SklearnEstimator(BaseEstimator):
    VERSION = "0.2.0"
    MODEL_KIND = ""

    def __init__(self, spec: EstimatorSpec) -> None:
        self._spec = spec

    @property
    def spec(self) -> EstimatorSpec:
        return self._spec

    def fit(self, record: SeriesRecord) -> EstimateResult:
        t0 = time.perf_counter()
        if not sklearn_available():
            return _dependency_failure(
                record, self._spec, version=self.VERSION, package="scikit-learn", extra="ml", t0=t0
            )
        params = dict(self._spec.parameter_schema)
        model_path = params.get("_trained_model_path") or params.get("model_path")
        if not model_path:
            return EstimateResult(
                record_id=record.record_id,
                estimator_name=self._spec.name,
                point=None,
                runtime_seconds=time.perf_counter() - t0,
                valid=False,
                failure_reason="missing_trained_model_path",
                estimator_version=self.VERSION,
            )
        try:
            guard = _validate_dd_input(
                record,
                estimator_name=self._spec.name,
                version=self.VERSION,
                min_length=16,
                empty_reason="insufficient_signal_for_data_driven_features",
                short_reason="insufficient_signal_for_data_driven_features",
                t0=t0,
            )
            if guard is not None:
                return guard
            x = feature_vector(record.values, max_lag=int(params.get("max_lag", 16)))
            if x.size == 0:
                return EstimateResult(
                    record_id=record.record_id,
                    estimator_name=self._spec.name,
                    point=None,
                    runtime_seconds=time.perf_counter() - t0,
                    valid=False,
                    failure_reason="insufficient_signal_for_data_driven_features",
                    estimator_version=self.VERSION,
                )
            mtime_ns = Path(str(model_path)).stat().st_mtime_ns
            bundle = _cached_pickle(str(model_path), mtime_ns)
            trained_max_lag = bundle.get("max_lag")
            requested_max_lag = int(params.get("max_lag", 16))
            if trained_max_lag is not None and int(trained_max_lag) != requested_max_lag:
                return EstimateResult(
                    record_id=record.record_id,
                    estimator_name=self._spec.name,
                    point=None,
                    runtime_seconds=time.perf_counter() - t0,
                    valid=False,
                    failure_reason=f"max_lag_mismatch:trained={trained_max_lag}:requested={requested_max_lag}",
                    estimator_version=self.VERSION,
                )
            model = bundle["model"]
            training_summary = dict(bundle.get("training_summary", {}))
            target_min = float(training_summary.get("target_min", 0.0))
            target_max = float(training_summary.get("target_max", 1.0))
            raw = float(np.asarray(model.predict(x.reshape(1, -1))).reshape(-1)[0])
            if not np.isfinite(raw):
                return EstimateResult(
                    record_id=record.record_id,
                    estimator_name=self._spec.name,
                    point=None,
                    runtime_seconds=time.perf_counter() - t0,
                    valid=False,
                    failure_reason="non_finite_prediction",
                    estimator_version=self.VERSION,
                )
            point = float(np.clip(raw, target_min, target_max))
            return EstimateResult(
                record_id=record.record_id,
                estimator_name=self._spec.name,
                point=point,
                runtime_seconds=time.perf_counter() - t0,
                valid=True,
                diagnostics={
                    "model_kind": self.MODEL_KIND,
                    "model_path": str(model_path),
                    "feature_version": "0.2.0",
                    "raw_point": raw,
                    "point_clipped": abs(point - raw) > 1e-12,
                    "training_summary": training_summary,
                },
                estimator_version=self.VERSION,
            )
        except Exception as exc:  # noqa: BLE001
            return EstimateResult(
                record_id=record.record_id,
                estimator_name=self._spec.name,
                point=None,
                runtime_seconds=time.perf_counter() - t0,
                valid=False,
                failure_reason=f"exception:{type(exc).__name__}:{exc}",
                estimator_version=self.VERSION,
            )

    def fit_batch(self, records: Sequence[SeriesRecord]) -> list[EstimateResult]:
        if not records:
            return []
        t0 = time.perf_counter()
        if not sklearn_available():
            return [
                _dependency_failure(
                    record, self._spec, version=self.VERSION, package="scikit-learn", extra="ml", t0=t0
                )
                for record in records
            ]
        params = dict(self._spec.parameter_schema)
        model_path = params.get("_trained_model_path") or params.get("model_path")
        if not model_path:
            dt = time.perf_counter() - t0
            return [
                EstimateResult(
                    record_id=record.record_id,
                    estimator_name=self._spec.name,
                    point=None,
                    runtime_seconds=dt,
                    valid=False,
                    failure_reason="missing_trained_model_path",
                    estimator_version=self.VERSION,
                )
                for record in records
            ]
        try:
            requested_max_lag = int(params.get("max_lag", 16))
            mtime_ns = Path(str(model_path)).stat().st_mtime_ns
            bundle = _cached_pickle(str(model_path), mtime_ns)
            trained_max_lag = bundle.get("max_lag")
            if trained_max_lag is not None and int(trained_max_lag) != requested_max_lag:
                dt = time.perf_counter() - t0
                reason = f"max_lag_mismatch:trained={trained_max_lag}:requested={requested_max_lag}"
                return [
                    EstimateResult(
                        record_id=record.record_id,
                        estimator_name=self._spec.name,
                        point=None,
                        runtime_seconds=dt,
                        valid=False,
                        failure_reason=reason,
                        estimator_version=self.VERSION,
                    )
                    for record in records
                ]
            model = bundle["model"]
            training_summary = dict(bundle.get("training_summary", {}))
            target_min = float(training_summary.get("target_min", 0.0))
            target_max = float(training_summary.get("target_max", 1.0))

            results: list[EstimateResult | None] = [None] * len(records)
            valid_indices: list[int] = []
            valid_rows: list[np.ndarray] = []
            for idx, record in enumerate(records):
                guard = _validate_dd_input(
                    record,
                    estimator_name=self._spec.name,
                    version=self.VERSION,
                    min_length=16,
                    empty_reason="insufficient_signal_for_data_driven_features",
                    short_reason="insufficient_signal_for_data_driven_features",
                    t0=t0,
                )
                if guard is not None:
                    results[idx] = guard
                    continue
                feats = feature_vector(record.values, max_lag=requested_max_lag)
                if feats.size == 0:
                    results[idx] = EstimateResult(
                        record_id=record.record_id,
                        estimator_name=self._spec.name,
                        point=None,
                        runtime_seconds=time.perf_counter() - t0,
                        valid=False,
                        failure_reason="insufficient_signal_for_data_driven_features",
                        estimator_version=self.VERSION,
                    )
                    continue
                valid_indices.append(idx)
                valid_rows.append(feats)

            if valid_rows:
                preds = np.asarray(model.predict(np.vstack(valid_rows)), dtype=float).reshape(-1)
                dt_batch = (time.perf_counter() - t0) / max(1, len(valid_indices))
                for pos, raw_val in zip(valid_indices, preds.tolist(), strict=True):
                    record = records[pos]
                    raw = float(raw_val)
                    if not np.isfinite(raw):
                        results[pos] = EstimateResult(
                            record_id=record.record_id,
                            estimator_name=self._spec.name,
                            point=None,
                            runtime_seconds=dt_batch,
                            valid=False,
                            failure_reason="non_finite_prediction",
                            estimator_version=self.VERSION,
                        )
                    else:
                        point = float(np.clip(raw, target_min, target_max))
                        results[pos] = EstimateResult(
                            record_id=record.record_id,
                            estimator_name=self._spec.name,
                            point=point,
                            runtime_seconds=dt_batch,
                            valid=True,
                            diagnostics={
                                "model_kind": self.MODEL_KIND,
                                "model_path": str(model_path),
                                "feature_version": "0.2.0",
                                "raw_point": raw,
                                "point_clipped": abs(point - raw) > 1e-12,
                                "training_summary": training_summary,
                            },
                            estimator_version=self.VERSION,
                        )
            return [res for res in results if res is not None]
        except Exception as exc:  # noqa: BLE001
            dt = time.perf_counter() - t0
            return [
                EstimateResult(
                    record_id=record.record_id,
                    estimator_name=self._spec.name,
                    point=None,
                    runtime_seconds=dt,
                    valid=False,
                    failure_reason=f"exception:{type(exc).__name__}:{exc}",
                    estimator_version=self.VERSION,
                )
                for record in records
            ]


class MLRandomForestEstimator(_SklearnEstimator):
    """Random-forest regressor operating on extracted time-series scaling features."""

    MODEL_KIND = "random_forest_regressor"


class MLSVREstimator(_SklearnEstimator):
    """Standardised support-vector regressor operating on extracted scaling features."""

    MODEL_KIND = "support_vector_regressor"


class _TorchSequenceEstimator(BaseEstimator):
    VERSION = "0.2.0"
    MODEL_KIND = ""

    def __init__(self, spec: EstimatorSpec) -> None:
        self._spec = spec

    @property
    def spec(self) -> EstimatorSpec:
        return self._spec

    def fit(self, record: SeriesRecord) -> EstimateResult:
        t0 = time.perf_counter()
        if not torch_available():
            return _dependency_failure(
                record, self._spec, version=self.VERSION, package="torch", extra="nn", t0=t0
            )
        import torch

        params = dict(self._spec.parameter_schema)
        model_path = params.get("_trained_model_path") or params.get("model_path")
        if not model_path:
            return EstimateResult(
                record_id=record.record_id,
                estimator_name=self._spec.name,
                point=None,
                runtime_seconds=time.perf_counter() - t0,
                valid=False,
                failure_reason="missing_trained_model_path",
                estimator_version=self.VERSION,
            )
        try:
            device = _resolve_torch_device(params.get("device", "auto"))
            mtime_ns = Path(str(model_path)).stat().st_mtime_ns
            model, seq_len, arch_cfg, training_summary = _cached_torch_model(
                str(model_path), mtime_ns, device
            )
            raw_vals = np.asarray(record.values, dtype=float).reshape(-1)
            guard = _validate_dd_input(
                record,
                estimator_name=self._spec.name,
                version=self.VERSION,
                min_length=seq_len,
                empty_reason="insufficient_signal_for_data_driven_sequence",
                short_reason=f"series_shorter_than_sequence_length:n={raw_vals.size}<{seq_len}",
                t0=t0,
            )
            if guard is not None:
                return guard
            x = fixed_length_sequence(raw_vals, length=seq_len)
            if x.size == 0:
                return EstimateResult(
                    record_id=record.record_id,
                    estimator_name=self._spec.name,
                    point=None,
                    runtime_seconds=time.perf_counter() - t0,
                    valid=False,
                    failure_reason="insufficient_signal_for_data_driven_sequence",
                    estimator_version=self.VERSION,
                )
            target_min = float(training_summary.get("target_min", 0.0))
            target_max = float(training_summary.get("target_max", 1.0))
            with torch.no_grad():
                xt = torch.as_tensor(x.reshape(1, 1, -1), dtype=torch.float32, device=device)
                pred = float(model(xt).reshape(-1)[0].item())
            if not np.isfinite(pred):
                return EstimateResult(
                    record_id=record.record_id,
                    estimator_name=self._spec.name,
                    point=None,
                    runtime_seconds=time.perf_counter() - t0,
                    valid=False,
                    failure_reason="non_finite_prediction",
                    estimator_version=self.VERSION,
                )
            point = float(np.clip(pred, target_min, target_max))
            return EstimateResult(
                record_id=record.record_id,
                estimator_name=self._spec.name,
                point=point,
                runtime_seconds=time.perf_counter() - t0,
                valid=True,
                diagnostics={
                    "model_kind": self.MODEL_KIND,
                    "model_path": str(model_path),
                    "sequence_length": seq_len,
                    "device": device,
                    "raw_point": pred,
                    "point_clipped": abs(point - pred) > 1e-12,
                    "architecture": arch_cfg,
                    "training_summary": training_summary,
                },
                estimator_version=self.VERSION,
            )
        except Exception as exc:  # noqa: BLE001
            return EstimateResult(
                record_id=record.record_id,
                estimator_name=self._spec.name,
                point=None,
                runtime_seconds=time.perf_counter() - t0,
                valid=False,
                failure_reason=f"exception:{type(exc).__name__}:{exc}",
                estimator_version=self.VERSION,
            )

    def fit_batch(self, records: Sequence[SeriesRecord]) -> list[EstimateResult]:
        if not records:
            return []
        t0 = time.perf_counter()
        if not torch_available():
            return [
                _dependency_failure(
                    record, self._spec, version=self.VERSION, package="torch", extra="nn", t0=t0
                )
                for record in records
            ]
        import torch

        params = dict(self._spec.parameter_schema)
        model_path = params.get("_trained_model_path") or params.get("model_path")
        if not model_path:
            dt = time.perf_counter() - t0
            return [
                EstimateResult(
                    record_id=record.record_id,
                    estimator_name=self._spec.name,
                    point=None,
                    runtime_seconds=dt,
                    valid=False,
                    failure_reason="missing_trained_model_path",
                    estimator_version=self.VERSION,
                )
                for record in records
            ]
        try:
            device = _resolve_torch_device(params.get("device", "auto"))
            mtime_ns = Path(str(model_path)).stat().st_mtime_ns
            model, seq_len, arch_cfg, training_summary = _cached_torch_model(
                str(model_path), mtime_ns, device
            )
            target_min = float(training_summary.get("target_min", 0.0))
            target_max = float(training_summary.get("target_max", 1.0))
            batch_size = int(params.get("inference_batch_size", 256))

            results: list[EstimateResult | None] = [None] * len(records)
            valid_indices: list[int] = []
            valid_seqs: list[np.ndarray] = []
            for idx, record in enumerate(records):
                raw_vals = np.asarray(record.values, dtype=float).reshape(-1)
                guard = _validate_dd_input(
                    record,
                    estimator_name=self._spec.name,
                    version=self.VERSION,
                    min_length=seq_len,
                    empty_reason="insufficient_signal_for_data_driven_sequence",
                    short_reason=f"series_shorter_than_sequence_length:n={raw_vals.size}<{seq_len}",
                    t0=t0,
                )
                if guard is not None:
                    results[idx] = guard
                    continue
                seq = fixed_length_sequence(raw_vals, length=seq_len)
                if seq.size == 0:
                    results[idx] = EstimateResult(
                        record_id=record.record_id,
                        estimator_name=self._spec.name,
                        point=None,
                        runtime_seconds=time.perf_counter() - t0,
                        valid=False,
                        failure_reason="insufficient_signal_for_data_driven_sequence",
                        estimator_version=self.VERSION,
                    )
                    continue
                valid_indices.append(idx)
                valid_seqs.append(seq)

            if valid_seqs:
                x_cpu = torch.as_tensor(np.asarray(valid_seqs, dtype=np.float32)[:, None, :])
                preds = _batched_torch_predict(model, x_cpu, device=device, batch_size=batch_size)
                dt_batch = (time.perf_counter() - t0) / max(1, len(valid_indices))
                for pos, raw_val in zip(valid_indices, preds.tolist(), strict=True):
                    record = records[pos]
                    pred = float(raw_val)
                    if not np.isfinite(pred):
                        results[pos] = EstimateResult(
                            record_id=record.record_id,
                            estimator_name=self._spec.name,
                            point=None,
                            runtime_seconds=dt_batch,
                            valid=False,
                            failure_reason="non_finite_prediction",
                            estimator_version=self.VERSION,
                        )
                    else:
                        point = float(np.clip(pred, target_min, target_max))
                        results[pos] = EstimateResult(
                            record_id=record.record_id,
                            estimator_name=self._spec.name,
                            point=point,
                            runtime_seconds=dt_batch,
                            valid=True,
                            diagnostics={
                                "model_kind": self.MODEL_KIND,
                                "model_path": str(model_path),
                                "sequence_length": seq_len,
                                "device": device,
                                "raw_point": pred,
                                "point_clipped": abs(point - pred) > 1e-12,
                                "architecture": arch_cfg,
                                "training_summary": training_summary,
                            },
                            estimator_version=self.VERSION,
                        )
            return [res for res in results if res is not None]
        except Exception as exc:  # noqa: BLE001
            dt = time.perf_counter() - t0
            return [
                EstimateResult(
                    record_id=record.record_id,
                    estimator_name=self._spec.name,
                    point=None,
                    runtime_seconds=dt,
                    valid=False,
                    failure_reason=f"exception:{type(exc).__name__}:{exc}",
                    estimator_version=self.VERSION,
                )
                for record in records
            ]


class MLCNNEstimator(_TorchSequenceEstimator):
    """1-D convolutional neural regressor trained on fixed-length standardised series."""

    MODEL_KIND = "cnn_1d"


class MLLSTMEstimator(_TorchSequenceEstimator):
    """LSTM sequence regressor trained on fixed-length standardised series."""

    MODEL_KIND = "lstm"


def _build_torch_model(
    kind: str, sequence_length: int, *, cfg: Mapping[str, Any] | None = None
) -> Any:
    from torch import nn

    _cfg = dict(cfg) if cfg else {}

    if kind == "cnn_1d":
        c1 = int(_cfg.get("conv1_channels", 16))
        c2 = int(_cfg.get("conv2_channels", 32))
        dropout = float(_cfg.get("dropout", 0.2))

        class CNNRegressor(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.net = nn.Sequential(
                    nn.Conv1d(1, c1, kernel_size=7, padding=3),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.AvgPool1d(2),
                    nn.Conv1d(c1, c2, kernel_size=5, padding=2),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.AdaptiveAvgPool1d(8),
                    nn.Flatten(),
                    nn.Linear(c2 * 8, 32),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(32, 1),
                )

            def forward(self, x: Any) -> Any:
                return self.net(x)

        return CNNRegressor()

    if kind == "lstm":
        hidden_size = int(_cfg.get("hidden_size", 32))
        num_layers = int(_cfg.get("num_layers", 1))
        if "dropout" in _cfg and _cfg["dropout"] is not None:
            dropout = float(_cfg["dropout"])
        else:
            dropout = 0.2 if num_layers > 1 else 0.0

        class LSTMRegressor(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size=1,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    batch_first=True,
                    dropout=dropout if num_layers > 1 else 0.0,
                )
                self.pool_dropout = nn.Dropout(dropout)
                self.head = nn.Sequential(
                    nn.Linear(hidden_size, hidden_size),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_size, 1),
                )

            def forward(self, x: Any) -> Any:
                xt = x.transpose(1, 2)
                out, _ = self.lstm(xt)
                pooled = self.pool_dropout(out.mean(dim=1))
                return self.head(pooled)

        return LSTMRegressor()

    raise ValueError(f"unknown torch model kind: {kind!r} for length {sequence_length}")


def train_sklearn_model(
    estimator_name: str,
    records: Sequence[SeriesRecord],
    *,
    params: Mapping[str, Any],
    artefact_path: Path,
    target_estimand: str = "hurst_scaling_proxy",
) -> Mapping[str, Any]:
    """Train and persist a Random Forest or SVR regressor artefact from synthetic records.

    Reuses extracted feature matrices cached via :func:`training_feature_cache` when
    called inside an active training context.

    Args:
        estimator_name: Base estimator name (``'MLRandomForest'`` or ``'MLSVR'``).
        records: Training :class:`SeriesRecord` sequence carrying ground truths.
        params: Model hyperparameters and training split settings.
        artefact_path: Destination pickle path for model weights and summary metadata.
        target_estimand: Ground-truth estimand extracted from training records.

    Returns:
        Dictionary summarising record counts, MAE, and observed target bounds.

    Raises:
        ImportError: If ``scikit-learn`` is not installed.
        ValueError: If fewer than two valid training records remain or estimator is unknown.
    """
    if not sklearn_available():
        raise ImportError("scikit-learn is required for RF/SVR data-driven baselines")
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR

    max_lag = int(params.get("max_lag", 16))
    cache = _TRAINING_DATA_CACHE.get()
    cache_key = ("sklearn", id(records), len(records), target_estimand, max_lag)
    cached = cache.get(cache_key) if cache is not None else None
    if cached is not None:
        xmat, yarr = cached
    else:
        rows: list[np.ndarray] = []
        y: list[float] = []
        for rec in records:
            truth = truth_for(rec, target_estimand)
            if truth is None or truth.target_value is None or not np.isfinite(truth.target_value):
                continue
            raw_vals = np.asarray(rec.values, dtype=float).reshape(-1)
            if (
                raw_vals.size == 0
                or not np.all(np.isfinite(raw_vals))
                or float(np.std(raw_vals)) < 1e-12
            ):
                continue
            feats = feature_vector(raw_vals, max_lag=max_lag)
            if feats.size == 0:
                continue
            rows.append(feats)
            y.append(float(truth.target_value))
        if len(rows) < 2:
            raise ValueError("data-driven training requires at least two valid training records")
        xmat = np.vstack(rows)
        yarr = np.asarray(y, dtype=float)
        if cache is not None:
            cache[cache_key] = (xmat, yarr)
    rng = np.random.default_rng(int(params.get("random_state", 0)))
    order = rng.permutation(yarr.size)
    validation_fraction = float(params.get("_validation_fraction", 0.0))
    n_val = int(round(yarr.size * validation_fraction))
    n_val = min(max(0, n_val), yarr.size - 1)
    val_idx = order[:n_val]
    train_idx = order[n_val:]
    if estimator_name == "MLRandomForest":
        model = RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 100)),
            max_depth=int(params["max_depth"]) if params.get("max_depth") is not None else None,
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            random_state=int(params.get("random_state", 0)),
            n_jobs=int(params.get("n_jobs", 1)),
        )
    elif estimator_name == "MLSVR":
        model = make_pipeline(
            StandardScaler(),
            SVR(
                C=float(params.get("C", 10.0)),
                epsilon=float(params.get("epsilon", 0.03)),
                kernel=str(params.get("kernel", "rbf")),
                gamma=params.get("gamma", "scale"),
            ),
        )
    else:
        raise ValueError(f"unsupported sklearn data-driven estimator: {estimator_name!r}")
    model.fit(xmat[train_idx], yarr[train_idx])
    pred = np.asarray(model.predict(xmat[train_idx]), dtype=float)
    summary = {
        "n_training_records": int(len(yarr)),
        "n_fit_records": int(train_idx.size),
        "n_validation_records": int(val_idx.size),
        "train_mae": float(np.mean(np.abs(pred - yarr[train_idx]))),
        "target_min": float(np.min(yarr)),
        "target_max": float(np.max(yarr)),
    }
    if val_idx.size:
        val_pred = np.asarray(model.predict(xmat[val_idx]), dtype=float)
        summary["validation_mae"] = float(np.mean(np.abs(val_pred - yarr[val_idx])))
    _write_pickle(
        artefact_path,
        {
            "model": model,
            "training_summary": summary,
            "max_lag": int(max_lag),
        },
    )
    return summary


def train_torch_model(
    estimator_name: str,
    records: Sequence[SeriesRecord],
    *,
    params: Mapping[str, Any],
    artefact_path: Path,
    target_estimand: str = "hurst_scaling_proxy",
) -> Mapping[str, Any]:
    """Train a 1-D CNN or LSTM sequence regressor on CPU or CUDA and save CPU weights.

    Forks PyTorch CPU/CUDA RNG state around model initialisation, ``DataLoader``
    shuffling, and epochs so training never perturbs external RNG streams while
    remaining reproducible per ``random_state``.

    Args:
        estimator_name: Base estimator name (``'MLCNN'`` or ``'MLLSTM'``).
        records: Training :class:`SeriesRecord` sequence carrying ground truths.
        params: Architecture, optimiser, sequence length, and ``device`` parameters.
        artefact_path: Destination PyTorch checkpoint path (CPU ``state_dict``).
        target_estimand: Ground-truth estimand extracted from training records.

    Returns:
        Dictionary summarising record counts, epochs, ``device``, MAE, and target bounds.

    Raises:
        ImportError: If ``torch`` is not installed.
        ValueError: If ``sequence_length < 8``, fewer than two valid training records
            remain, or ``device`` is invalid/unavailable.
    """
    if not torch_available():
        raise ImportError("torch is required for CNN/LSTM data-driven baselines")
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    sequence_length = int(params.get("sequence_length", 256))
    if sequence_length < 8:
        raise ValueError(f"sequence_length must be >= 8, got {sequence_length}")
    seed = int(params.get("random_state", 0))
    device = _resolve_torch_device(params.get("device", "auto"))
    batch_size = int(params.get("batch_size", 16))
    eval_batch_size = int(params.get("eval_batch_size", max(64, batch_size)))
    cache = _TRAINING_DATA_CACHE.get()
    cache_key = ("torch", id(records), len(records), target_estimand, sequence_length)
    cached = cache.get(cache_key) if cache is not None else None
    if cached is not None:
        xs_arr, ys_arr = cached
    else:
        xs: list[np.ndarray] = []
        ys: list[float] = []
        for rec in records:
            truth = truth_for(rec, target_estimand)
            if truth is None or truth.target_value is None or not np.isfinite(truth.target_value):
                continue
            raw_vals = np.asarray(rec.values, dtype=float).reshape(-1)
            if (
                raw_vals.size < sequence_length
                or not np.all(np.isfinite(raw_vals))
                or float(np.std(raw_vals)) < 1e-12
            ):
                continue
            try:
                seq = fixed_length_sequence(raw_vals, length=sequence_length)
            except Exception:
                continue
            if seq.size == 0:
                continue
            xs.append(seq)
            ys.append(float(truth.target_value))
        if len(xs) < 2:
            raise ValueError("data-driven training requires at least two valid training records")
        xs_arr = np.asarray(xs, dtype=np.float32)[:, None, :]
        ys_arr = np.asarray(ys, dtype=np.float32)[:, None]
        if cache is not None:
            cache[cache_key] = (xs_arr, ys_arr)

    x = torch.as_tensor(xs_arr, dtype=torch.float32)
    y = torch.as_tensor(ys_arr, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ys_arr))
    validation_fraction = float(params.get("_validation_fraction", 0.0))
    n_val = int(round(len(ys_arr) * validation_fraction))
    n_val = min(max(0, n_val), len(ys_arr) - 1)
    val_idx = order[:n_val]
    train_idx = order[n_val:]
    kind = "cnn_1d" if estimator_name == "MLCNN" else "lstm"
    arch_cfg = {
        k: params[k]
        for k in ("conv1_channels", "conv2_channels", "hidden_size", "num_layers", "dropout")
        if k in params
    }
    cuda_devices = [torch.cuda.current_device()] if device == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = _build_torch_model(kind, sequence_length, cfg=arch_cfg).to(device)
        opt = torch.optim.Adam(
            model.parameters(),
            lr=float(params.get("learning_rate", 0.001)),
            weight_decay=float(params.get("weight_decay", 1e-4)),
        )
        loss_fn = nn.MSELoss()
        loader_gen = torch.Generator(device="cpu").manual_seed(seed)
        loader = DataLoader(
            TensorDataset(x[train_idx], y[train_idx]),
            batch_size=batch_size,
            shuffle=True,
            generator=loader_gen,
        )
        epochs = int(params.get("epochs", 8))
        model.train()
        for _ in range(max(1, epochs)):
            for xb, yb in loader:
                xb_dev = xb.to(device)
                yb_dev = yb.to(device)
                opt.zero_grad()
                loss = loss_fn(model(xb_dev), yb_dev)
                loss.backward()
                opt.step()
    pred = _batched_torch_predict(model, x[train_idx], device=device, batch_size=eval_batch_size)
    y_np = y.numpy().reshape(-1)
    summary = {
        "n_training_records": int(y_np.size),
        "n_fit_records": int(train_idx.size),
        "n_validation_records": int(val_idx.size),
        "train_mae": float(np.mean(np.abs(pred - y_np[train_idx]))),
        "target_min": float(np.min(y_np)),
        "target_max": float(np.max(y_np)),
        "epochs": int(max(1, epochs)),
        "device": device,
    }
    if val_idx.size:
        val_pred = _batched_torch_predict(model, x[val_idx], device=device, batch_size=eval_batch_size)
        summary["validation_mae"] = float(np.mean(np.abs(val_pred - y_np[val_idx])))
    artefact_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(
        {
            "model_kind": kind,
            "sequence_length": sequence_length,
            "architecture": arch_cfg,
            "state_dict": cpu_state_dict,
            "training_summary": summary,
        },
        str(artefact_path),
    )
    return summary
