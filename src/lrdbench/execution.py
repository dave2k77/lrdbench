"""Phase 5: parallel estimator fits and optional on-disk portable JSON estimate cache.

Cache files are RFC-8259 JSON serialisations of :class:`EstimateResult` (no pickle
code execution on read), keyed by input digest, estimator parameters, model SHA-256,
and estimator implementation version.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import multiprocessing
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from lrdbench.interfaces import BaseEstimator
from lrdbench.registries import EstimatorRegistry
from lrdbench.schema import EstimateResult, EstimatorSpec, SeriesRecord

# Shared fitting/uncertainty behaviour changes invalidate estimates even when
# the estimator's point-statistic implementation version has not changed.
ESTIMATE_CACHE_VERSION = "4"

_PATH_PARAM_KEYS = frozenset({"model_path", "_trained_model_path", "_ml_training_summary_path"})


def collect_fit_jobs(
    records: Sequence[SeriesRecord],
    estimator_specs: Sequence[EstimatorSpec],
) -> list[tuple[int, SeriesRecord, EstimatorSpec]]:
    """Build the ordered ``(slot, record, estimator_spec)`` Cartesian fit job list.

    Args:
        records: Materialised time-series records.
        estimator_specs: Selected estimator specifications.

    Returns:
        List of ``(slot_index, record, estimator_spec)`` tuples.
    """
    jobs: list[tuple[int, SeriesRecord, EstimatorSpec]] = []
    k = 0
    for rec in records:
        for espec in estimator_specs:
            jobs.append((k, rec, espec))
            k += 1
    return jobs


def _array_sha256(arr: np.ndarray) -> str:
    # Normalize IEEE-754 negative zero (-0.0) to +0.0 before hashing raw float64 bytes
    # so mathematically identical arrays yield identical cross-platform cache keys.
    contiguous = np.ascontiguousarray(arr, dtype=np.float64)
    if np.any(contiguous == 0.0):
        contiguous = np.where(contiguous == 0.0, 0.0, contiguous)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


@lru_cache(maxsize=64)
def _cached_file_sha256(resolved_path: str, mtime_ns: int, size: int) -> str:
    del mtime_ns, size
    h = hashlib.sha256()
    with Path(resolved_path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _model_file_signature(parameter_schema: Mapping[str, Any]) -> str:
    raw_path = parameter_schema.get("_trained_model_path") or parameter_schema.get("model_path")
    if not raw_path:
        return ""
    p = Path(str(raw_path))
    try:
        resolved = p.resolve()
        st = resolved.stat()
    except OSError:
        return f"missing:{p.name}"
    return f"sha256:{_cached_file_sha256(str(resolved), st.st_mtime_ns, st.st_size)}"


def estimate_cache_key(
    record: SeriesRecord, espec: EstimatorSpec, *, impl_version: str = ""
) -> str:
    """Compute a deterministic portable SHA-1 key for a single ``(record, estimator)`` fit.

    Strips local host directory prefixes from trained-model path parameters and
    replaces them with content SHA-256 signatures so cache directories can be
    shared across workstations and Colab GPUs.

    Args:
        record: Input series record (values, optional time axis, seed, sampling rate).
        espec: Estimator specification including target estimand and CI settings.
        impl_version: Implementation ``VERSION`` string of the estimator class.

    Returns:
        Hexadecimal SHA-1 cache key string.
    """
    vh = _array_sha256(np.asarray(record.values, dtype=float))
    th = _array_sha256(np.asarray(record.time_axis, dtype=float)) if record.time_axis is not None else ""
    sr = repr(record.sampling_rate)
    ev = str(espec.version or "")
    normalized_params = {
        k: (Path(str(v)).name if (k in _PATH_PARAM_KEYS and v) else v)
        for k, v in espec.parameter_schema.items()
    }
    ps = json.dumps(normalized_params, sort_keys=True, default=str)
    model_sig = _model_file_signature(espec.parameter_schema)
    # ``target_estimand``, ``supports_ci``, and ``impl_version`` are part of the key
    # because the estimator's output depends on all three.
    seed = record.provenance.seed if record.provenance is not None else None
    raw = (
        f"{ESTIMATE_CACHE_VERSION}|{record.record_id}|{espec.name}|{espec.target_estimand}|"
        f"{int(espec.supports_ci)}|{ev}|{impl_version}|{ps}|{vh}|{seed}|{sr}|{th}|{model_sig}"
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _cache_file(
    cache_root: Path, record: SeriesRecord, espec: EstimatorSpec, *, impl_version: str = ""
) -> Path:
    return (
        cache_root / f"estimate_{estimate_cache_key(record, espec, impl_version=impl_version)}.json"
    )


def _to_json_safe(value: Any) -> Any:
    # Encode non-finite floats and non-JSON containers with explicit type tags so
    # json.dumps(..., allow_nan=False) always emits portable RFC-8259 JSON.
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isnan(fval):
            return {"__lrdbench_nonfinite__": "nan"}
        if math.isinf(fval):
            return {"__lrdbench_nonfinite__": "inf" if fval > 0 else "-inf"}
        return 0.0 if fval == 0.0 else fval
    if isinstance(value, np.ndarray):
        return {"__lrdbench_type__": "ndarray", "items": [_to_json_safe(x) for x in value.tolist()]}
    if isinstance(value, tuple):
        return {"__lrdbench_type__": "tuple", "items": [_to_json_safe(x) for x in value]}
    if isinstance(value, list):
        return [_to_json_safe(x) for x in value]
    if isinstance(value, Mapping):
        if all(isinstance(k, str) for k in value) and not (
            "__lrdbench_nonfinite__" in value or "__lrdbench_type__" in value
        ):
            return {str(k): _to_json_safe(v) for k, v in value.items()}
        return {
            "__lrdbench_type__": "dict_items",
            "items": [[_to_json_safe(k), _to_json_safe(v)] for k, v in value.items()],
        }
    return str(value)


def _from_json_safe(value: Any) -> Any:
    if isinstance(value, list):
        return [_from_json_safe(x) for x in value]
    if isinstance(value, dict):
        nf = value.get("__lrdbench_nonfinite__")
        if nf == "nan":
            return float("nan")
        if nf == "inf":
            return float("inf")
        if nf == "-inf":
            return float("-inf")
        kind = value.get("__lrdbench_type__")
        if kind == "tuple":
            return tuple(_from_json_safe(x) for x in value.get("items", ()))
        if kind == "ndarray":
            return np.asarray([_from_json_safe(x) for x in value.get("items", ())])
        if kind == "dict_items":
            return {_from_json_safe(k): _from_json_safe(v) for k, v in value.get("items", ())}
        return {k: _from_json_safe(v) for k, v in value.items()}
    return value


def _try_load_estimate_cache(
    path: Path, *, record_id: str, estimator_name: str
) -> EstimateResult | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    if raw.get("cache_version") != ESTIMATE_CACHE_VERSION:
        return None
    if raw.get("record_id") != record_id or raw.get("estimator_name") != estimator_name:
        return None
    try:
        point_raw = _from_json_safe(raw.get("point"))
        ci_low_raw = _from_json_safe(raw.get("ci_low"))
        ci_high_raw = _from_json_safe(raw.get("ci_high"))
        stderr_raw = _from_json_safe(raw.get("stderr"))
        rt_raw = _from_json_safe(raw.get("runtime_seconds"))
        prt_raw = _from_json_safe(raw.get("point_runtime_seconds"))
        diag_raw = _from_json_safe(raw.get("diagnostics") or {})
        warn_raw = raw.get("warnings") or ()
        cis_raw = _from_json_safe(raw.get("bootstrap_cis") or ())
        return EstimateResult(
            record_id=str(raw["record_id"]),
            estimator_name=str(raw["estimator_name"]),
            point=None if point_raw is None else float(point_raw),
            ci_low=None if ci_low_raw is None else float(ci_low_raw),
            ci_high=None if ci_high_raw is None else float(ci_high_raw),
            stderr=None if stderr_raw is None else float(stderr_raw),
            diagnostics=dict(diag_raw) if isinstance(diag_raw, Mapping) else {},
            runtime_seconds=None if rt_raw is None else float(rt_raw),
            valid=bool(raw.get("valid", True)),
            warnings=tuple(str(w) for w in warn_raw),
            failure_reason=raw.get("failure_reason"),
            estimator_version=raw.get("estimator_version"),
            bootstrap_cis=tuple(
                (float(a), float(lo), float(hi)) for a, lo, hi in cis_raw
            ),
            point_runtime_seconds=None if prt_raw is None else float(prt_raw),
        )
    except (TypeError, ValueError, KeyError):
        return None


def _write_estimate_cache(path: Path, est: EstimateResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cache_version": ESTIMATE_CACHE_VERSION,
        "record_id": est.record_id,
        "estimator_name": est.estimator_name,
        "point": _to_json_safe(est.point),
        "ci_low": _to_json_safe(est.ci_low),
        "ci_high": _to_json_safe(est.ci_high),
        "stderr": _to_json_safe(est.stderr),
        "diagnostics": _to_json_safe(dict(est.diagnostics)),
        "runtime_seconds": _to_json_safe(est.runtime_seconds),
        "point_runtime_seconds": _to_json_safe(est.point_runtime_seconds),
        "valid": bool(est.valid),
        "warnings": list(est.warnings),
        "failure_reason": est.failure_reason,
        "estimator_version": est.estimator_version,
        "bootstrap_cis": [[_to_json_safe(a), _to_json_safe(lo), _to_json_safe(hi)] for a, lo, hi in est.bootstrap_cis],
    }
    text = json.dumps(payload, separators=(",", ":"), sort_keys=True, allow_nan=False)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(text)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
        raise


def _parse_max_workers(raw: Any) -> int:
    if raw is None:
        return 1
    if isinstance(raw, bool):
        raise ValueError("execution.max_workers must be an integer >= 1")
    if isinstance(raw, int):
        mw = raw
    else:
        try:
            mw = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("execution.max_workers must be an integer >= 1") from exc
    if mw < 1:
        raise ValueError("execution.max_workers must be an integer >= 1")
    return mw


def _parse_executor(raw: Any) -> str:
    if raw is None or raw == "":
        return "thread"
    ex_kind = str(raw).strip().lower()
    if ex_kind not in {"thread", "process"}:
        raise ValueError(f"execution.executor must be 'thread' or 'process', got {raw!r}")
    return ex_kind


def _parse_cache_dir(raw: Any, *, cwd: Path) -> Path | None:
    if raw is None or raw == "":
        return None
    p = Path(str(raw))
    if not p.is_absolute():
        p = (cwd / p).resolve()
    return p


def _parse_bool(raw: Any, *, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    raise TypeError(f"expected bool, got {type(raw).__name__}")


def _registry_base_name(espec: EstimatorSpec) -> str:
    return str(dict(espec.parameter_schema).get("_base_estimator_name", espec.name)).split("::", 1)[0]


def _run_estimator_job(
    slot: int,
    record: SeriesRecord,
    est_obj: BaseEstimator,
    cpath: Path | None,
    cache_write: bool,
) -> tuple[int, EstimateResult]:
    est = est_obj.fit(record)
    if cache_write and cpath is not None:
        _write_estimate_cache(cpath, est)
    return slot, est


def _run_builder_job_process(
    slot: int,
    builder: Callable[[EstimatorSpec], BaseEstimator],
    espec: EstimatorSpec,
    record: SeriesRecord,
    cpath: Path | None,
    cache_write: bool,
) -> tuple[int, EstimateResult]:
    est_obj = builder(espec)
    est = est_obj.fit(record)
    if cache_write and cpath is not None:
        _write_estimate_cache(cpath, est)
    return slot, est


def _supports_custom_fit_batch(builder: Any, est_obj: BaseEstimator | None) -> bool:
    if est_obj is not None:
        return type(est_obj).fit_batch is not BaseEstimator.fit_batch
    if isinstance(builder, type) and issubclass(builder, BaseEstimator):
        return builder.fit_batch is not BaseEstimator.fit_batch
    return False


def run_fit_jobs(
    jobs: Sequence[tuple[int, SeriesRecord, EstimatorSpec]],
    *,
    estimators: EstimatorRegistry,
    execution_spec: Mapping[str, Any],
    cwd: Path | None = None,
) -> list[EstimateResult]:
    """Run all ``(record, estimator)`` fits with batching, multiprocessing, and JSON cache.

    Checks the portable JSON estimate cache using class-level ``VERSION``
    before instantiating estimators, batches estimators implementing custom
    :meth:`BaseEstimator.fit_batch`, and dispatches remaining misses sequentially
    or via ``ThreadPoolExecutor`` / spawn-based ``ProcessPoolExecutor``.

    Args:
        jobs: Ordered list of ``(slot_index, record, estimator_spec)`` tuples.
        estimators: Registry resolving estimator names to classes or builders.
        execution_spec: Execution mapping (``max_workers``, ``executor``,
            ``estimate_cache_dir``, ``cache_read``, ``cache_write``, ``require_cache``).
        cwd: Working directory for resolving relative cache paths.

    Returns:
        List of :class:`EstimateResult` values ordered by input ``jobs``.

    Raises:
        FileNotFoundError: If ``require_cache`` is true and one or more entries are absent.
        RuntimeError: If a batched estimator returns the wrong number of results or
            an internal slot remains unpopulated.
    """
    if not jobs:
        return []
    root = cwd or Path.cwd()
    ex = dict(execution_spec)
    max_workers = _parse_max_workers(ex.get("max_workers"))
    executor_kind = _parse_executor(ex.get("executor"))
    cache_root = _parse_cache_dir(ex.get("estimate_cache_dir"), cwd=root)
    cache_read = _parse_bool(ex.get("cache_read"), default=True)
    cache_write = _parse_bool(ex.get("cache_write"), default=True)
    require_cache = _parse_bool(ex.get("require_cache"), default=False)

    n = len(jobs)
    slots: list[EstimateResult | None] = [None] * n

    builders_by_name: dict[str, Callable[[EstimatorSpec], BaseEstimator]] = {}
    est_instances: dict[int, BaseEstimator] = {}
    impl_versions: dict[int, str] = {}
    spec_by_id: dict[int, EstimatorSpec] = {}
    for _, _, espec in jobs:
        sid = id(espec)
        if sid in spec_by_id:
            continue
        spec_by_id[sid] = espec
        reg_name = _registry_base_name(espec)
        builder = builders_by_name.get(reg_name)
        if builder is None:
            builder = estimators.get(reg_name)
            builders_by_name[reg_name] = builder
        ver_attr = getattr(builder, "VERSION", None)
        if isinstance(ver_attr, str):
            impl_versions[sid] = ver_attr
        else:
            est_obj = builder(espec)
            est_instances[sid] = est_obj
            impl_versions[sid] = str(getattr(est_obj, "VERSION", "") or "")

    misses: list[tuple[int, SeriesRecord, EstimatorSpec, Path | None]] = []
    for pos, (_, record, espec) in enumerate(jobs):
        sid = id(espec)
        impl_version = impl_versions[sid]
        cpath = (
            _cache_file(cache_root, record, espec, impl_version=impl_version)
            if cache_root is not None
            else None
        )
        if cache_read and cpath is not None:
            hit = _try_load_estimate_cache(cpath, record_id=record.record_id, estimator_name=espec.name)
            if hit is not None:
                slots[pos] = hit
                continue
        misses.append((pos, record, espec, cpath))

    if require_cache:
        if misses:
            first_rec = misses[0][1].record_id
            first_est = misses[0][2].name
            raise FileNotFoundError(
                f"{len(misses)} required cached estimate(s) missing in {cache_root} "
                f"(first missing: record={first_rec!r}, estimator={first_est!r})"
            )
        return [slot for slot in slots if slot is not None]

    batch_groups: dict[int, list[tuple[int, SeriesRecord, EstimatorSpec, Path | None]]] = {}
    scalar_misses: list[tuple[int, SeriesRecord, EstimatorSpec, Path | None]] = []
    for item in misses:
        pos, record, espec, cpath = item
        sid = id(espec)
        builder = builders_by_name[_registry_base_name(espec)]
        est_maybe = est_instances.get(sid)
        if _supports_custom_fit_batch(builder, est_maybe):
            batch_groups.setdefault(sid, []).append(item)
        else:
            scalar_misses.append(item)

    for sid, group in batch_groups.items():
        espec = spec_by_id[sid]
        builder = builders_by_name[_registry_base_name(espec)]
        maybe_est = est_instances.get(sid)
        if maybe_est is None:
            maybe_est = builder(espec)
            est_instances[sid] = maybe_est
        est_obj = maybe_est
        batch_results = est_obj.fit_batch([item[1] for item in group])
        if len(batch_results) != len(group):
            raise RuntimeError(
                f"{espec.name}.fit_batch returned {len(batch_results)} result(s) for {len(group)} record(s)"
            )
        for (pos, _, _, cpath), res in zip(group, batch_results, strict=True):
            slots[pos] = res
            if cache_write and cpath is not None:
                _write_estimate_cache(cpath, res)

    workers = max(1, min(max_workers, len(scalar_misses))) if scalar_misses else 1
    if workers == 1:
        for pos, record, espec, cpath in scalar_misses:
            sid = id(espec)
            maybe_scalar_est = est_instances.get(sid)
            if maybe_scalar_est is None:
                builder = builders_by_name[_registry_base_name(espec)]
                maybe_scalar_est = builder(espec)
                est_instances[sid] = maybe_scalar_est
            est_obj = maybe_scalar_est
            _, est = _run_estimator_job(pos, record, est_obj, cpath, cache_write)
            slots[pos] = est
    elif executor_kind == "process":
        pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
        )
        proc_futures = [
            pool.submit(
                _run_builder_job_process,
                pos,
                builders_by_name[_registry_base_name(espec)],
                espec,
                record,
                cpath,
                cache_write,
            )
            for pos, record, espec, cpath in scalar_misses
        ]
        try:
            for fut in as_completed(proc_futures):
                slot_idx, est = fut.result()
                slots[slot_idx] = est
        except BaseException:
            for fut in proc_futures:
                fut.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)
    else:
        for _, _, espec, _ in scalar_misses:
            sid = id(espec)
            if sid not in est_instances:
                builder = builders_by_name[_registry_base_name(espec)]
                est_instances[sid] = builder(espec)
        tpool = ThreadPoolExecutor(max_workers=workers)
        thread_futures = [
            tpool.submit(
                _run_estimator_job,
                pos,
                record,
                est_instances[id(espec)],
                cpath,
                cache_write,
            )
            for pos, record, espec, cpath in scalar_misses
        ]
        try:
            for fut in as_completed(thread_futures):
                slot_idx, est = fut.result()
                slots[slot_idx] = est
        except BaseException:
            for fut in thread_futures:
                fut.cancel()
            tpool.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            tpool.shutdown(wait=True)

    resolved: list[EstimateResult] = []
    for i in range(n):
        slot = slots[i]
        if slot is None:
            raise RuntimeError("internal error: execution did not populate all job slots")
        resolved.append(slot)
    return resolved
