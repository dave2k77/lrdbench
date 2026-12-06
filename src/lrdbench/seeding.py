"""Versioned, deterministic seed derivation shared by public data paths."""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping

import numpy as np

SEED_DERIVATION_VERSION = 3


def _mapping_items(value: Mapping[str, object]) -> list[tuple[str, object]]:
    if any(not isinstance(key, str) for key in value):
        raise TypeError("seed mapping keys must be strings")
    return sorted(value.items(), key=lambda item: item[0])


def _ordered_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _ordered_value(item) for key, item in _mapping_items(value)}
    if isinstance(value, list):
        return [_ordered_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_ordered_value(item) for item in value)
    return value


def canonical_parameter_items(params: Mapping[str, object]) -> list[tuple[str, object]]:
    """Order nested mappings for IDs while preserving the existing flat-ID format.

    Parent IDs also enter descendant seed hashes, so sorting only the outer
    parameter mapping would leave child streams sensitive to nested key order.

    Args:
        params: Mapping of parameter names to JSON-compatible values.

    Returns:
        Sorted list of ``(key, ordered_value)`` pairs.
    """
    return [(key, _ordered_value(value)) for key, value in _mapping_items(params)]


def _seed_token(value: object) -> object:
    """Encode supported values without losing scalar or sequence type information."""
    if value is None:
        return ["null"]
    if type(value) is bool or isinstance(value, np.bool_):
        return ["bool", bool(value)]
    if type(value) is int or isinstance(value, np.integer):
        return ["int", str(int(value))]
    if type(value) is float or isinstance(value, np.floating):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError("seed values must be finite")
        return ["float", fval.hex()]
    if type(value) is str:
        return ["str", value]
    if isinstance(value, Mapping):
        return ["map", [[key, _seed_token(item)] for key, item in _mapping_items(value)]]
    if isinstance(value, (list, tuple)):
        return ["list" if isinstance(value, list) else "tuple", [_seed_token(v) for v in value]]
    raise TypeError(f"unsupported seed value type: {type(value).__name__}")


def derive_seed(global_seed: int, *parts: object) -> int:
    """Hash a type-tagged canonical JSON frame into the existing 31-bit seed range.

    Mapping order is ignored recursively; sequence order and scalar types remain
    significant. Policy 3 deliberately changes streams from earlier repr hashes.
    Unsupported objects are rejected rather than hashed through unstable reprs.

    Args:
        global_seed: Base benchmark seed (integer or NumPy integer, not bool).
        *parts: Additional canonical context values hashed into the derived seed.

    Returns:
        Deterministic non-negative 31-bit integer seed.

    Raises:
        TypeError: If ``global_seed`` is not an integer or any part has an
            unsupported type.
        ValueError: If any numeric part is non-finite.
    """
    if type(global_seed) is bool or not isinstance(global_seed, (int, np.integer)):
        raise TypeError("global_seed must be an integer")
    seed_int = int(global_seed)
    payload = json.dumps(
        ["lrdbench-seed", SEED_DERIVATION_VERSION, _seed_token((seed_int, *parts))],
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)
