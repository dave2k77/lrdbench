from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from lrdbench.manifest import manifest_from_mapping
from lrdbench.ml_training import _stable_seed as training_seed
from lrdbench.observational_sources import _stable_series_seed as observational_seed
from lrdbench.runner import BenchmarkRunner
from lrdbench.runner import _stable_seed as runner_seed
from lrdbench.seeding import derive_seed


@pytest.mark.parametrize(
    "seed_function", [runner_seed, training_seed, observational_seed],
    ids=["runner", "training", "observational"],
)
def test_seed_ignores_mapping_order_at_every_depth(seed_function: Callable[..., int]) -> None:
    first = {"H": 0.7, "options": {"left": 1, "right": [{"a": 2, "b": 3}]}}
    reordered = {"options": {"right": [{"b": 3, "a": 2}], "left": 1}, "H": 0.7}
    assert seed_function(17, "suite", first, 0) == seed_function(17, "suite", reordered, 0)


@pytest.mark.parametrize(
    "seed_function", [training_seed, observational_seed], ids=["training", "observational"],
)
def test_sibling_seed_paths_honor_global_seed(seed_function: Callable[..., int]) -> None:
    assert seed_function(17, "suite", {"n": 128}) != seed_function(18, "suite", {"n": 128})


def test_reordered_nonstationarity_parameters_reproduce_actual_values() -> None:
    params = {"case": ["pure_lrd"], "H": [0.7], "n": [128]}
    data = {
        "manifest_id": "seed-order-regression",
        "name": "seed-order-regression",
        "mode": "ground_truth",
        "source": {"type": "generator_grid", "generators": [
            {"family": "NonstationaryLRD", "params": params, "replicates": 1},
        ]},
        "estimators": [{"name": "RS", "family": "temporal", "target_estimand": "hurst_scaling_proxy"}],
        "metrics": ["mae"],
    }
    runner = BenchmarkRunner(discover_plugins=False)
    first = runner._generate_records_ground_truth(manifest_from_mapping(data), 17)[0]
    data["source"]["generators"][0]["params"] = dict(reversed(list(params.items())))
    reordered = runner._generate_records_ground_truth(manifest_from_mapping(data), 17)[0]
    assert first.record_id == reordered.record_id
    assert first.provenance is not None and reordered.provenance is not None
    assert first.provenance.seed == reordered.provenance.seed
    np.testing.assert_array_equal(first.values, reordered.values)


def test_seed_policy_has_a_pinned_independently_encoded_vector() -> None:
    # SHA-256 of the documented type-tagged JSON vector starts 7660b3c2.
    assert derive_seed(17, "suite", {"n": 128, "H": 0.7}) == 1986048962


def test_canonical_seed_preserves_scalar_and_sequence_types() -> None:
    values = [None, True, 1, 1.0, "1", [1], (1,), {"a": 1}]
    assert len({derive_seed(17, value) for value in values}) == len(values)
    assert derive_seed(17, [1, 2]) != derive_seed(17, [2, 1])


def test_canonical_seed_rejects_nonstring_mapping_keys() -> None:
    with pytest.raises(TypeError, match="mapping keys must be strings"):
        derive_seed(17, {1: "not the string key 1"})


@pytest.mark.parametrize("seed", [True, 1.5, "17"])
def test_seed_policy_requires_an_integer_global_seed(seed: object) -> None:
    with pytest.raises(TypeError, match="global_seed must be an integer"):
        derive_seed(seed, "suite")  # type: ignore[arg-type]


@pytest.mark.parametrize("kind", ["record", "contamination", "preprocessing", "training", "training_contamination"])
def test_ids_cannot_reintroduce_nested_mapping_order_into_child_seeds(kind: str) -> None:
    import hashlib

    from lrdbench import ml_training, runner

    first = {"n": 128, "options": {"left": 1, "right": [{"a": 2, "b": 3}]}}
    reordered = {"options": {"right": [{"b": 3, "a": 2}], "left": 1}, "n": 128}
    calls = {
        "record": lambda p: runner._record_id("suite", "family", p, 0),
        "contamination": lambda p: runner._contam_record_id("suite", "parent", "op", p),
        "preprocessing": lambda p: runner._preproc_record_id("suite", "parent", "op", p),
        "training": lambda p: ml_training._record_id("suite", "family", p, 0),
        "training_contamination": lambda p: ml_training._contam_record_id("suite", "parent", "op", p),
    }
    left, right = calls[kind](first), calls[kind](reordered)
    assert left == right
    assert runner_seed(17, "descendant", left, first) == runner_seed(17, "descendant", right, reordered)
    flat = {"H": 0.7, "n": 128}
    expected_text = {
        "record": f"suite|family|{sorted(flat.items())}|0",
        "contamination": f"suite|parent|op|{sorted(flat.items())}",
        "preprocessing": f"suite|parent|preproc|op|{sorted(flat.items())}",
        "training": f"ml_train|suite|family|{sorted(flat.items())}|0",
        "training_contamination": f"ml_train|suite|parent|op|{sorted(flat.items())}",
    }
    assert calls[kind](flat) == hashlib.sha1(expected_text[kind].encode("utf-8")).hexdigest()[:20]


@pytest.mark.parametrize(
    ("kind", "name", "params"),
    [
        ("contamination", "constant_offset", {"shift": 0.2}),
        ("contamination", "heavy_tail_noise", {"scale": 0.1, "df": 5.0}),
        ("contamination", "level_shift", {"shift": 0.2}),
        ("contamination", "outliers", {"rate": 0.05, "amplitude": 3.0}),
        ("contamination", "polynomial_trend", {"order": 1, "strength": 0.2}),
        ("contamination", "step_change", {"shift": 0.2, "position": 0.5}),
        ("preprocessing", "oracle_drift", {}),
        ("preprocessing", "oracle_gain", {}),
        ("preprocessing", "oracle_state_zscore", {}),
        ("preprocessing", "polynomial_detrend", {"order": 1}),
        ("preprocessing", "rolling_zscore", {"window": 32}),
    ],
)
def test_all_builtin_transforms_retain_the_assigned_seed(
    kind: str, name: str, params: dict[str, object]
) -> None:
    from lrdbench.defaults import (
        build_default_contamination_registry,
        build_default_preprocessing_registry,
    )
    from lrdbench.generators.nonstationary_lrd import NonstationaryLRDGenerator

    record = NonstationaryLRDGenerator().generate(
        record_id="parent", params={"case": "lrd_qsoc", "H": 0.7, "n": 128},
        seed=17, manifest_id="provenance-software-test",
    )
    registry = build_default_contamination_registry() if kind == "contamination" else build_default_preprocessing_registry()
    child = registry.get(name).apply(
        record, params=params, seed=123, manifest_id="provenance-software-test", new_record_id="child",
    )
    assert child.provenance is not None
    assert child.provenance.seed == 123
    assert child.provenance.parent_id == record.record_id


def test_numpy_scalars_match_native_python_seed_tokens() -> None:
    assert derive_seed(np.int64(17), "suite", {"n": np.int64(128), "H": np.float64(0.7)}) == derive_seed(
        17, "suite", {"n": 128, "H": 0.7}
    )
    assert derive_seed(17, np.bool_(True)) == derive_seed(17, True)
    with pytest.raises(TypeError, match="global_seed must be an integer"):
        derive_seed(np.bool_(True), "suite")  # type: ignore[arg-type]
