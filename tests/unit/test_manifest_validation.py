from __future__ import annotations

from pathlib import Path

import pytest

from lrdbench.enums import BenchmarkMode
from lrdbench.manifest import load_manifest, manifest_from_mapping
from lrdbench.metrics_catalog import METRIC_SPECS
from lrdbench.validation import ManifestValidationError, validate_metric_admissibility


def test_observational_rejects_truth_metrics() -> None:
    m = METRIC_SPECS["mae"]
    with pytest.raises(ManifestValidationError):
        validate_metric_admissibility(m, BenchmarkMode.OBSERVATIONAL)


def test_ground_truth_manifest_loads() -> None:
    data = {
        "manifest_id": "t1",
        "name": "t",
        "mode": "ground_truth",
        "source": {
            "type": "generator_grid",
            "generators": [
                {"family": "fGn", "params": {"H": [0.5], "n": [64]}, "replicates": 1},
            ],
        },
        "estimators": [
            {
                "name": "RS",
                "family": "temporal",
                "target_estimand": "hurst_scaling_proxy",
                "params": {},
            },
        ],
        "metrics": ["mae", "runtime"],
    }
    mf = manifest_from_mapping(data)
    assert mf.mode is BenchmarkMode.GROUND_TRUTH


def test_data_driven_manifest_requires_training_or_model_path() -> None:
    data = {
        "manifest_id": "ml1",
        "name": "ml",
        "mode": "ground_truth",
        "source": {
            "type": "generator_grid",
            "generators": [
                {"family": "fGn", "params": {"H": [0.5], "n": [64]}, "replicates": 1},
            ],
        },
        "estimators": [
            {
                "name": "MLRandomForest",
                "family": "data_driven",
                "target_estimand": "hurst_scaling_proxy",
                "params": {},
            },
        ],
        "metrics": ["mae", "runtime"],
    }
    with pytest.raises(ManifestValidationError, match="ml_training"):
        manifest_from_mapping(data)


def test_data_driven_manifest_loads_with_training_block() -> None:
    data = {
        "manifest_id": "ml2",
        "name": "ml",
        "mode": "ground_truth",
        "source": {
            "type": "generator_grid",
            "generators": [
                {"family": "fGn", "params": {"H": [0.5], "n": [64]}, "replicates": 1},
            ],
        },
        "ml_training": {
            "enabled": True,
            "target_estimand": "hurst_scaling_proxy",
            "source": {
                "type": "generator_grid",
                "generators": [
                    {
                        "family": "fGn",
                        "params": {"H": [0.4, 0.7], "n": [64]},
                        "replicates": 1,
                    },
                ],
            },
        },
        "estimators": [
            {
                "name": "MLRandomForest",
                "family": "data_driven",
                "target_estimand": "hurst_scaling_proxy",
                "params": {"n_estimators": 10},
            },
        ],
        "metrics": ["mae", "runtime"],
    }
    mf = manifest_from_mapping(data)
    assert mf.ml_training_spec["enabled"] is True


def test_smoke_data_driven_manifest_loads(repo_root: Path) -> None:
    manifest = load_manifest(repo_root / "configs" / "suites" / "smoke_data_driven.yaml")
    assert manifest.manifest_id == "smoke_data_driven_v1"


def test_stress_requires_contamination() -> None:
    data = {
        "manifest_id": "t2",
        "name": "t",
        "mode": "stress_test",
        "source": {
            "type": "generator_grid",
            "generators": [
                {"family": "fGn", "params": {"H": [0.5], "n": [64]}, "replicates": 1},
            ],
        },
        "estimators": [
            {
                "name": "RS",
                "family": "temporal",
                "target_estimand": "hurst_scaling_proxy",
                "params": {},
            },
        ],
        "metrics": ["mae"],
    }
    with pytest.raises(ManifestValidationError):
        manifest_from_mapping(data)


def test_unknown_manifest_key_rejected() -> None:
    data = {
        "manifest_id": "t3",
        "name": "t",
        "mode": "ground_truth",
        "source": {
            "type": "generator_grid",
            "generators": [
                {"family": "fGn", "params": {"H": [0.5], "n": [64]}, "replicates": 1},
            ],
        },
        "estimators": [
            {
                "name": "RS",
                "family": "temporal",
                "target_estimand": "hurst_scaling_proxy",
                "params": {},
            },
        ],
        "metrics": ["mae"],
        "typo_field": 1,
    }
    with pytest.raises(ManifestValidationError):
        manifest_from_mapping(data)


def test_public_small_manifests_load(repo_root: Path) -> None:
    manifests = sorted((repo_root / "configs" / "suites").glob("public_small_*.yaml"))
    assert {x.name for x in manifests} == {
        "public_small_canonical_ground_truth.yaml",
        "public_small_null_false_positive.yaml",
        "public_small_sensitivity_disagreement.yaml",
        "public_small_stress_contamination.yaml",
    }
    for path in manifests:
        manifest = load_manifest(path)
        assert manifest.manifest_id.startswith("public_small_")
        assert manifest.estimator_specs
        assert manifest.metric_specs


def test_public_medium_manifests_load(repo_root: Path) -> None:
    manifests = sorted((repo_root / "configs" / "suites").glob("public_medium_*.yaml"))
    assert {x.name for x in manifests} == {
        "public_medium_canonical_ground_truth.yaml",
        "public_medium_null_false_positive.yaml",
        "public_medium_sensitivity_disagreement.yaml",
        "public_medium_stress_contamination.yaml",
    }
    for path in manifests:
        manifest = load_manifest(path)
        assert manifest.manifest_id.startswith("public_medium_")
        assert manifest.estimator_specs
        assert manifest.metric_specs


def test_validation_rejects_zero_replicates_bad_record_id_and_include_raw_false_stress() -> None:
    bad_reps = {
        "manifest_id": "bad_reps",
        "name": "bad reps",
        "mode": "ground_truth",
        "source": {
            "type": "generator_grid",
            "generators": [{"family": "fGn", "params": {"H": [0.5], "n": [64]}, "replicates": 0}],
        },
        "estimators": [{"name": "RS", "family": "temporal", "target_estimand": "hurst_scaling_proxy"}],
        "metrics": ["mae"],
    }
    with pytest.raises(ManifestValidationError, match="replicates"):
        manifest_from_mapping(bad_reps)

    bad_rid = {
        "manifest_id": "bad_rid",
        "name": "bad rid",
        "mode": "observational",
        "source": {
            "type": "inline_table",
            "series": [{"record_id": "../escape", "values": [1.0, 2.0, 3.0, 4.0]}],
        },
        "estimators": [{"name": "DFA", "family": "temporal", "target_estimand": "hurst_scaling_proxy"}],
        "metrics": ["runtime"],
    }
    with pytest.raises(ManifestValidationError, match="path separators"):
        manifest_from_mapping(bad_rid)

    bad_stress = {
        "manifest_id": "bad_stress",
        "name": "bad stress",
        "mode": "stress_test",
        "source": {
            "type": "generator_grid",
            "generators": [{"family": "fGn", "params": {"H": [0.5], "n": [64]}, "replicates": 1}],
        },
        "contamination": {"operators": [{"name": "level_shift", "params": {"shift": [0.5]}}]},
        "preprocessing": {"include_raw": False, "operators": [{"name": "rolling_zscore", "params": {"window": [16]}}]},
        "estimators": [{"name": "DFA", "family": "temporal", "target_estimand": "hurst_scaling_proxy"}],
        "metrics": ["mae"],
    }
    with pytest.raises(ManifestValidationError, match="include_raw=false"):
        manifest_from_mapping(bad_stress)
