from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lrdbench.defaults import build_default_estimator_registry
from lrdbench.generators.nonstationary_lrd import NonstationaryLRDGenerator
from lrdbench.manifest import load_manifest
from lrdbench.runner import BenchmarkRunner

CANDIDATE = Path("configs/suites/neural_nonstationary_lrd_classical_development_v2.yaml")
CASES = {
    "pure_short", "pure_lrd", "short_smooth_gain", "short_piecewise_gain",
    "lrd_smooth_gain", "lrd_piecewise_gain",
}


def test_candidate_has_an_isolated_bounded_development_preview(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = repo_root / CANDIDATE
    assert path.is_file(), "The reviewed classical development candidate is missing"
    manifest = load_manifest(path)
    assert manifest.raw_yaml is not None
    assert manifest.manifest_id == "neural_nonstationary_lrd_classical_development_v2"
    assert "development" in str(manifest.raw_yaml["description"]).lower()
    assert manifest.seed_spec["global_seed"] == 20261116
    assert manifest.execution_spec == {"max_workers": 1, "cache_read": False, "cache_write": False}
    assert manifest.uncertainty_spec == {"enabled": False}
    assert not manifest.leaderboard_specs
    assert not manifest.preprocessing_spec
    assert not manifest.ml_training_spec
    assert manifest.report_spec is not None
    assert manifest.report_spec.export_root == "reports/neural_nonstationarity/classical"
    assert {g["params"]["case"][0] for g in manifest.source_spec["generators"]} == CASES
    for block in manifest.source_spec["generators"]:
        assert block["family"] == "NonstationaryLRD"
        assert block["replicates"] == 2
        assert block["params"]["n"] == [1024, 4096]
        assert not {"method", "burnin", "sampling_rate"}.intersection(block["params"])
    for spec in manifest.estimator_specs:
        assert spec.parameter_schema["n_bootstrap"] == 0
        assert spec.supports_ci is False
    assert not {"false_positive_lrd_rate", "persistence_exceedance_rate", "coverage"}.intersection(
        metric.name for metric in manifest.metric_specs
    )
    monkeypatch.chdir(tmp_path)
    preview = BenchmarkRunner(discover_plugins=False).preview(manifest, manifest_path=path)
    assert preview["n_records"] == 24
    assert preview["n_fit_jobs"] == 24 * len(manifest.estimator_specs)
    assert preview["n_contaminated"] == 0
    assert preview["n_preprocessed"] == 0
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["Higuchi::short_k", "Higuchi::long_k", "GHE"])
def test_geometric_candidate_matches_explicit_path_construction(repo_root: Path, name: str) -> None:
    manifest = load_manifest(repo_root / CANDIDATE)
    spec = next(s for s in manifest.estimator_specs if s.name == name)
    record = NonstationaryLRDGenerator().generate(
        record_id="software-compatibility-fixture",
        params={"case": "pure_short", "H": 0.5, "n": 1024},
        seed=20261116,
        manifest_id="software_compatibility_only",
    )
    registry_name = str(spec.parameter_schema.get("_base_estimator_name", spec.name))
    builder = build_default_estimator_registry().get(registry_name)
    actual = builder(spec).fit(record)
    assert actual.valid, actual.failure_reason
    path_record = replace(record, values=np.concatenate(([0.0], np.cumsum(record.values))))
    path_spec = replace(spec, parameter_schema={**spec.parameter_schema, "input_representation": "path"})
    reference = builder(path_spec).fit(path_record)
    assert reference.valid, reference.failure_reason
    assert actual.point == pytest.approx(reference.point, abs=1e-12)
    assert actual.diagnostics["input_representation"] == "increments"
    assert actual.diagnostics["n_bootstrap"] == 0
    assert actual.bootstrap_cis == ()


def test_candidate_keeps_existing_moment_and_scale_choices_explicit(repo_root: Path) -> None:
    candidate = load_manifest(repo_root / CANDIDATE)
    old = load_manifest(repo_root / "configs/suites/neural_nonstationary_lrd_classical_medium.yaml")
    specs = {s.name: s for s in candidate.estimator_specs}
    for old_spec in old.estimator_specs:
        if old_spec.name.startswith("Periodogram::"):
            continue
        target_name = "RS::anis_lloyd" if old_spec.name == "RS" else old_spec.name
        for key, value in old_spec.parameter_schema.items():
            if key != "flat_slope_tol":
                assert specs[target_name].parameter_schema[key] == value
    ghe = specs["GHE"].parameter_schema
    assert ghe.get("q") == 2.0
    assert "h_max" in ghe and ghe["h_max"] is None
    assert "flat_slope_tol" not in ghe
    assert specs["RS::anis_lloyd"].parameter_schema["use_anis_lloyd_correction"] is True
    assert specs["RS::raw"].parameter_schema["use_anis_lloyd_correction"] is False


def test_candidate_does_not_count_periodogram_aliases_as_extra_methods(repo_root: Path) -> None:
    manifest = load_manifest(repo_root / CANDIDATE)
    names = {s.name for s in manifest.estimator_specs}
    assert not any(name.startswith("Periodogram::") for name in names)
    assert {"GPH::narrow_low_band", "GPH::wider_low_band", "RS::anis_lloyd", "RS::raw"}.issubset(names)
    assert len(names) == len(manifest.estimator_specs) == 17
