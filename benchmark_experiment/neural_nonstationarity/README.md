# Nonstationary-LRD experiment

This is the experiment's navigation and qualification home. It does not contain a new benchmark result. The signals are synthetic and neural-inspired; these are not empirical neural recordings.

Organisation baseline: 16 November 2026. The current classical confirmation remains the separate [audited September study](../../docs/confirmation_benchmark.md). Do not combine the two studies or change frozen confirmation inputs to populate this experiment.

## Start here

- [Editable scope and qualification plan](protocol.tex) · [compiled PDF](protocol.pdf): target distinctions, workstream boundaries and gates before a new experiment.
- [Classical candidate review](classical_candidate_review.tex) · [PDF](classical_candidate_review.pdf): preserved pre-seed-repair review; generator qualification remains open.
- [Seed-policy-3 checkpoint](analysis/seed_policy_v3_preflight.json): post-repair input fingerprints and cross-path reproducibility checks, not a benchmark result.
- [Historical run index](runs.csv): original run identities, producer versions, locations and metadata checksums.
- [Analysis and inventory checking](analysis/README.md): a read-only verification command, not a benchmark launcher.
- [Historical material](historical/README.md): dated research notes, legacy helpers and the recovery-only derivative export.
- [Current research scope](../../../../knowledge-base/RESEARCH_SUMMARY.md): programme context and interpretation limits.

The index contains 16 unique historical runs: 11 classical, 3 correction, 1 ML comparison and 1 ML OOD run. Four are software smokes, four are pilots and eight are medium runs. These are run counts, not independent parent-draw counts or pooled experimental sample sizes.

All indexed runs were produced by `lrdbench` 1.0.2 and have status `historical_pre_repair`. Two ML runs remain under this checkout's `reports/`; the other 14 locations point to the recovery checkout. There is no newly qualified nonstationarity result in this index.

## Classical candidate v2 — development only

The separately versioned [development manifest](../../configs/suites/neural_nonstationary_lrd_classical_development_v2.yaml) passed public validation and dry-run: 24 prospective records, 16 pipelines and 384 fit jobs. It is a local research manifest, not a new packaged public suite or a frozen production design.

The candidate uses the pure controls and smooth/piecewise gain case families, retaining the existing moment and scale choices rather than silently selecting new optima. It fixes the geometric input representation and stale GHE option, explicitly disables both estimator and summary bootstraps, removes duplicate Periodogram aliases, and avoids old caches and leaderboards. See the review for the precise changes and exclusions.

The [pre-repair preflight record](analysis/classical_development_v2_preflight.json) contains command outputs, source/manifest hashes, prospective input seeds/value fingerprints and 64 successful point-fit checks on separate software fixtures. Those checks are not fits on the 24-record candidate panel and are not evidence of accuracy or calibration. No qualification-panel or full benchmark run has been performed, and the historical run index is unchanged.

The user-approved seed repair is implemented as unreleased [seed policy 3](../../docs/reproducibility.md#seed-policy-3-unreleased). Reordering mapping keys now preserves record streams, including nested mappings and derived-record identities; ML-training and observational paths honor the global seed, and transforms retain assigned seeds in provenance. Runtime reports identify the policy explicitly.

The [post-repair checkpoint](analysis/seed_policy_v3_preflight.json) verifies all 24 candidate IDs are retained and all 24 seeds/value hashes change from the pre-repair producer. It verifies reordering and global-seed sensitivity, stress/correction/training/observational paths, cache separation and process independence from `PYTHONHASHSEED`. Do not mix old and new prospective input fingerprints. The original v2 manifest, LaTeX/PDF review and preflight JSON remain byte-identical; their seed-order warning describes the pre-repair runtime, not the current policy.

Scientific qualification remains open: the wrapper's finite-MA approximation, AR startup/normalization, usable scales and acceptance criteria still need assessment. The repair does not select exact sampling or validate nominal H labels. Do not add an ignored `method: cholesky` option and claim the wrapper now uses exact sampling.

## Original suite inventory

Keep one canonical copy of each manifest in `configs/suites/`. The following eight original configurations remain unchanged and are not a frozen protocol for a new run. A successful manifest parse does not establish estimator compatibility or scientific qualification.

| Arm / stage | Canonical configuration | Distribution |
| --- | --- | --- |
| Classical pilot | [neural_nonstationary_lrd_pilot.yaml](../../configs/suites/neural_nonstationary_lrd_pilot.yaml) | Packaged |
| Classical medium | [neural_nonstationary_lrd_classical_medium.yaml](../../configs/suites/neural_nonstationary_lrd_classical_medium.yaml) | Packaged; stale GHE option |
| Correction pilot | [neural_nonstationary_lrd_correction_pilot.yaml](../../configs/suites/neural_nonstationary_lrd_correction_pilot.yaml) | Packaged |
| Correction medium | [neural_nonstationary_lrd_correction_medium_temporal.yaml](../../configs/suites/neural_nonstationary_lrd_correction_medium_temporal.yaml) | Packaged |
| ML comparison | [neural_nonstationary_lrd_ml_vs_classical_medium.yaml](../../configs/suites/neural_nonstationary_lrd_ml_vs_classical_medium.yaml) | Local manifest; stale GHE option |
| ML OOD | [neural_nonstationary_lrd_ml_ood_medium.yaml](../../configs/suites/neural_nonstationary_lrd_ml_ood_medium.yaml) | Local manifest; stale GHE option |
| Software smoke | [smoke_nonstationary_lrd.yaml](../../configs/suites/smoke_nonstationary_lrd.yaml) | Packaged; software gate only |
| Correction smoke | [smoke_nonstationary_lrd_corrections.yaml](../../configs/suites/smoke_nonstationary_lrd_corrections.yaml) | Packaged; software gate only |

Six configurations are force-included by [pyproject.toml](../../pyproject.toml). Do not move them without updating suite discovery, packaging and tests. Do not treat the current suite file as identical to a historical run's recorded `manifest/benchmark_manifest.yaml`; the index hashes the recorded copy.

## Implementation ownership

- [NonstationaryLRD generator](../../src/lrdbench/generators/nonstationary_lrd.py): reusable signal generation and declared reference labels.
- [Manifest loader](../../src/lrdbench/manifest.py), [runner](../../src/lrdbench/runner.py) and [execution](../../src/lrdbench/execution.py): canonical package execution, rather than a second workbook-specific pipeline.
- [Evaluator](../../src/lrdbench/evaluator.py): public metric evaluation; the scientific applicability of a declared target still needs qualification.
- [Geometric estimators](../../src/lrdbench/estimators/geometric.py): current GHE behaviour and removed-option checks.

The package CLI is the intended execution route after qualification. The legacy workbook helper is documented under history and is not a working launcher in this checkout.

## Run-index contract

All CSV paths are relative to the **repository root**, not this directory.

- `original_path`: the original logical report location in the producer checkout.
- `available_path`: the existing location to inspect; no data have been restored or copied.
- `storage_status`: `active_historical` or `recovery_only`. An unavailable recovery checkout on another machine is not an instruction to rerun or restore data.
- `run_id`, `manifest_id`, `suite_name`, `mode`, `created_at`, `lrdbench_version`: read from saved metadata, not inferred from file modification times or current software.
- `environment_sha256`, `summary_sha256`, `manifest_sha256`: SHA-256 of the saved environment, run summary and recorded YAML manifest.
- `arm`, `stage`, `evidence_status`: explicit catalogue classifications. Metadata integrity is not scientific validation.

The checker currently accepts historical entries only. Extending the catalogue to development or qualified runs requires an explicit status contract; do not relabel an old row. It does not hash the full estimates, metrics, datasets or models, reproduce a run, or audit scientific conclusions.

## Next qualified work

1. Qualify the driver approximation, AR startup, normalization, nuisance boundaries and usable scales. Keep nominal-label recovery distinct from an observed-process H claim. Decide whether generator changes and new settings are needed.
2. Approve the bounded development-panel execution and its failure/acceptance criteria before any larger experiment. Current software checks do not certify accuracy, calibrated decisions or uncertainty.
3. Preserve original configurations and historical outputs. Extend the evidence-status contract before registering a genuine new development run; do not add preflight checks to the historical run index or relabel old rows. Use the current seed-policy/source checkpoint for any new inputs.

For future versioned configurations, the intended output layout is `reports/neural_nonstationarity/<arm>/<run_id>/`, with arms `classical`, `corrections`, `ml_comparison` and `ml_ood`. This is a placement convention, not an output folder populated by this reorganisation. Existing export roots, cache roots and output metadata remain unchanged.
