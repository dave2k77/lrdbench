# Migration Notes

This page records public-surface changes that matter when reproducing or comparing benchmark
outputs across public releases.

## 2.1.0

Release `2.1.0` combines canonical seed policy 3, exact generator simulation defaults,
mathematical and ML remediations, portable JSON estimate caching (cache version `4`),
execution/CLI enhancements, and public output contract `1.2.0`.

Upgrade with `python -m pip install --upgrade "lrdbench==2.1.0"`, use a fresh output
directory and cache, and preserve `2.0.0` or earlier outputs with their original producers.

### Canonical seed policy 3
The public runner, ML training-record materializer and observational loader now use
the same canonical seed policy. Nested mapping-key order is ignored; the global seed,
scalar types, sequence types/order and caller namespace participate in the hash.
The previous ML/observational helpers ignored the supplied global seed. Those paths
now honor it, including downstream resampling that uses record provenance seeds.

Built-in contamination and preprocessing operators also retain their assigned seed in
child provenance instead of replacing it with `None`. Their signal transforms are unchanged
for the same inputs/operator seed, but downstream bootstrap streams and cache keys can change.

All derived streams may change, even when the manifest's numeric global seed is unchanged.
Use a new run/checkpoint and keep old producer code, manifests, results and environments.
Do not refresh the hashes in a pre-repair checkpoint to make it appear compatible.
The exact encoding and pinned reference vector are in [reproducibility](reproducibility.md#seed-policy-3).

Flat-parameter record IDs keep their existing format and values. Nested parameter mappings
are now recursively ordered before ID hashing; their IDs may change. This prevents nested
mapping order from propagating through parent IDs into descendant seed namespaces.
Lists/tuples remain ordered, and manifest IDs and observational path/index components still
matter. This is not a promise of identical report row order or cross-platform floating-point bytes.

Report environments and training summaries add `seed_derivation_version: 3` as runtime
metadata, not a manifest selector. Its absence means the policy was not recorded; use the
original producer rather than assuming a version.

### Generator, estimator, ML & execution changes
- `fGn`, `fBm`, `ARFIMA`, and `NonstationaryLRD` default to exact $O(n \log n)$ `davies_harte`
  simulation (explicit `cholesky` / `truncated_ma` options remain where supported); `fOU` defaults
  to `exact_continuous` (`0.3.0`); `NonstationaryLRD` uses exact stationary `AR(1)` initialization.
- Observational CSV loading now defaults to `missing_policy: error` instead of `drop` and emits
  warnings for irregular or non-monotonic timestamps.
- Rolling Z-score preprocessing centers windows, `OracleGainPreprocessing` restores
  pre-standardized `z`, `AbryVeitch` uses the interior Mallat pyramid with WLS and length guards,
  `ICModelSelect` applies $2\pi$ periodogram normalization and low-frequency cutoffs, `RS`/`DFA`
  use distinct bootstrap seeds, geometric increment fitting applies centering, and `Variance`,
  `AbsoluteMoment`, and `ACFDecay` defaults are aligned.
- Tabular `feature_vector` removes raw length/location leakage, NN sequence resampling uses
  bin averaging with short-series rejection, LSTM honors explicit `dropout=0.0`, and trained model
  artefacts are keyed per variant.
- `balanced_global` RMSE pools quadratically across strata, paired bootstrap preserves stratum
  structure, disagreement metrics segregate by `target_estimand`, `spectral_exponent_beta` fixes
  false-positive bounds, and preprocessing sensitivity supports perturbations (`perturbations`).
- Estimate caching now uses portable RFC-8259 JSON files (`ESTIMATE_CACHE_VERSION = "4"`,
  no pickle execution model) keyed with metadata and model signatures. Execution supports
  `execution.executor` (`"thread"` or spawn `"process"`), `fit_batch`, `EstimateResult.point_runtime_seconds`,
  CUDA PyTorch execution, and `lrdbench run` flags (`--estimators`, `--shard`, `--cache-dir`,
  `--fit-only`, `--evaluate-from-cache`, `--executor`, `--max-workers`).
- The public output contract advances to `1.2.0` to add `stratum_json` on
  `tables/uncertainty_calibration.csv`, `time_axis_path` on `raw/records.csv`, and ML model
  indexing in `artefacts/artefact_index.csv`.

## 2.0.0

Release `2.0.0` includes the September 2026 benchmark repairs and additional estimands and
discriminators. The major version marks changed numerical behavior and rejected legacy
settings. Record the package version and exact source revision; do not compare historical
and corrected outputs as if they used identical implementations.

Upgrade with `python -m pip install --upgrade "lrdbench==2.0.0"`, review the settings below,
and use a fresh output directory and cache. The estimator interface and required CSV columns
remain compatible, but numerical reproducibility across the version boundary is not promised.

- GPH's slope conversion and the Higuchi normalization changed. GHE now uses absolute
  q-th moments; the forced H = 0.5 fallback is removed and nonzero `flat_slope_tol` is
  rejected. Declare `input_representation`, centering, lag range and q explicitly. The confirmation
  uses q = 1, whereas the general GHE default remains q = 2.
- Temporal and primary wavelet regression estimates are unclipped. Spectral optimizer
  bounds remain part of those methods and boundary hits are reported.
- `level_shift` retains its historical whole-record offset meaning. Use `constant_offset`
  for an explicit offset control and `step_change` for an internal jump.
- Equal leaderboard component values receive average ranks; unresolved composite ties
  share competition ranks. See [interpretation semantics](interpretation_semantics.md).
- Record attempted/used/invalid/failed bootstrap draws and `ci_availability`. A valid
  point estimate does not imply an available or calibrated interval.
- `persistence_exceedance_rate` clarifies the legacy `false_positive_lrd_rate` cutoff
  diagnostic. It does not become a calibrated LRD test by renaming it.
- Prefer explicit paired stress metrics. `paired_mae_ratio` differs from the legacy mean
  of per-record error ratios; its joint resampling is supported by the research runner,
  not the public evaluator's scalar bootstrap. See [stress testing](tutorials/stress_testing.md).
- Seed derivation now uses the global seed and estimate-cache identity includes record
  seeds and the shared fitting version. Regenerate affected results instead of reusing
  old caches. Preserve historical exports with their original provenance.

The estimand-triangle work advances the public output contract to `1.1.0`, adding the
conditional `raw/truths.csv` ledger without removing existing required columns.
The confirmation research archives use their own format and do not replace that contract.
See the [audited confirmation guide](confirmation_benchmark.md) for the completed experiment
and the frozen producer required for reproduction.

## 1.2.1

Release `1.2.1` is the first published release of the nonstationary LRD benchmarking work
(nonstationary generators, the preprocessing/correction stage, and the correction-aware,
ML-vs-classical, and OOD suites) together with estimator correctness fixes (wavelet log-scale
Hurst convention, spectral estimand convention, estimate-cache invalidation, and data-driven
resampling). Versions 1.1.0–1.2.0 were skipped because their PyPI filenames are permanently
reserved from prior deleted uploads.

The public output contract version is unchanged at `1.0.0`. A new optional output table,
`tables/correction_metrics.csv`, is emitted only for correction-aware runs; existing required
files and columns are unchanged, so prior outputs remain valid. Releases are archived on Zenodo
under the concept DOI `10.5281/zenodo.20937726`.

## 1.0.2

Release `1.0.2` is the first PyPI-published stable package release. The public output contract
remains `1.0.0`; no schema, metric, manifest, or required-column changes were made.

## 1.0.1

Release `1.0.1` was an internal packaging-only release candidate for PyPI publication. The public
output contract remains `1.0.0`; no schema, metric, manifest, or required-column changes were made.

## 1.0.0

Release `1.0.0` promotes the release-candidate public surfaces to the stable public research
release.

### Versioning

- Python package version: `1.0.0`.
- Git tag: `v1.0.0`.
- Public output contract version: `1.0.0`.

### Public Output Contract

The required report and raw result-store files are unchanged from `0.9.0-rc1`. The contract
version was advanced to `1.0.0` to mark the stable public release.

### Citation and Archival Status

`v1.0.0` is citeable through `CITATION.cff` and the GitHub release. No DOI or archived benchmark
result bundle is attached to this release; those can be added in a later archival release.

## 0.9.0rc1

Release candidate `0.9.0rc1` freezes the public result export contract for final review before
`v1.0.0`.

### Versioning

- Python package version: `0.9.0rc1`.
- Git tag: `v0.9.0-rc1`.
- Public output contract version: `0.9.0-rc1`.

### Public Output Contract

The required report and raw result-store files are unchanged from the public benchmark beta. The
contract version was advanced from `0.3.0-beta` to `0.9.0-rc1` to mark the release-candidate
freeze review.

Downstream tooling should continue to use
`lrdbench.output_contract.PUBLIC_OUTPUT_CONTRACT` or
`configs/contracts/public_output_contract.json` as the authority for required files and columns.
Dynamic `metric__*` and `stratum__*` columns remain data dependent.

### Estimator Interface

The documented estimator entrypoint remains `lrdbench.interfaces.BaseEstimator`. Third-party
estimators should return `EstimateResult` objects and report stable estimator names, versions,
assumptions, diagnostics, and uncertainty support where available.

No estimator-interface rename is planned for `v1.0.0`.

### Manifest Schema

The public manifest blocks used by the packaged smoke, public-small, and public-medium suites are
the supported schema surface for the release candidate. Public comparisons should pin the manifest
file, `manifest_id`, package version, and output contract version.

No manifest-field rename is planned for `v1.0.0`.

### Reproducing Older Beta Outputs

When comparing outputs generated with `0.3.0-beta`:

- keep the original `manifest/environment.json`;
- record the output contract version shown by `lrdbench validate-output`;
- avoid mixing leaderboards generated by different package versions unless the comparison notes the
  package and contract versions explicitly.

The CSV names and required columns are intended to remain compatible between `0.3.0-beta` and
`0.9.0-rc1`.
