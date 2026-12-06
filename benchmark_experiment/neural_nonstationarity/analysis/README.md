# Analysis and inventory verification

Return to the [experiment entry point](../README.md). Scientific choices and rerun gates are in the [qualification plan](../protocol.tex).

## Check the historical index

From the repository root, using the existing Linux development environment:

```bash
.venv-linux/bin/python benchmark_experiment/neural_nonstationarity/analysis/check_inventory.py --require-locations
```

The standard-library-only checker prints JSON and exits nonzero on an invalid index, duplicate/noncanonical run identity, an inconsistent location, changed metadata checksum or a discrepancy between indexed and recorded metadata. `--require-locations` additionally requires every indexed local run directory to exist.

Without that flag, unavailable locations are explicitly listed in `missing_locations` and are **not** counted as verified. This permits inspection of the tracked catalogue on a clone that does not carry the recovery checkout. An existing but incomplete or corrupted run directory is still an error. The default index and repository root are derived from the script's location, not the shell's working directory; explicit `--index` and `--repo-root` overrides are available.

The verification scope is `index_metadata_only`. It reads the saved environment, run summary and recorded manifest; it does not fit estimators, train models, restore reports, hash full numerical payloads, generate datasets or certify scientific validity. In particular, a matching checksum cannot rehabilitate a pre-repair result.

Regression checks:

```bash
.venv-linux/bin/python -m pytest tests/unit/test_nonstationarity_experiment_index.py -q -o addopts=''
```

## Preserved pre-repair classical candidate preflight

[classical_development_v2_preflight.json](classical_development_v2_preflight.json) is the preserved pre-seed-repair snapshot, not a native benchmark run. Its source hashes intentionally identify the earlier producer, not the repaired working tree. It records validation/dry-run outputs, candidate and source checksums, environment versions, 24 prospective input fingerprints, bounded software-fixture checks, and seed-order/ignored-option/driver-covariance probes. The [editable review](../classical_candidate_review.tex) remains unchanged as that checkpoint's record.

The 64 fixture fits returned finite points with zero bootstrap draws and no intervals. They are separate from the proposed 384 candidate-grid jobs, which have not been executed. The driver covariance calculation concerns the unstandardized filter only, not estimator bias or a measured accuracy result. Input hashes use little-endian float64 values and bind this manifest/environment; cross-environment bitwise reproducibility is not asserted.

Run current public validation and preview from the repository root; these use the current seed policy, not the pre-repair input streams:

```bash
.venv-linux/bin/lrdbench validate \
  configs/suites/neural_nonstationary_lrd_classical_development_v2.yaml
.venv-linux/bin/lrdbench run \
  configs/suites/neural_nonstationary_lrd_classical_development_v2.yaml \
  --dry-run --no-plugins
.venv-linux/bin/python -m pytest \
  tests/unit/test_nonstationarity_classical_candidate.py -q -o addopts=''
```

The historical-index checker above does not validate this separate preflight JSON. Do not silently refresh its checksums after a source/manifest change: rerun the relevant checks and distinguish the new checkpoint.

## Post-repair seed-policy-3 checkpoint

[seed_policy_v3_preflight.json](seed_policy_v3_preflight.json) records the new source hashes, policy number, environment, validation/dry-run outputs and 24 post-repair input fingerprints alongside their earlier seeds/hashes. It verifies mapping-order invariance, global-seed sensitivity, cross-process determinism, related data paths and estimate-cache separation. All candidate IDs are preserved; all 24 candidate streams differ from the pre-repair snapshot.

The seed repair also preserves the assigned seed in contamination/preprocessing provenance, so downstream bootstrap does not silently use a fixed fallback. No signal-transform equation, historical model, frozen producer or original preflight record is rewritten. The generator qualification and 384-fit scientific-development panel remain unexecuted.

Focused regression command:

```bash
.venv-linux/bin/python -m pytest tests/unit/test_seed_canonicalization.py -q -o addopts=''
```

## Post-exact-ARFIMA and dual-RS qualification checkpoint

[exact_arfima_qualification_preflight.json](exact_arfima_qualification_preflight.json) records the updated checkpoint after upgrading `NonstationaryLRDGenerator` (`0.2.0`) to exact `davies_harte` ARFIMA(0,d,0) simulation and exact stationary AR(1) initialization and splitting `RS` into `RS::anis_lloyd` and `RS::raw` (`17` pipelines, `408` fit jobs across `24` candidate records). All `24/24` `record_id` values and `seed` values match `seed_policy_v3_preflight.json`, while little-endian `float64` signal SHA-256 digests reflect the exact ARFIMA/AR(1) simulation. The preserved pre-repair and seed-policy-3 preflight JSON files, LaTeX/PDF documents, historical `runs.csv`, and audited confirmation artefacts remain byte-identical; see [../mathematical_notes.md](../mathematical_notes.md) for mathematical scope. The full scientific-development panel remains unexecuted (`scientific_panel_executed: false`).

## Analysis boundary

No reanalysis of historical numerical results or benchmark-launch script is introduced here. Use the package runner once a new protocol is qualified; keep reusable algorithms under `src/lrdbench/` and canonical inputs under `configs/suites/`.

A future study-specific analysis must preserve attempt/failure denominators, distinguish native targets and representations, retain parent identities for paired correction comparisons, and report interval availability separately from coverage. It must not pool software smokes, pilots, repeated medium runs or the merged historical derivative as independent evidence. Learned-estimator training and OOD analysis need their own split and leakage checks.
