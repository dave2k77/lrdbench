# Reproducibility

`lrdbench` runs are intended to be reproducible from a manifest, package version, seed policy, and
input data.

For the completed manuscript experiment, use the [confirmation reproduction guide](confirmation_benchmark.md).
Its frozen producer/runtime and raw audit archive differ from the public CLI workflows below.
Rebuilding the manuscript from tracked summaries does not require rerunning that experiment.

## Minimal Reproduction Steps

From a clean clone or installed package:

```bash
lrdbench validate public_small_canonical_ground_truth
lrdbench run public_small_canonical_ground_truth
lrdbench validate-output reports/public_small/<run_id>
```

The run writes outputs under the manifest `report.export_root` and prints the generated `run_id`.
Use `lrdbench list-suites` to list packaged public suite names. In a source checkout, manifest file
paths under `configs/suites/` work as well.

## Seeds

The manifest `seeds.global_seed` controls synthetic record generation and benchmark-level
uncertainty defaults. Synthetic, stress, correction, training-data and observational records
now derive their provenance seeds using the shared policy below. The former ML-training and
observational helpers ignored the global seed; that limitation is fixed in policy 3 (released in `2.1.0`).
Changing an observational seed does not change the loaded observations, but can change downstream
bootstrap/resampling streams. Model-initialization parameters are a separate configuration.
Contamination and preprocessing records retain the assigned operator seed for downstream
resampling and cache identity; a caller-supplied `None` remains explicitly unseeded.

When a manifest includes an `uncertainty.seed`, benchmark-level bootstrap intervals use that value.
Otherwise they default to `seeds.global_seed`.

### Seed policy 3

`lrdbench.seeding.derive_seed` hashes the compact UTF-8 JSON frame
`["lrdbench-seed", 3, token((global_seed, *parts))]` with SHA-256, interprets the first four
digest bytes as an unsigned big-endian integer, and reduces modulo `2**31 - 1`.
JSON uses `ensure_ascii=True`, separators `(",", ":")` and no nonfinite values.

The recursive `token` encoding is:

- `None`: `["null"]`; Boolean: `["bool", value]`;
- integer: `["int", decimal_string]`; finite float: `["float", value.hex()]`;
- string: `["str", value]`;
- list/tuple: `["list", tokens]` / `["tuple", tokens]`, in original sequence order;
- mapping: `["map", [[key, token(value)], ...]]`, sorted by string key at every depth.

The global seed must be a Python integer, not a Boolean or coercible string/float. Supported
leaf values are Python `None`, `bool`, `int`, finite `float` and `str`; unsupported objects and
non-string mapping keys raise instead of falling back to a potentially unstable `repr`.
Containers must be acyclic. Mapping order is irrelevant, but numeric types, list versus tuple,
sequence order, caller namespaces, manifest IDs and observational path/index components remain
significant. This controls record-level streams, not every report's row order or timestamps.

Pinned example: `derive_seed(17, "suite", {"n": 128, "H": 0.7})` is `1986048962`.
The independently encoded frame has SHA-256
`7660b3c2ceeb258c3c2e60a2e7db313fe16e113e8f2e0d74114536ce17ceec33`.
These finite-range hashes are not collision-free IDs or proof of statistical independence;
check actual seed allocation when qualifying a large experiment.

Record/descendant IDs retain the old flat-parameter format, but recursively order nested
mapping values so parent IDs do not reintroduce key-order sensitivity into descendant seeds.
Existing saved IDs and frozen producers are not rewritten. Policy 3 deliberately changes
streams; retain the original producer for earlier results. The recorded policy number is
runtime metadata, not a way to select or emulate a legacy implementation through YAML.

## Caches

The optional `execution.estimate_cache_dir` stores portable RFC-8259 JSON serializations
(`estimate_<key>.json`, cache version `4`, no pickle execution model) of `EstimateResult` keyed by
record id, estimator name and target, specification/implementation versions, parameter schema,
record metadata and model signatures, signal hash, record seed, and cache revision. Synthetic and
estimation behavior changed across the `2.0.0` and `2.1.0` releases; preserve old outputs and
regenerate affected comparisons under an explicitly recorded revision.

For strict reproduction checks, either disable cache reads or use an empty cache directory:

```yaml
execution:
  cache_read: false
  cache_write: false
```

## Environment Capture

Each report writes `manifest/environment.json` with:

- run and manifest identifiers;
- Python executable and version;
- platform metadata;
- selected package versions;
- seed, execution, and uncertainty settings;
- the runtime `seed_derivation_version` (also recorded in ML training summaries).

Keep this file with generated reports when comparing runs.

## Version Pinning

For public comparisons, report at least:

- `lrdbench` version or Git commit;
- manifest file and `manifest_id`;
- Python version;
- dependency lockfile or environment export when available;
- generated `manifest/environment.json`;
- generated `artefacts/artefact_index.csv`.

The project has a stable public research release. Any change that affects public outputs must be
reflected in the changelog, migration notes, and output contract.

## Packaging Check

Before tagging a release candidate or stable public release, install the `build` and `twine`
tools and build into a fresh `dist` directory from the repository root:

```bash
python -m build
python -m twine check --strict dist/*
python scripts/check_dist.py dist
```

The default build produces a source distribution, then builds the wheel from that distribution.
The audit checks version consistency, metadata, the CLI entry point, licenses and configured
package assets. The source archive includes the documentation and both audit scripts.

Install the wheel in a clean virtual environment, then change to a temporary directory outside
the checkout before exercising the CLI. Use the absolute path to the built wheel:

```bash
python -m pip install /absolute/path/to/dist/lrdbench-VERSION-py3-none-any.whl
python -m pip check
lrdbench list-metrics
lrdbench validate public_small_canonical_ground_truth
lrdbench run smoke_ground_truth
lrdbench validate-output <result_store_printed_by_run>
```

Replace the wheel path and output path with actual values. This verifies that packaged assets
are available without help from the source checkout. Full research tests require the Git
checkout, including `benchmark_experiment`; that research archive is outside the package.

The GitHub `package` workflow runs distribution checks and installed-wheel smoke tests on
Python 3.11 and 3.12 for every push and pull request. See the
[release process](governance.md#release-process) for version tags and publishing behavior.
