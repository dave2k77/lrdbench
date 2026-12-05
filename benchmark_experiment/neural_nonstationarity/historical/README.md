# Historical nonstationarity material

These are navigation links to preserved originals, not newly endorsed findings. Return to the [experiment entry point](../README.md) for the current organisational status and [qualification plan](../protocol.tex). No originals were moved, rewritten or duplicated during this pass.

## Dated design, implementation and interpretation

- [Signal-model notes](../../../synthesis/nonstationarity-lrd-signal-model.md).
- [Simulation scheme](../../../synthesis/nonstationarity-lrd-simulation-scheme.md).
- [Mathematical report draft](../../../synthesis/nonstationarity-lrd-mathematical-report-draft.md).
- [Experiment-results notes](../../../synthesis/nonstationarity-lrd-experiment-results.md).
- [CLI handoff](../../../synthesis/lrdbench-nonstationary-lrd-cli-handoff.md).
- [Mini research report](../../../nonstationarity-lrd-mini-research-report.md).
- [Supervisor slide source](../../../slides/nonstationarity-supervisor-deck.tex).

These records can contain superseded estimator assumptions, historical rankings, paths and workstation commands. Their theoretical or empirical claims require source- and version-specific checking before reuse; their presence is not evidence that the next experiment is qualified.

## Legacy helpers

- [Workbook runner](../../../tools/run-nonstationary-lrd-benchmark.py).
- [Notebook generator](../../../tools/create-nonstationarity-lrd-notebook.py).
- [Stress-notebook generator](../../../tools/create-nonstationarity-lrd-stress-notebook.py).

The workbook runner's `--help` fails in the active checkout because its `nonstationary_lrd_benchmark` workbook module is missing. The notebook generators also assume the older workbook layout. Treat these as historical helper code, not the canonical launcher; use the current package CLI after qualification. Read-only source directories have not had their permissions changed.

## Runs and the merged derivative

The [run index](../runs.csv) contains native run identities only. It resolves retained ML runs in the active checkout and deleted classical/correction run locations in the [recovery reports tree](../../../../lrdbench-pre-sync-20261110/reports/). Recovery material is not another current result source.

The separately named `neural_nonstationary_lrd_classical_medium_CORRECTED` directory contains a merged derivative, not a native run with its own environment record and run ID:

- [Historical derivative estimates](../../../../lrdbench-pre-sync-20261110/reports/neural_nonstationary_lrd_classical_medium_CORRECTED/estimates.csv).
- [Historical derivative metrics](../../../../lrdbench-pre-sync-20261110/reports/neural_nonstationary_lrd_classical_medium_CORRECTED/metrics.csv).

It is deliberately not assigned an invented run ID or counted as an additional independent experiment. The `CORRECTED` label does not establish post-repair validity. Establish its exact lineage and scientific applicability before any reuse.

The [completed classical cleanup manifest](../../../../../archive/benchmarking/classical-cleanup-2026-11-16/DELETION_MANIFEST.json) records the earlier deletions, original locations and preservation checks. This experiment-hub pass does not reverse that cleanup or reopen the unrelated pending Windows-tool archival.
