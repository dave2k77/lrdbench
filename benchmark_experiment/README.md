# Classical-estimator benchmark

## Current evidence — audited confirmation

Current sources are the [confirmation guide](../docs/confirmation_benchmark.md),
[verified findings](remediation/confirmation-results.md), and
[canonical audited exports](remediation/confirmation_audit/results/).
The experiment was independently audited on 7 September 2026. Its run identity is
`43d0a7f75c8afab6d32ab6fd1f2ff8db49cca59e36971e2b74404173f4cbfcf2`.

The [frozen design](remediation/protocol-v1/) separates clean accuracy,
latent-clean recovery under contamination and clean interval coverage.
Public-suite defaults and pre-repair outputs are not interchangeable with these
results, and the experiment does not establish a universal ranking.

The newer Linux smoke runs verify software operation only; they are not a new
scientific benchmark. The `CORRECTED` name on a loose table export is not evidence
of a later validated experiment. Run identities and audit provenance establish
which results are current, not directory modification times or names.

## Separate experiment — nonstationary LRD

The [nonstationarity experiment home](neural_nonstationarity/README.md) links its
existing configurations, implementation and historical sources. Its
[run index](neural_nonstationarity/runs.csv) distinguishes retained ML outputs
from recovery-only classical/correction runs; all entries are historical
pre-repair results, not a new validated study. The
[editable qualification plan](neural_nonstationarity/protocol.tex) records the
gates before a separately versioned experiment. This organisation does not
change the frozen confirmation or move existing configurations and results.

## Historical workstation campaign — not current evidence

Everything below describes the older May–July campaign produced before the
classical-estimator repairs. Its rankings, saturation account, uncertainty and
EEG-validation interpretations are not current confirmation findings.
The protected compact tables remain only as audit/history inputs. Local obsolete
report/cache cleanup is recorded in the workspace's
`archive/benchmarking/classical-cleanup-2026-11-16/DELETION_MANIFEST.json`;
the pre-sync checkout is recovery material, not another current result source.

### Historical contents

- `neural_classical_estimator_benchmark_spec.md`: full benchmark design and
  supervisory-committee-facing specification.
- `neural_classical_workstation_analysis.md`: interpretation of the completed
  workstation ground-truth and stress runs.
- `results/neural_classical_workstation/`: compact public result tables derived
  from the completed runs.
- `results/neural_observational_fixture/`: compact truth-free summaries from
  the first clean observational-mode workflow rehearsal.
- `results/openneuro_ds002691_pilot/`: compact truth-free summaries from the
  first real open-data EEG observational pilot.
- `../configs/suites/neural_classical_workstation_ground_truth.yaml`: exact
  ground-truth manifest.
- `../configs/suites/neural_classical_workstation_stress.yaml`: exact stress
  manifest.
- `../configs/suites/neural_observational_fixture.yaml`: exact observational
  fixture manifest.
- `../configs/suites/openneuro_ds002691_pilot.yaml`: exact OpenNeuro EEG
  observational pilot manifest.

Full row-level outputs are intentionally not tracked in git because several
report tables are hundreds of MB. Publish those as release/archive artifacts and
link them from the result page.

### Historical completed runs

| Run | Mode | Run ID | Manifest |
| --- | --- | --- | --- |
| Ground truth | `ground_truth` | `2800af31-ae35-4d12-af1d-dd5f4ed17223` | `neural_classical_workstation_ground_truth_v1` |
| Stress | `stress_test` | `5357f529-6c14-40e8-b3ad-027cd06539a8` | `neural_classical_workstation_stress_v1` |
| Observational fixture | `observational` | `8e08181f-7f9c-40a8-be83-e8c1c0c5424c` | `neural_observational_fixture_v1` |
| OpenNeuro EEG pilot | `observational` | `3762d43d-5610-4ce2-a931-bf11aac9317a` | `openneuro_ds002691_pilot_v1` |

The stress run evaluates 3,200 records and 48,000 estimator fits. The
ground-truth run evaluates 160 clean fGn records and 2,400 estimator fits. The
observational fixture evaluates 8 no-truth neural-like CSV records and 120
estimator fits, preserving subject/session/channel/condition metadata and QC
summaries. The OpenNeuro pilot evaluates 16 truth-free records from four
subjects and four EEG channels in the CC0 `ds002691` internal-attention dataset,
using 10-second windows and 192 estimator fits.

### Superseded findings

The old headline claims have been removed from this entry point. Their
disposition is documented in the
[claim-replacement ledger](remediation/confirmation_audit/results/draft_claim_ledger.csv).
The original version of this README is preserved with the cleanup record.

### Historical public-table export command

The following records the old Windows workflow. It requires the historical
report directories in the recovery checkout; it is not a command for producing
the audited confirmation or a current Linux benchmark.

```powershell
.\.venv\Scripts\python.exe scripts\export_public_benchmark_results.py `
  --ground-truth reports\neural_classical_workstation\2800af31-ae35-4d12-af1d-dd5f4ed17223 `
  --stress reports\neural_classical_workstation\5357f529-6c14-40e8-b3ad-027cd06539a8 `
  --output benchmark_experiment\results\neural_classical_workstation
```

### Historical publication recommendation

Track the documentation, manifests, and compact tables in git. Publish full raw
reports as GitHub Release assets or an archival record such as Zenodo. If the
release is archived with Zenodo, cite the DOI in this directory and in the main
project README.
