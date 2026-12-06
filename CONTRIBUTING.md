# Contributing

Pull requests are welcome. Please keep changes focused and match the existing style in the files you touch.

## Agent-assisted contributions

Shared guidance for coding agents lives in [`AGENTS.md`](AGENTS.md). Keep project instructions
and filenames independent of the agent or vendor used. Commit attribution belongs to human
contributors: do not add AI tools, models, or vendors as authors, co-authors, or project
contributors, and preserve existing human attribution.

Contributors can enable the repository's commit-attribution hooks locally with:

```bash
git config core.hooksPath .githooks
```

Pull requests and pushes are also checked by the automated `attribution` GitHub Actions workflow.

## Quick start for contributors

1. **Install in editable mode with dev dependencies:**
   ```bash
   pip install -e ".[test,dev,docs,reports]"
   ```

   Use `pip install -e ".[all]"` only when you also need the heavier data-driven dependencies
   (`scikit-learn` and `torch`).

2. **Read the architecture overview:**
   [`docs/architecture.md`](docs/architecture.md) explains the benchmark loop, key modules, and how to add generators, contaminations, and estimators.

3. **Follow the estimator guide if needed:**
   [`docs/adding_estimators.md`](docs/adding_estimators.md) shows the shortest path for enrolling a new estimator.

4. **Run validation before submitting:**
   ```bash
   python -m ruff check .
   python -m pytest
   python -m mkdocs build --strict
   python -m build
   ```

5. **Verify smoke output (for packaging or CLI changes):**
   ```bash
   lrdbench list-suites
   lrdbench run smoke_ground_truth --dry-run
   lrdbench run smoke_ground_truth
   lrdbench validate-output reports/<run_id>
   ```

If you are working in a minimal environment without `pytest-cov`, use
`python -m pytest -q -o addopts=''` for a no-coverage smoke check. Full submissions should still
run the default `python -m pytest` after installing the `test` extra.

## Linux development environment

Linux is the active local environment. The copied Windows `.venv` and legacy
release-packaging script have been archived outside the checkout; keep those
historical copies intact. Windows helpers in read-only `tools/` directories await
permission to move. See the workspace's `archive/benchmarking/windows-2026-11-16/README.md`
for the move manifest and restoration paths. Public cross-platform compatibility
notes below do not change the local Linux default.
From the repository root, the Python 3.12 / Linux x86_64 development snapshot is:

```bash
uv venv --python 3.12 .venv-linux
uv pip install --python .venv-linux/bin/python --torch-backend cu128 \
  -r requirements-linux-development.txt -e ".[all,notebooks]"
source .venv-linux/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
python -m pip check
```

Only create the environment on first setup; activate the existing one on later
sessions. The snapshot includes scientific libraries, reporting/Parquet, ML/NN,
notebooks, tests, lint/type checking, documentation/build tools, and the
`python-docx`, `lxml` and `pypdf` manuscript dependencies. CUDA 12.8 wheels require
a compatible NVIDIA driver; CPU-only machines should resolve a separate snapshot
using `--torch-backend cpu` rather than reuse the CUDA-specific pins.

For background jobs or external task runners, pass `.venv-linux/bin/python`
explicitly and set the numerical thread variables in that process: do not assume
they inherit an interactive shell's activation. The general benchmark CLI's
`--dry-run` materializes inputs but does not fit estimators; preview small suites
first.

LaTeX compilation is separate from the Python requirements. This local setup uses
Tectonic 0.17.0 in `.venv-linux/bin/tectonic`; it is not installed by pip. The
official `tectonic-0.17.0-x86_64-unknown-linux-musl.tar.gz` release archive has
SHA-256 `8533d07f9ccbd7a65824b9e0459041bca34af1eb33daba48f59215593753a3b7`.
Obtain it from the [official release](https://github.com/tectonic-typesetting/tectonic/releases/tag/tectonic%400.17.0),
verify the checksum before unpacking, and use `tectonic --outdir <fresh-build-dir>
<source.tex>`. First use downloads TeX support files into its user cache. This is
not a full TeX Live installation and does not provide `pdflatex` or `latexmk`.

This is a **development environment, not the frozen confirmation runtime**.
Do not change the production environment/source guards to make a historical run
resume here. Exact reproduction or a new Linux confirmation requires the
separate qualification described in the [confirmation guide](docs/confirmation_benchmark.md).

## Windows notes

- **Line endings** are governed by `.gitattributes` (text files are LF, `*.ps1`/`*.bat`/`*.cmd`
  are CRLF). Leave Git's `core.autocrlf` unset or `false`; the attributes take precedence, so no
  per-file configuration is needed.
- **Long paths:** some bundled fixtures (e.g. under
  `configs/suites/data/openneuro_ds002691_pilot/csv/`) have long filenames. Cloning into a deep
  directory can hit Windows' 260-character `MAX_PATH` limit and fail checkout with
  `Filename too long`. Enable long-path support once:
  ```bash
  git config --global core.longpaths true
  ```
  (You may also need to enable long paths in Windows itself via the
  `LongPathsEnabled` policy.) Cloning into a short path such as `C:\src\lrdbench` also avoids this.

## Checklists and policies

Review documentation in the same pull request as code, configuration or research changes.
Use the PR template's documentation-impact section and the
[maintenance checklist](docs/contributor_checklist.md#documentation-maintenance) to identify
affected guides. Prefer links to authoritative settings and result packages over duplicated
counts or defaults. The strict documentation build runs for every push and pull request;
reviewers must still check that the prose matches the behavior and evidence.

- [`docs/contributor_checklist.md`](docs/contributor_checklist.md) — pre-submission checklist for estimators, outputs, and validation.
- [`docs/estimator_contract.md`](docs/estimator_contract.md) — formal contract every estimator must satisfy.
- [`docs/third_party_estimators.md`](docs/third_party_estimators.md) — how to register estimators without modifying the core package.
- [`docs/leaderboard_submission_policy.md`](docs/leaderboard_submission_policy.md) — rules for public leaderboard entries.

## Getting help

If you are unsure whether a change fits the project scope, open a [GitHub issue](https://github.com/dave2k77/lrdbench/issues) first. For common errors during development, see [`docs/faq.md`](docs/faq.md).
