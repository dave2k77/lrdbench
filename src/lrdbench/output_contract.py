"""Loader and schema validator for the public lrdbench output CSV contract."""

from __future__ import annotations

import copy
import csv
import json
from importlib import resources
from pathlib import Path
from typing import Any


def _load_public_output_contract() -> dict[str, Any]:
    checkout_path = (
        Path(__file__).resolve().parents[2]
        / "configs"
        / "contracts"
        / "public_output_contract.json"
    )
    if checkout_path.is_file():
        return dict(json.loads(checkout_path.read_text(encoding="utf-8")))
    packaged = resources.files("lrdbench") / "configs" / "contracts" / "public_output_contract.json"
    return dict(json.loads(packaged.read_text(encoding="utf-8")))


PUBLIC_OUTPUT_CONTRACT: dict[str, Any] = _load_public_output_contract()
PUBLIC_OUTPUT_CONTRACT_VERSION: str = str(PUBLIC_OUTPUT_CONTRACT["contract_version"])


def public_output_contract() -> dict[str, Any]:
    """Return a deep copy of the active public output contract dictionary.

    Returns:
        Dictionary parsed from ``configs/contracts/public_output_contract.json``.
    """
    return copy.deepcopy(PUBLIC_OUTPUT_CONTRACT)


def required_output_files() -> tuple[str, ...]:
    """Return relative file paths mandatory in every compliant report directory.

    Returns:
        Tuple of summary and raw result-store relative paths.
    """
    required = PUBLIC_OUTPUT_CONTRACT["required_files"]
    return (*required["summary"], *required["raw_result_store"])


def validate_output_contract(run_root: str | Path) -> list[str]:
    """Validate that a report run directory satisfies the public output contract.

    Args:
        run_root: Root directory produced by a benchmark run.

    Returns:
        List of human-readable contract violation messages (empty if valid).
    """
    root = Path(run_root)
    errors: list[str] = []
    required_columns: dict[str, list[str]] = PUBLIC_OUTPUT_CONTRACT["required_columns"]

    for rel in required_output_files():
        path = root / rel
        if not path.is_file():
            errors.append(f"missing required file: {rel}")
            continue
        if rel.endswith(".csv"):
            errors.extend(_validate_csv_columns(path, rel, required_columns.get(rel, [])))

    for rel, columns in required_columns.items():
        if rel in required_output_files():
            continue
        path = root / rel
        if path.is_file():
            errors.extend(_validate_csv_columns(path, rel, columns))

    return errors


def _validate_csv_columns(path: Path, rel: str, required: list[str]) -> list[str]:
    if not required:
        return []
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
    except UnicodeDecodeError as exc:
        return [f"{rel}: cannot read CSV as UTF-8: {exc}"]
    if not header:
        return [f"{rel}: missing CSV header"]
    missing = [name for name in required if name not in header]
    if missing:
        return [f"{rel}: missing required columns: {', '.join(missing)}"]
    return []
