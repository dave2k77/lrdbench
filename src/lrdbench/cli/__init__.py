"""Command-line package exposing the ``lrdbench`` CLI entry point."""

from __future__ import annotations

from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``lrdbench`` CLI with optional argument vector.

    Args:
        argv: Optional command-line arguments; uses ``sys.argv`` when ``None``.

    Returns:
        Process exit status code (``0`` on success, non-zero on error).
    """
    from lrdbench.cli.main import main as _main

    return _main(list(argv) if argv is not None else None)


__all__ = ["main"]
