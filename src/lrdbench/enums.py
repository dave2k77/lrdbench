"""Enumerations defining benchmark modes, series source types, and metric directions."""

from __future__ import annotations

from enum import StrEnum


class BenchmarkMode(StrEnum):
    """Evaluation mode controlling record materialisation and metric admissibility."""

    GROUND_TRUTH = "ground_truth"
    STRESS_TEST = "stress_test"
    OBSERVATIONAL = "observational"


class SourceType(StrEnum):
    """Provenance classification of a benchmark time-series record."""

    SYNTHETIC = "synthetic"
    CONTAMINATED = "contaminated"
    PREPROCESSED = "preprocessed"
    OBSERVATIONAL = "observational"
    CUSTOM = "custom"


class OptimisationDirection(StrEnum):
    """Preferred optimisation direction when ranking scalar benchmark metrics."""

    MINIMISE = "minimise"
    MAXIMISE = "maximise"
