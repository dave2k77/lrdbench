"""Fractional Brownian motion (fBm) synthetic path generator."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import numpy as np

from lrdbench.enums import SourceType
from lrdbench.generators._signal import GAUSSIAN_COVARIANCE_JITTER, simulate_fbm
from lrdbench.interfaces import BaseGenerator
from lrdbench.schema import ProvenanceRecord, SeriesRecord, TruthSpec


class FBMGenerator(BaseGenerator):
    """Benchmark generator for cumulative fractional Brownian motion paths."""

    @property
    def family(self) -> str:
        """Generator family key (``'fBm'``)."""
        return "fBm"

    @property
    def version(self) -> str:
        """Implementation version string."""
        return "0.3.0"

    def generate(
        self,
        *,
        record_id: str,
        params: Mapping[str, Any],
        seed: int | None,
        manifest_id: str | None,
    ) -> SeriesRecord:
        """Generate a fractional Brownian motion path with ``B(0) = 0``.

        Args:
            record_id: Deterministic record identifier.
            params: Generator parameters (``n``, ``H``, optional ``sigma``, ``method``).
            seed: Deterministic RNG seed.
            manifest_id: Manifest identifier for provenance tracking.

        Returns:
            Populated :class:`SeriesRecord` targeting ``hurst_scaling_proxy``.
        """
        n = int(params["n"])
        hurst = float(params["H"])
        sigma = float(params.get("sigma", 1.0))
        method = str(params.get("method", "davies_harte"))
        rng = np.random.default_rng(seed)
        x = simulate_fbm(n, hurst, rng, sigma=sigma, method=method)
        truth = TruthSpec(
            process_family=self.family,
            generating_params=dict(params),
            target_estimand="hurst_scaling_proxy",
            target_value=hurst,
            notes="fBm Hurst parameter H for self-similarity exponent.",
        )
        prov = ProvenanceRecord(
            record_id=record_id,
            parent_id=None,
            manifest_id=manifest_id,
            created_at=datetime.now(UTC).isoformat(),
            source_version=self.version,
            software_version=None,
            git_commit=None,
            seed=seed,
        )
        ann: dict[str, Any] = {
            "process_family": self.family,
            "n": n,
            "H": hurst,
            "sigma": sigma,
            "simulation_method": method,
            "covariance_diagonal_jitter": GAUSSIAN_COVARIANCE_JITTER if method == "cholesky" else 0.0,
            "sigma_interpretation": "unit_increment_standard_deviation_before_jitter",
        }
        return SeriesRecord(
            record_id=record_id,
            values=x,
            time_axis=None,
            sampling_rate=None,
            source_type=SourceType.SYNTHETIC,
            source_name="fBm",
            truth=truth,
            annotations=ann,
            provenance=prov,
        )
