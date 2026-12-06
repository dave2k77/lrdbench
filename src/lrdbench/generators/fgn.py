"""Fractional Gaussian noise (fGn) synthetic generator with multi-estimand truths."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import numpy as np

from lrdbench.enums import SourceType
from lrdbench.generators._signal import GAUSSIAN_COVARIANCE_JITTER, simulate_fgn
from lrdbench.interfaces import BaseGenerator
from lrdbench.schema import ProvenanceRecord, SeriesRecord, TruthSpec


class FGNGenerator(BaseGenerator):
    """Benchmark generator for stationary fractional Gaussian noise increments."""

    @property
    def family(self) -> str:
        """Generator family key (``'fGn'``)."""
        return "fGn"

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
        """Generate an fGn series with primary Hurst and companion spectral/class truths.

        Args:
            record_id: Deterministic record identifier.
            params: Generator parameters (``n``, ``H``, optional ``sigma``, ``method``).
            seed: Deterministic RNG seed.
            manifest_id: Manifest identifier for provenance tracking.

        Returns:
            Populated :class:`SeriesRecord`.
        """
        n = int(params["n"])
        hurst = float(params["H"])
        sigma = float(params.get("sigma", 1.0))
        method = str(params.get("method", "davies_harte"))
        rng = np.random.default_rng(seed)
        x = simulate_fgn(n, hurst, rng, sigma=sigma, method=method)
        truth = TruthSpec(
            process_family=self.family,
            generating_params=dict(params),
            target_estimand="hurst_scaling_proxy",
            target_value=hurst,
            notes=None,
        )
        # Companion truths on the same realisation. For fGn the low-frequency
        # spectral slope satisfies beta = 2H - 1 (S(f) ~ f^(-beta)); the ACF
        # decays as a power law, so there is no finite exponential timescale.
        additional_truths = (
            TruthSpec(
                process_family=self.family,
                generating_params=dict(params),
                target_estimand="spectral_exponent_beta",
                target_value=2.0 * hurst - 1.0,
                notes="beta = 2H - 1 for fGn",
            ),
            TruthSpec(
                process_family=self.family,
                generating_params=dict(params),
                target_estimand="timescale_tau",
                target_value=None,
                notes="no finite timescale (power-law ACF)",
            ),
            TruthSpec(
                process_family=self.family,
                generating_params=dict(params),
                target_estimand="lrd_class",
                target_value=1.0 if hurst > 0.5 else 0.0,
                notes="LRD iff H > 0.5 (H = 0.5 is the short-memory null)",
            ),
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
            "sigma_interpretation": "increment_standard_deviation_before_jitter",
        }
        return SeriesRecord(
            record_id=record_id,
            values=x,
            time_axis=None,
            sampling_rate=None,
            source_type=SourceType.SYNTHETIC,
            source_name="fGn",
            truth=truth,
            additional_truths=additional_truths,
            annotations=ann,
            provenance=prov,
        )
