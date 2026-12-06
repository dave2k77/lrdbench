"""Fractional Ornstein-Uhlenbeck (fOU) stationary mean-reverting process generator."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import numpy as np

from lrdbench.enums import SourceType
from lrdbench.generators._signal import simulate_fou
from lrdbench.interfaces import BaseGenerator
from lrdbench.schema import ProvenanceRecord, SeriesRecord, TruthSpec


class FOUGenerator(BaseGenerator):
    """Fractional Ornstein-Uhlenbeck benchmark generator.

    Declares ``hurst_scaling_proxy = H`` and companion ``timescale_tau = 1/(theta*dt)``.
    Note the finite-sample scaling crossover: over scales ``s << tau`` the process resembles
    fractional Brownian motion paths (spectrum ``S(w) ~ w^(-(2H+1))``), whereas over
    ``s >> tau`` mean reversion induces stationary fGn-like increments/damping
    (``S(w) ~ w^(1-2H)``) with algebraic covariance tail ``~ k^(2H-2)`` for ``H != 0.5``
    (Cheridito, Kawaguchi & Maejima 2003).
    """

    @property
    def family(self) -> str:
        """Generator family key (``'fOU'``)."""
        return "fOU"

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
        """Generate a stationary fOU series declaring Hurst and ``timescale_tau`` truths.

        Args:
            record_id: Deterministic record identifier.
            params: Generator parameters (``n``, ``H``, ``theta``, optional ``sigma``,
                ``dt``, ``burnin``, ``method``).
            seed: Deterministic RNG seed.
            manifest_id: Manifest identifier for provenance tracking.

        Returns:
            Populated :class:`SeriesRecord`.
        """
        n = int(params["n"])
        hurst = float(params["H"])
        theta = float(params["theta"])
        sigma = float(params.get("sigma", 1.0))
        dt = float(params.get("dt", 1.0))
        burnin = int(params["burnin"]) if params.get("burnin") is not None else None
        method = str(params.get("method", "exact_continuous"))
        rng = np.random.default_rng(seed)
        x = simulate_fou(
            n,
            hurst,
            theta,
            rng,
            sigma=sigma,
            dt=dt,
            burnin=burnin,
            method=method,
        )
        truth = TruthSpec(
            process_family=self.family,
            generating_params=dict(params),
            target_estimand="hurst_scaling_proxy",
            target_value=hurst,
            validity_domain={
                "theta": theta,
                "dt": dt,
                "burnin": burnin,
                "method": method,
            },
            notes=(
                "Fractional Ornstein-Uhlenbeck process driven by fGn increments. The declared "
                "target is the driving Hurst scaling proxy; mean reversion induces a crossover "
                "around tau = 1/(theta*dt) from local path scaling (s << tau) to asymptotic "
                "stationary damping (s >> tau, Cheridito et al. 2003 algebraic tail k^(2H-2))."
            ),
        )
        # Companion truth: the mean-reversion timescale in samples. The discrete
        # scheme uses rho = exp(-theta*dt) (see simulate_fou), so the ACF of the
        # OU part decays as rho^k = exp(-k / tau) with tau = 1/(theta*dt). This is
        # exact only for H = 0.5 (plain OU, single-exponential ACF); for H != 0.5
        # the fGn-coloured innovations induce Cheridito et al. (2003) algebraic
        # tail decay ~ k^(2H-2), making the exponential fit approximate.
        tau_samples = 1.0 / (theta * dt)
        tau_note = "tau = 1/(theta*dt) samples (mean reversion)"
        if abs(hurst - 0.5) > 1e-9:
            tau_note += "; approximate for H != 0.5 (algebraic tail ~ k^(2H-2) per Cheridito et al. 2003)"
        additional_truths = (
            TruthSpec(
                process_family=self.family,
                generating_params=dict(params),
                target_estimand="timescale_tau",
                target_value=tau_samples,
                validity_domain={"theta": theta, "dt": dt, "H": hurst},
                notes=tau_note,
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
            "theta": theta,
            "sigma": sigma,
            "dt": dt,
            "simulation_method": method,
        }
        if burnin is not None:
            ann["burnin"] = burnin
        return SeriesRecord(
            record_id=record_id,
            values=x,
            time_axis=None,
            sampling_rate=None,
            source_type=SourceType.SYNTHETIC,
            source_name="fOU",
            truth=truth,
            additional_truths=additional_truths,
            annotations=ann,
            provenance=prov,
        )
