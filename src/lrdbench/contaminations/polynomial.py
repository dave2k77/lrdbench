"""Deterministic polynomial trend contamination operator."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from lrdbench.contaminations._common import build_contaminated_series
from lrdbench.interfaces import BaseContamination
from lrdbench.schema import SeriesRecord


class PolynomialTrendContamination(BaseContamination):
    """Superimpose a centred standardised polynomial drift onto a series."""

    VERSION = "0.1.0"

    @property
    def name(self) -> str:
        """Registry identifier for polynomial trend contamination."""
        return "polynomial_trend"

    @property
    def family(self) -> str:
        """Broad contamination family (``'trend'``)."""
        return "trend"

    @property
    def version(self) -> str:
        """Implementation version string."""
        return self.VERSION

    def apply(
        self,
        record: SeriesRecord,
        *,
        params: Mapping[str, Any],
        seed: int | None,
        manifest_id: str | None,
        new_record_id: str,
    ) -> SeriesRecord:
        """Add a standardised polynomial trend of degree ``order`` to ``record.values``.

        Args:
            record: Clean input :class:`SeriesRecord`.
            params: Operator parameters (integer ``order >= 1`` and finite ``strength``).
            seed: Unused RNG seed recorded for provenance uniformity.
            manifest_id: Manifest identifier for provenance tracking.
            new_record_id: Identifier assigned to the contaminated record.

        Returns:
            Contaminated :class:`SeriesRecord`.

        Raises:
            ValueError: If ``order`` is invalid/boolean or ``strength`` is non-finite.
        """
        _ = seed
        x = np.asarray(record.values, dtype=float)
        n = x.size
        raw_order = params["order"]
        if isinstance(raw_order, bool):
            raise ValueError("polynomial_trend order must be an integer >= 1")
        order = int(raw_order)
        if order != raw_order or order < 1:
            raise ValueError("polynomial_trend order must be an integer >= 1")
        strength = float(params["strength"])
        if not np.isfinite(strength):
            raise ValueError("polynomial_trend strength must be finite")
        t = np.linspace(-1.0, 1.0, n, dtype=float)
        trend = np.zeros_like(t, dtype=float)
        for k in range(1, order + 1):
            trend = trend + t**k
        trend = trend - float(np.mean(trend))
        scale = float(np.std(x)) + 1e-12
        x2 = x + strength * scale * (trend / (float(np.std(trend)) + 1e-12))
        return build_contaminated_series(
            record,
            new_record_id=new_record_id,
            values=x2,
            manifest_id=manifest_id,
            op_name=self.name,
            op_family=self.family,
            op_params=params,
            op_version=self.version,
            seed=seed,
        )
