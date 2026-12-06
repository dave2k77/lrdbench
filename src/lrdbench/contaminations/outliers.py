"""Random symmetric impulse-outlier contamination operator."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from lrdbench.contaminations._common import build_contaminated_series
from lrdbench.interfaces import BaseContamination
from lrdbench.schema import SeriesRecord


class OutliersContamination(BaseContamination):
    """Inject sparse bipolar additive spikes scaled by clean signal dispersion."""

    VERSION = "0.2.0"

    @property
    def name(self) -> str:
        """Registry identifier for impulsive outlier contamination."""
        return "outliers"

    @property
    def family(self) -> str:
        """Broad contamination family (``'impulsive'``)."""
        return "impulsive"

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
        """Add symmetric impulse outliers to randomly selected samples.

        Args:
            record: Clean input :class:`SeriesRecord`.
            params: Operator parameters containing ``rate`` in ``[0, 1]`` and ``amplitude``.
            seed: Deterministic RNG seed for spike indices and signs.
            manifest_id: Manifest identifier for provenance tracking.
            new_record_id: Identifier assigned to the contaminated record.

        Returns:
            Contaminated :class:`SeriesRecord`.

        Raises:
            ValueError: If ``rate`` lies outside ``[0, 1]`` or ``amplitude`` is non-finite.
        """
        x = np.asarray(record.values, dtype=float)
        n = x.size
        rate = float(params["rate"])
        amplitude = float(params["amplitude"])
        if not 0.0 <= rate <= 1.0 or not np.isfinite(amplitude):
            raise ValueError("outliers requires 0 <= rate <= 1 and finite amplitude")
        rng = np.random.default_rng(seed)
        x2 = x.copy()
        k = max(1, int(round(rate * n))) if rate > 0 and n > 0 else 0
        idx = rng.choice(n, size=k, replace=False)
        scale = float(np.std(x)) + 1e-12
        signs = rng.choice([-1.0, 1.0], size=k)
        x2[idx] = x2[idx] + signs * amplitude * scale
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
