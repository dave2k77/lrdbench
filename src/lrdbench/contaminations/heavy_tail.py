"""Additive heavy-tailed Student-t noise contamination operator."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy import stats

from lrdbench.contaminations._common import build_contaminated_series
from lrdbench.interfaces import BaseContamination
from lrdbench.schema import SeriesRecord


class HeavyTailNoiseContamination(BaseContamination):
    """Additive Student-t noise calibrated by realized or theoretical standard deviation.

    With default ``normalization="realized_std"`` and ``center=False``, each finite-sample
    draw is divided by its empirical sample standard deviation so the realized noise-to-signal
    ratio equals ``scale`` even for infinite-variance ``df <= 2``. With
    ``normalization="theoretical_std"`` (requiring ``df > 2``), draws are normalized by the
    population standard deviation ``sqrt(df / (df - 2))``, preserving true heavy-tailed
    variance spikes across realizations.
    """

    VERSION = "0.1.0"

    @property
    def name(self) -> str:
        """Registry identifier for heavy-tail additive noise."""
        return "heavy_tail_noise"

    @property
    def family(self) -> str:
        """Broad contamination family (``'heavy_tail'``)."""
        return "heavy_tail"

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
        """Add calibrated Student-t noise to ``record.values``.

        Args:
            record: Clean input :class:`SeriesRecord`.
            params: Operator parameters (``scale``, ``df``/``alpha``, ``normalization``, ``center``).
            seed: Deterministic RNG seed.
            manifest_id: Manifest identifier for provenance tracking.
            new_record_id: Identifier assigned to the contaminated record.

        Returns:
            Contaminated :class:`SeriesRecord`.

        Raises:
            ValueError: If ``df``, ``scale``, or ``normalization`` parameters are invalid.
        """
        x = np.asarray(record.values, dtype=float)
        df = float(params.get("df", params.get("alpha", 5.0)))
        scale = float(params["scale"])
        normalization = str(params.get("normalization", "realized_std"))
        center = bool(params.get("center", False))
        if not np.isfinite(df) or df <= 0.0:
            raise ValueError("heavy_tail_noise requires finite df > 0")
        if not np.isfinite(scale) or scale < 0.0:
            raise ValueError("heavy_tail_noise requires finite scale >= 0")
        if normalization == "theoretical_std" and df <= 2.0:
            raise ValueError("heavy_tail_noise theoretical_std normalization requires df > 2")
        if normalization not in {"realized_std", "theoretical_std"}:
            raise ValueError(f"unknown heavy_tail_noise normalization: {normalization!r}")
        rng = np.random.default_rng(seed)
        noise = stats.t.rvs(df, size=x.size, random_state=rng)
        if center:
            noise = noise - float(np.mean(noise))
        if normalization == "realized_std":
            noise = noise / (float(np.std(noise)) + 1e-12)
        else:
            noise = noise / math.sqrt(df / (df - 2.0))
        s = float(np.std(x)) + 1e-12
        x2 = x + scale * s * noise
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
