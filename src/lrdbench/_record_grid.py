"""Shared parameter-grid expansion and deterministic synthetic record materialisation."""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from lrdbench.registries import ContaminationRegistry, GeneratorRegistry
from lrdbench.schema import SeriesRecord
from lrdbench.seeding import canonical_parameter_items
from lrdbench.seeding import derive_seed as _stable_seed


def expand_param_grid(params: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Expand scalar/list parameter mappings via Cartesian product in key declaration order.

    Args:
        params: Parameter mapping where list values expand across Cartesian combinations.

    Returns:
        List of concrete scalar parameter dictionaries.
    """
    p = dict(params or {})
    if not p:
        return [{}]
    keys = list(p)
    val_lists: list[list[Any]] = []
    for k in keys:
        v = p[k]
        val_lists.append(v if isinstance(v, list) else [v])
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*val_lists)]


def expand_generator_grid(
    source: Mapping[str, Any],
    *,
    validate_arfima: bool = False,
    error_context: str = "runner",
) -> list[tuple[str, dict[str, Any], int]]:
    """Expand a ``generator_grid`` source specification into ``(family, params, rep)`` tuples.

    Args:
        source: Parsed manifest ``source`` or ``ml_training.source`` mapping.
        validate_arfima: Enforce ``p == 0 and q == 0`` for ARFIMA when ``True``.
        error_context: Context label included in validation error messages.

    Returns:
        Ordered list of ``(family, params_dict, replicate_index)`` tuples.

    Raises:
        ValueError: If ``source['type']`` is not ``'generator_grid'`` or ARFIMA
            orders exceed ``(0, d, 0)`` under ``validate_arfima=True``.
    """
    if source.get("type") != "generator_grid":
        if error_context == "ml_training":
            raise ValueError("ml_training.source.type must be generator_grid")
        raise ValueError(f"{error_context} only supports source.type == generator_grid")
    out: list[tuple[str, dict[str, Any], int]] = []
    for block in source["generators"]:
        family = str(block["family"])
        reps = int(block.get("replicates", 1))
        for pdict in expand_param_grid(dict(block["params"])):
            if validate_arfima and family.upper() == "ARFIMA":
                p_ord = int(pdict.get("p", 0))
                q_ord = int(pdict.get("q", 0))
                if p_ord != 0 or q_ord != 0:
                    raise ValueError("ARFIMA generator supports only (0,d,0) in this release")
            for rep in range(reps):
                out.append((family, pdict, rep))
    return out


def expand_operator_grid(
    operator_spec: Mapping[str, Any] | None,
) -> list[tuple[str, dict[str, Any]]]:
    """Expand a contamination or preprocessing ``operators`` specification list.

    Args:
        operator_spec: Mapping containing an optional ``operators`` sequence.

    Returns:
        List of ``(operator_name, operator_params)`` pairs.
    """
    out: list[tuple[str, dict[str, Any]]] = []
    for block in dict(operator_spec or {}).get("operators", []):
        name = str(block["name"])
        for pdict in expand_param_grid(block.get("params")):
            out.append((name, pdict))
    return out


def synthetic_record_id(
    manifest_id: str,
    family: str,
    params: Mapping[str, Any],
    rep: int,
    *,
    prefix: str = "",
) -> str:
    """Deterministic short SHA-1 record identifier for a clean synthetic realisation.

    Args:
        manifest_id: Manifest identifier.
        family: Generator family name.
        params: Concrete parameter dictionary.
        rep: Replicate index.
        prefix: Optional namespace prefix (e.g. ``'ml_train'``).

    Returns:
        20-character lowercase hexadecimal SHA-1 prefix.
    """
    body = f"{manifest_id}|{family}|{canonical_parameter_items(params)}|{rep}"
    key = f"{prefix}|{body}" if prefix else body
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]


def contaminated_record_id(
    manifest_id: str,
    parent_id: str,
    op_name: str,
    op_params: Mapping[str, Any],
    *,
    prefix: str = "",
) -> str:
    """Deterministic short SHA-1 record identifier for a contaminated child record.

    Args:
        manifest_id: Manifest identifier.
        parent_id: Identifier of the clean parent record.
        op_name: Contamination operator name.
        op_params: Concrete operator parameter dictionary.
        prefix: Optional namespace prefix (e.g. ``'ml_train'``).

    Returns:
        20-character lowercase hexadecimal SHA-1 prefix.
    """
    body = f"{manifest_id}|{parent_id}|{op_name}|{canonical_parameter_items(op_params)}"
    key = f"{prefix}|{body}" if prefix else body
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]


def materialise_synthetic_records(
    *,
    manifest_id: str,
    source_spec: Mapping[str, Any],
    generators: GeneratorRegistry,
    global_seed: int,
    validate_arfima: bool = False,
    error_context: str = "runner",
    id_prefix: str = "",
    seed_scope: tuple[str, ...] = (),
    contaminations: ContaminationRegistry | None = None,
    contamination_spec: Mapping[str, Any] | None = None,
    include_clean: bool = True,
    contam_seed_tag: str = "contam",
    role_key: str | None = None,
    annotate_stress: bool = False,
) -> list[SeriesRecord]:
    """Generate clean and optional contaminated child :class:`SeriesRecord` objects.

    Args:
        manifest_id: Manifest identifier embedded in IDs and seeds.
        source_spec: Synthetic ``generator_grid`` mapping.
        generators: Generator registry.
        global_seed: Global benchmark seed.
        validate_arfima: Enforce ``ARFIMA(0, d, 0)`` constraint when ``True``.
        error_context: Caller label included in validation error messages.
        id_prefix: Optional record ID prefix to separate training/benchmark grids.
        seed_scope: Extra tuple components prepended to child seed derivation.
        contaminations: Optional contamination registry; skips child generation if ``None``.
        contamination_spec: Contamination grid specification.
        include_clean: Include uncontaminated clean records alongside children.
        contam_seed_tag: Domain tag hashed into contamination RNG seeds.
        role_key: Optional annotation key populated with ``'clean'``/``'contaminated'``.
        annotate_stress: Populate stress-test pairing annotations when ``True``.

    Returns:
        Ordered list of generated :class:`SeriesRecord` objects.
    """
    triples = expand_generator_grid(
        source_spec,
        validate_arfima=validate_arfima,
        error_context=error_context,
    )
    scenarios = (
        expand_operator_grid(contamination_spec) if contaminations is not None else []
    )
    records: list[SeriesRecord] = []
    for family, params, rep in triples:
        gen = generators.get(family)
        rid = synthetic_record_id(manifest_id, family, params, rep, prefix=id_prefix)
        seed = _stable_seed(global_seed, manifest_id, *seed_scope, family, params, rep)
        rec = gen.generate(
            record_id=rid,
            params=params,
            seed=seed,
            manifest_id=manifest_id,
        )
        if contaminations is None:
            records.append(rec)
            continue

        clean_ann = dict(rec.annotations)
        if annotate_stress:
            clean_ann.update(
                {
                    "stress_role": "clean",
                    "pair_group_id": rec.record_id,
                    "contamination_operator": "clean",
                    "contamination_family": "clean",
                    "contamination_severity": "clean",
                }
            )
        elif role_key is not None:
            clean_ann[role_key] = "clean"
        clean = replace(rec, annotations=clean_ann)
        if include_clean:
            records.append(clean)

        for op_name, op_params in scenarios:
            op = contaminations.get(op_name)
            nid = contaminated_record_id(
                manifest_id, clean.record_id, op_name, op_params, prefix=id_prefix
            )
            cseed = _stable_seed(
                global_seed,
                manifest_id,
                contam_seed_tag,
                clean.record_id,
                op_name,
                tuple(canonical_parameter_items(op_params)),
            )
            child = op.apply(
                clean,
                params=op_params,
                seed=cseed,
                manifest_id=manifest_id,
                new_record_id=nid,
            )
            if role_key is not None:
                child = replace(
                    child,
                    annotations={**dict(child.annotations), role_key: "contaminated"},
                )
            records.append(child)
    return records
