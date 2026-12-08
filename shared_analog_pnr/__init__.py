"""Shared PDK truth source and LLM net-weight package for py_paprika & py_sageroute."""

from __future__ import annotations

from .llm_net_weights import (
    DEFAULT_CACHE_DIR,
    NetWeightSpec,
    load_net_weights_json,
    resolve_net_weights,
    save_net_weights_json,
    topological_fallback,
)
from .pdk_rules import (
    N65_BSIM4_JUNCTION_COEFFS,
    BSIM4JunctionCoeffs,
    UnifiedTechRules,
    ViaRuleSpec,
    check_box_min_width,
    check_via_enclosure_in_metals,
    ci_lookup,
    compute_required_metal_spacing,
    get_datatype,
    get_front_end_drc_rules,
    get_layer_id,
    get_min_width_nm,
    get_pdk_metal_spacing_nm,
    get_raw_spacing_nm,
    metal_spacing,
    parse_unified_tech_rules,
)

__all__ = [
    "BSIM4JunctionCoeffs",
    "DEFAULT_CACHE_DIR",
    "N65_BSIM4_JUNCTION_COEFFS",
    "NetWeightSpec",
    "UnifiedTechRules",
    "ViaRuleSpec",
    "check_box_min_width",
    "check_via_enclosure_in_metals",
    "ci_lookup",
    "compute_required_metal_spacing",
    "get_datatype",
    "get_front_end_drc_rules",
    "get_layer_id",
    "get_min_width_nm",
    "get_pdk_metal_spacing_nm",
    "get_raw_spacing_nm",
    "load_net_weights_json",
    "metal_spacing",
    "parse_unified_tech_rules",
    "resolve_net_weights",
    "save_net_weights_json",
    "topological_fallback",
]
