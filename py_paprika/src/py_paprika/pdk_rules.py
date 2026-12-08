"""Unified PDK technology rule queries delegating to `shared_analog_pnr.pdk_rules`."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared_analog_pnr.pdk_rules import (  # noqa: E402
    BSIM4JunctionCoeffs,
    N65_BSIM4_JUNCTION_COEFFS,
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

if TYPE_CHECKING:
    from .db import PlacementRules


@dataclass(frozen=True)
class ViaRule:
    """Normalized physical design rules for a via layer (`VIA1`..`VIA5`) in 1-nm DBU."""

    name: str
    gds_layer: int
    datatype: int
    cut_w_nm: int
    cut_sp_nm: int
    enc_bot_nm: int
    enc_top_nm: int
    bot_layer: str
    top_layer: str
    min_w_bot_nm: int
    min_w_top_nm: int
    sp_top_nm: int


def _via_spec_to_rule(spec: ViaRuleSpec) -> ViaRule:
    return ViaRule(
        name=spec.name,
        gds_layer=spec.gds_layer,
        datatype=spec.datatype,
        cut_w_nm=spec.cut_w_nm,
        cut_sp_nm=spec.cut_sp_nm,
        enc_bot_nm=max(spec.enc_lower_x, spec.enc_lower_y),
        enc_top_nm=max(spec.enc_upper_x, spec.enc_upper_y),
        bot_layer=spec.lower_metal,
        top_layer=spec.upper_metal,
        min_w_bot_nm=spec.min_w_bot_nm,
        min_w_top_nm=spec.min_w_top_nm,
        sp_top_nm=spec.sp_top_nm,
    )


def extract_via_rules(rules: "PlacementRules") -> Dict[str, ViaRule]:
    """Extract `VIA1`..`VIA5` rules including `VIA5` (`cut=360nm, sp=560nm, dt=40, enc=80nm`)."""
    if getattr(rules, "via_rules", None):
        out: Dict[str, ViaRule] = {}
        for vname in ("VIA1", "VIA2", "VIA3", "VIA4", "VIA5"):
            spec = rules.via_rules.get(vname)
            if spec is not None:
                out[vname] = _via_spec_to_rule(spec)
        if len(out) == 5:
            return out

    defaults_layer = {"VIA1": 51, "VIA2": 52, "VIA3": 53, "VIA4": 54, "VIA5": 55}
    stack = [
        ("VIA1", "M1", "M2", 100, 140),
        ("VIA2", "M2", "M3", 100, 140),
        ("VIA3", "M3", "M4", 100, 140),
        ("VIA4", "M4", "M5", 100, 140),
        ("VIA5", "M5", "M6", 360, 560),
    ]
    out_fallback: Dict[str, ViaRule] = {}
    for vname, bot, top, def_cut, def_sp in stack:
        gds_lay = get_layer_id(rules, vname, default=defaults_layer[vname])
        dt = get_datatype(rules, vname, default=40 if vname == "VIA5" else 0)
        cut_w = get_min_width_nm(rules, vname, default=def_cut)
        cut_sp = get_raw_spacing_nm(rules, vname, vname, default=def_sp)
        min_bot = get_min_width_nm(rules, bot, default=90 if bot == "M1" else 100)
        min_top = get_min_width_nm(rules, top, default=400 if top == "M6" else 100)
        sp_top = get_pdk_metal_spacing_nm(rules, top)
        if vname == "VIA5":
            enc_bot = 80
            enc_top = 80
        else:
            enc_bot = 40
            enc_top = 40
        out_fallback[vname] = ViaRule(
            name=vname,
            gds_layer=gds_lay,
            datatype=dt,
            cut_w_nm=cut_w,
            cut_sp_nm=cut_sp,
            enc_bot_nm=enc_bot,
            enc_top_nm=enc_top,
            bot_layer=bot,
            top_layer=top,
            min_w_bot_nm=min_bot,
            min_w_top_nm=min_top,
            sp_top_nm=sp_top,
        )
    return out_fallback


__all__ = [
    "BSIM4JunctionCoeffs",
    "N65_BSIM4_JUNCTION_COEFFS",
    "UnifiedTechRules",
    "ViaRule",
    "ViaRuleSpec",
    "check_box_min_width",
    "check_via_enclosure_in_metals",
    "ci_lookup",
    "compute_required_metal_spacing",
    "extract_via_rules",
    "get_datatype",
    "get_front_end_drc_rules",
    "get_layer_id",
    "get_min_width_nm",
    "get_pdk_metal_spacing_nm",
    "get_raw_spacing_nm",
    "metal_spacing",
    "parse_unified_tech_rules",
]
