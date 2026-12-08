"""Shared PDK technology rule truth source and geometry DRC helpers for py_paprika & py_sageroute."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union


Rect4 = Tuple[int, int, int, int]
BoxLike = Union[Tuple[int, int, int, int], Sequence[int], Any]


def ci_lookup(mapping: Optional[Mapping[str, Any]], *keys: str, default: Any = None) -> Any:
    """Case-insensitive dictionary lookup supporting multiple candidate keys."""
    if not mapping:
        return default
    for key in keys:
        if key in mapping:
            return mapping[key]
    lower_map = {str(k).lower(): v for k, v in mapping.items()}
    for key in keys:
        lk = str(key).lower()
        if lk in lower_map:
            return lower_map[lk]
    return default


def _to_rect(box: BoxLike) -> Rect4:
    """Normalize a 4-tuple/sequence or Box-like object with `.xmin/.ymin/.xmax/.ymax` to `(x0, y0, x1, y1)`."""
    if hasattr(box, "xmin") and hasattr(box, "ymin") and hasattr(box, "xmax") and hasattr(box, "ymax"):
        x0, y0, x1, y1 = int(box.xmin), int(box.ymin), int(box.xmax), int(box.ymax)
    else:
        x0, y0, x1, y1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    if x0 > x1:
        x0, x1 = x1, x0
    if y0 > y1:
        y0, y1 = y1, y0
    return (x0, y0, x1, y1)


def _gap_xy(a: Rect4, b: Rect4) -> Tuple[int, int]:
    dx = max(0, b[0] - a[2], a[0] - b[2])
    dy = max(0, b[1] - a[3], a[1] - b[3])
    return (dx, dy)


def _prl_1d(a: Rect4, b: Rect4) -> int:
    dx, dy = _gap_xy(a, b)
    if dx > 0 and dy == 0:
        return max(0, min(a[3], b[3]) - max(a[1], b[1]))
    if dy > 0 and dx == 0:
        return max(0, min(a[2], b[2]) - max(a[0], b[0]))
    return 0


def _rects_touch_or_overlap(a: Rect4, b: Rect4) -> bool:
    return a[0] <= b[2] and a[2] >= b[0] and a[1] <= b[3] and a[3] >= b[1]


def _rects_cover_box(rects: Sequence[Rect4], target: Rect4) -> bool:
    """Exact 2D rectilinear union coverage test: True iff union of `rects` completely covers `target`."""
    tx0, ty0, tx1, ty1 = target
    if tx0 >= tx1 or ty0 >= ty1:
        return False
    clipped: List[Rect4] = []
    xs = {tx0, tx1}
    ys = {ty0, ty1}
    for rx0, ry0, rx1, ry1 in rects:
        cx0, cy0 = max(tx0, rx0), max(ty0, ry0)
        cx1, cy1 = min(tx1, rx1), min(ty1, ry1)
        if cx0 < cx1 and cy0 < cy1:
            clipped.append((cx0, cy0, cx1, cy1))
            xs.add(cx0)
            xs.add(cx1)
            ys.add(cy0)
            ys.add(cy1)
    if not clipped:
        return False
    sx = sorted(xs)
    sy = sorted(ys)
    for i in range(len(sx) - 1):
        x0, x1 = sx[i], sx[i + 1]
        for j in range(len(sy) - 1):
            y0, y1 = sy[j], sy[j + 1]
            if not any(rx0 <= x0 and rx1 >= x1 and ry0 <= y0 and ry1 >= y1 for rx0, ry0, rx1, ry1 in clipped):
                return False
    return True


def _connected_metal_rects_for_cut(cut: Rect4, metal_boxes: Iterable[BoxLike]) -> List[Rect4]:
    """Return the connected component of same-net metal rectangles touching/overlapping `cut`."""
    all_rects = [_to_rect(b) for b in metal_boxes]
    if not all_rects:
        return []
    visited = [False] * len(all_rects)
    queue: List[Rect4] = []
    comp: List[Rect4] = []
    for idx, r in enumerate(all_rects):
        if _rects_touch_or_overlap(r, cut):
            visited[idx] = True
            queue.append(r)
            comp.append(r)
    while queue:
        cur = queue.pop()
        for idx, cand in enumerate(all_rects):
            if not visited[idx] and _rects_touch_or_overlap(cur, cand):
                visited[idx] = True
                queue.append(cand)
                comp.append(cand)
    return comp


@dataclass(frozen=True)
class ViaRuleSpec:
    """Unified physical design rules for a via layer (`VIA1`..`VIA5`) in 1-nm integer DBU."""

    name: str
    gds_layer: int
    datatype: int
    lower_metal: str
    upper_metal: str
    cut_w_nm: int
    cut_h_nm: int
    cut_sp_nm: int
    enc_lower_x: int
    enc_lower_y: int
    enc_upper_x: int
    enc_upper_y: int
    alt_enc_lower: Tuple[Tuple[int, int], ...] = ()
    alt_enc_upper: Tuple[Tuple[int, int], ...] = ()
    min_w_bot_nm: int = 0
    min_w_top_nm: int = 0
    sp_top_nm: int = 0


@dataclass(frozen=True)
class BSIM4JunctionCoeffs:
    """Typical N65 BSIM4 diffusion junction capacitance coefficients (fF/um^2 and fF/um)."""

    cj_ff_per_um2: float
    cjsw_ff_per_um: float
    cjswg_ff_per_um: float


N65_BSIM4_JUNCTION_COEFFS: Dict[int, BSIM4JunctionCoeffs] = {
    -1: BSIM4JunctionCoeffs(cj_ff_per_um2=1.05, cjsw_ff_per_um=0.22, cjswg_ff_per_um=0.32),  # NMOS
    1: BSIM4JunctionCoeffs(cj_ff_per_um2=1.15, cjsw_ff_per_um=0.24, cjswg_ff_per_um=0.34),  # PMOS
}


@dataclass
class UnifiedTechRules:
    """Single source of truth for N65 technology rules normalized to 1-nm integer DBU."""

    unit_r: float = 0.001
    unit_n: int = 1000
    mfg_grid_nm: int = 5
    nw_od_nm: int = 160
    np_od_nm: int = 20
    od_w_nm: int = 80
    w_via_nm: int = 100
    sp_via_nm: int = 140
    en_via_nm: int = 70
    layer_map: Dict[str, int] = field(default_factory=dict)
    gds_to_layer: Dict[int, str] = field(default_factory=dict)
    layer_datatype: Dict[str, int] = field(default_factory=dict)
    min_width_nm: Dict[str, int] = field(default_factory=dict)
    spacing_nm: Dict[str, Dict[str, int]] = field(default_factory=dict)
    text_layers: List[int] = field(default_factory=lambda: [131, 132, 133, 134, 135, 136])
    pmos_models: List[str] = field(default_factory=lambda: ["pch"])
    nmos_models: List[str] = field(default_factory=lambda: ["nch"])
    cap_models: List[str] = field(default_factory=list)
    res_models: List[str] = field(default_factory=list)
    routing_metals: List[str] = field(default_factory=list)
    routing_vias: List[str] = field(default_factory=list)
    via_rules: Dict[str, ViaRuleSpec] = field(default_factory=dict)
    prl_rules_nm: Dict[str, List[Tuple[int, int, int]]] = field(default_factory=dict)
    prl_single_rules_nm: Dict[str, Tuple[int, int, int]] = field(default_factory=dict)
    eol_rules_nm: Dict[str, Tuple[int, int, int]] = field(default_factory=dict)
    rule_mode: str = "pdk-accurate"

    def snap(self, value: float | int) -> int:
        g = max(1, self.mfg_grid_nm)
        return int(round(float(value) / g)) * g

    def snap_up(self, value: float | int) -> int:
        g = max(1, self.mfg_grid_nm)
        return int(math.ceil(float(value) / g - 1e-9)) * g

    def snap_down(self, value: float | int) -> int:
        g = max(1, self.mfg_grid_nm)
        return int(math.floor(float(value) / g + 1e-9)) * g

    def get_layer_id(self, layer_name: str, default: int = 0) -> int:
        return get_layer_id(self, layer_name, default=default)

    def get_datatype(self, layer_name: str, default: int = 0) -> int:
        return get_datatype(self, layer_name, default=default)

    def get_min_width_nm(self, layer_name: str, default: int = 0) -> int:
        return get_min_width_nm(self, layer_name, default=default)

    def get_spacing_nm(self, layer_a: str, layer_b: Optional[str] = None, default: int = 0) -> int:
        return get_raw_spacing_nm(self, layer_a, layer_b=layer_b, default=default)

    def get_pdk_metal_spacing_nm(self, layer_name: str) -> int:
        return get_pdk_metal_spacing_nm(self, layer_name)

    def metal_spacing(self, layer_name: str, global_min_spacing: int = 1500) -> int:
        return metal_spacing(self, layer_name, global_min_spacing=global_min_spacing)

    def metal_datatype(self, layer_name: str) -> int:
        return get_datatype(self, layer_name, default=0)


def get_layer_id(rules: UnifiedTechRules, layer_name: str, default: int = 0) -> int:
    """Case-insensitive GDS layer number lookup."""
    val = ci_lookup(rules.layer_map, layer_name, default=None)
    return int(val) if val is not None else int(default)


def get_datatype(rules: UnifiedTechRules, layer_name: str, default: int = 0) -> int:
    """Case-insensitive GDS datatype lookup (0 in `panda-compat`, preserves `M6=40, VIA5=40` in `pdk-accurate`)."""
    if rules.rule_mode == "panda-compat":
        return 0
    val = ci_lookup(rules.layer_datatype, layer_name, default=None)
    if val is not None:
        return int(val)
    if layer_name.upper() in ("M6", "VIA5"):
        return 40
    return int(default)


def get_min_width_nm(rules: UnifiedTechRules, layer_name: str, default: int = 0) -> int:
    """Case-insensitive `min_w_rules` lookup in 1-nm DBU."""
    val = ci_lookup(rules.min_width_nm, layer_name, default=None)
    if val is not None:
        return int(val)
    if rules.rule_mode == "pdk-accurate":
        up = layer_name.upper()
        if up == "M1":
            return max(90, int(default))
        if up in ("M2", "M3", "M4", "M5"):
            return max(100, int(default))
        if up == "M6":
            return max(400, int(default))
    return int(default)


def get_raw_spacing_nm(
    rules: UnifiedTechRules,
    layer_a: str,
    layer_b: Optional[str] = None,
    default: int = 0,
) -> int:
    """Case-insensitive & symmetric `(layer_a, layer_b)`/`(layer_b, layer_a)` lookup in 1-nm DBU."""
    target_b = layer_a if layer_b is None else layer_b
    sub = ci_lookup(rules.spacing_nm, layer_a, default=None)
    if isinstance(sub, Mapping):
        val = ci_lookup(sub, target_b, default=None)
        if val is not None:
            return int(val)
    if target_b.lower() != layer_a.lower():
        sub_rev = ci_lookup(rules.spacing_nm, target_b, default=None)
        if isinstance(sub_rev, Mapping):
            val = ci_lookup(sub_rev, layer_a, default=None)
            if val is not None:
                return int(val)
    return int(default)


def get_pdk_metal_spacing_nm(rules: UnifiedTechRules, layer_name: str) -> int:
    """Return true foundry PDK minimum spacing (`M1=90`, `M2..M5=100`, `M6=400`) normalizing >500nm halos."""
    lname = layer_name.upper()
    raw_sp = get_raw_spacing_nm(rules, lname, lname, default=0)
    if lname == "M1":
        if 0 < raw_sp <= 500:
            return raw_sp
        return max(90, get_min_width_nm(rules, "M1", default=90))
    if lname in ("M2", "M3", "M4", "M5"):
        if 0 < raw_sp <= 500:
            return raw_sp
        return max(100, get_min_width_nm(rules, lname, default=100))
    if lname == "M6":
        return raw_sp if raw_sp > 0 else max(400, get_min_width_nm(rules, "M6", default=400))
    return raw_sp if raw_sp > 0 else max(90, get_min_width_nm(rules, lname, default=90))


def metal_spacing(rules: UnifiedTechRules, layer_name: str, global_min_spacing: int = 1500) -> int:
    """Return active metal spacing in `rule_mode` (`pdk-accurate` vs `panda-compat`)."""
    if rules.rule_mode == "panda-compat":
        lname = layer_name.upper()
        sp_tbl = get_raw_spacing_nm(rules, layer_name, layer_name, default=global_min_spacing)
        if lname == "M6":
            return sp_tbl if sp_tbl > 0 else 400
        return max(int(global_min_spacing), sp_tbl)
    return get_pdk_metal_spacing_nm(rules, layer_name)


def parse_unified_tech_rules(
    lef_path: str | Path,
    rule_mode: str = "pdk-accurate",
) -> UnifiedTechRules:
    """Parse `lef.json` case-insensitively into `UnifiedTechRules` in 1-nm integer DBU."""
    if rule_mode not in ("pdk-accurate", "panda-compat"):
        raise ValueError(f"Unsupported rule_mode: {rule_mode!r}")

    raw = json.loads(Path(lef_path).read_text(encoding="utf-8"))
    unit_n = int(round(float(ci_lookup(raw, "unit_n", default=1000))))
    unit_r = float(ci_lookup(raw, "unit_r", default=0.001))
    mfg_grid_nm = max(1, int(round(float(ci_lookup(raw, "grid", default=0.005)) * unit_n)))

    layer_map: Dict[str, int] = {
        str(k): int(v) for k, v in (ci_lookup(raw, "layer_map", default={}) or {}).items()
    }
    gds_to_layer: Dict[int, str] = {v: k for k, v in layer_map.items()}
    layer_datatype: Dict[str, int] = {
        str(k): int(v) for k, v in (ci_lookup(raw, "layer_datatype", default={}) or {}).items()
    }
    min_width_nm: Dict[str, int] = {
        str(k): int(round(float(v) * unit_n))
        for k, v in (ci_lookup(raw, "min_w_rules", "min_width_rules", default={}) or {}).items()
    }

    spacing_nm: Dict[str, Dict[str, int]] = {}
    sp_raw = ci_lookup(raw, "sp_rules", "spacing_rules", default={}) or {}
    if isinstance(sp_raw, Mapping):
        for lk, sub in sp_raw.items():
            if isinstance(sub, Mapping):
                spacing_nm[str(lk)] = {
                    str(rk): int(round(float(rv) * unit_n)) for rk, rv in sub.items()
                }

    w_via_nm = int(round(float(ci_lookup(raw, "w_via", default=0.1)) * unit_n))
    sp_via_nm = int(round(float(ci_lookup(raw, "sp_via", default=0.14)) * unit_n))
    en_via_nm = int(round(float(ci_lookup(raw, "en_via", default=0.07)) * unit_n))

    nw_od_nm = int(round(float(ci_lookup(raw, "NW_OD", "nw_od", default=0.16)) * unit_n))
    np_od_nm = int(round(float(ci_lookup(raw, "NP_OD", "np_od", default=0.02)) * unit_n))
    od_w_nm = int(round(float(ci_lookup(raw, "OD_W", "od_w", default=0.08)) * unit_n))

    text_layers = [
        int(t)
        for t in (ci_lookup(raw, "textlayers", "text_layers", default=[131, 132, 133, 134, 135, 136]) or [])
    ]
    pmos_models = [str(x) for x in (ci_lookup(raw, "PMOS", "pmos", default=[]) or [])]
    nmos_models = [str(x) for x in (ci_lookup(raw, "NMOS", "nmos", default=[]) or [])]
    cap_models = [str(x) for x in (ci_lookup(raw, "CAP", "cap", default=[]) or [])]
    res_models = [str(x) for x in (ci_lookup(raw, "RES", "res", default=[]) or [])]

    metals = sorted(
        [m.upper() for m in layer_map if re.fullmatch(r"M\d+", m, re.IGNORECASE)],
        key=lambda m: int(m[1:]),
    )
    vias = sorted(
        [v.upper() for v in layer_map if re.fullmatch(r"VIA\d+", v, re.IGNORECASE)],
        key=lambda v: int(v[3:]),
    )

    rules = UnifiedTechRules(
        unit_r=unit_r,
        unit_n=unit_n,
        mfg_grid_nm=mfg_grid_nm,
        nw_od_nm=nw_od_nm,
        np_od_nm=np_od_nm,
        od_w_nm=od_w_nm,
        w_via_nm=w_via_nm,
        sp_via_nm=sp_via_nm,
        en_via_nm=en_via_nm,
        layer_map=layer_map,
        gds_to_layer=gds_to_layer,
        layer_datatype=layer_datatype,
        min_width_nm=min_width_nm,
        spacing_nm=spacing_nm,
        text_layers=text_layers,
        pmos_models=pmos_models,
        nmos_models=nmos_models,
        cap_models=cap_models,
        res_models=res_models,
        routing_metals=metals,
        routing_vias=vias,
        rule_mode=rule_mode,
    )

    # Ensure M6 PDK-accurate defaults even if omitted from custom lef.json
    if rule_mode == "pdk-accurate" and "M6" in metals:
        if ci_lookup(rules.min_width_nm, "M6", default=None) is None:
            rules.min_width_nm["M6"] = 400
        if ci_lookup(rules.layer_datatype, "M6", default=None) is None:
            rules.layer_datatype["M6"] = 40

    # Populate unified VIA1..VIA5 rules
    metal_set = set(metals)
    via_rules: Dict[str, ViaRuleSpec] = {}
    for via_name in vias:
        idx = int(via_name[3:])
        m_low = f"M{idx}"
        m_up = f"M{idx + 1}"
        if m_low not in metal_set or m_up not in metal_set:
            continue
        gds_layer = get_layer_id(rules, via_name, default=50 + idx)
        dt = get_datatype(rules, via_name, default=40 if idx >= 5 else 0)
        min_bot = get_min_width_nm(rules, m_low, default=90 if m_low == "M1" else 100)
        min_top = get_min_width_nm(rules, m_up, default=400 if m_up == "M6" else 100)
        sp_top = get_pdk_metal_spacing_nm(rules, m_up)

        if rule_mode == "panda-compat":
            compat_cut = 120 if idx < 5 else get_min_width_nm(rules, via_name, default=w_via_nm or 360)
            compat_sp = 140 if idx < 5 else get_raw_spacing_nm(rules, via_name, via_name, default=sp_via_nm or 560)
            compat_enc = 60 if idx < 5 else en_via_nm
            via_rules[via_name] = ViaRuleSpec(
                name=via_name,
                gds_layer=gds_layer,
                datatype=0,
                lower_metal=m_low,
                upper_metal=m_up,
                cut_w_nm=compat_cut,
                cut_h_nm=compat_cut,
                cut_sp_nm=compat_sp,
                enc_lower_x=compat_enc,
                enc_lower_y=compat_enc,
                enc_upper_x=compat_enc,
                enc_upper_y=compat_enc,
                alt_enc_lower=((compat_enc, compat_enc),),
                alt_enc_upper=((compat_enc, compat_enc),),
                min_w_bot_nm=min_bot,
                min_w_top_nm=min_top,
                sp_top_nm=sp_top,
            )
        else:
            if idx <= 4:
                v_cut = get_min_width_nm(rules, via_name, default=w_via_nm or 100)
                v_sp = get_raw_spacing_nm(rules, via_name, via_name, default=sp_via_nm or 140)
                if idx == 1:
                    via_rules[via_name] = ViaRuleSpec(
                        name=via_name,
                        gds_layer=gds_layer,
                        datatype=dt,
                        lower_metal=m_low,
                        upper_metal=m_up,
                        cut_w_nm=v_cut,
                        cut_h_nm=v_cut,
                        cut_sp_nm=v_sp,
                        enc_lower_x=5,
                        enc_lower_y=40,
                        enc_upper_x=10,
                        enc_upper_y=40,
                        alt_enc_lower=((5, 40), (40, 5), (25, 25)),
                        alt_enc_upper=((10, 40), (40, 10), (30, 30)),
                        min_w_bot_nm=min_bot,
                        min_w_top_nm=min_top,
                        sp_top_nm=sp_top,
                    )
                else:
                    via_rules[via_name] = ViaRuleSpec(
                        name=via_name,
                        gds_layer=gds_layer,
                        datatype=dt,
                        lower_metal=m_low,
                        upper_metal=m_up,
                        cut_w_nm=v_cut,
                        cut_h_nm=v_cut,
                        cut_sp_nm=v_sp,
                        enc_lower_x=10,
                        enc_lower_y=40,
                        enc_upper_x=10,
                        enc_upper_y=40,
                        alt_enc_lower=((10, 40), (40, 10), (30, 30)),
                        alt_enc_upper=((10, 40), (40, 10), (30, 30)),
                        min_w_bot_nm=min_bot,
                        min_w_top_nm=min_top,
                        sp_top_nm=sp_top,
                    )
            else:
                # VIA5 strictly follows lef.json (360nm cut, 560nm cut_sp, datatype=40)
                # and rule_provenance.json (80nm enclosure on both lower and upper metals)
                v_cut = get_min_width_nm(rules, via_name, default=360)
                v_sp = get_raw_spacing_nm(rules, via_name, via_name, default=560)
                via_rules[via_name] = ViaRuleSpec(
                    name=via_name,
                    gds_layer=gds_layer,
                    datatype=dt,
                    lower_metal=m_low,
                    upper_metal=m_up,
                    cut_w_nm=v_cut,
                    cut_h_nm=v_cut,
                    cut_sp_nm=v_sp,
                    enc_lower_x=80,
                    enc_lower_y=80,
                    enc_upper_x=80,
                    enc_upper_y=80,
                    alt_enc_lower=((80, 80),),
                    alt_enc_upper=((80, 80),),
                    min_w_bot_nm=min_bot,
                    min_w_top_nm=min_top,
                    sp_top_nm=sp_top,
                )

    rules.via_rules = via_rules

    if rule_mode == "pdk-accurate":
        prl_multi: Dict[str, List[Tuple[int, int, int]]] = {}
        prl_single: Dict[str, Tuple[int, int, int]] = {}
        eol_map: Dict[str, Tuple[int, int, int]] = {}
        for m in metals:
            base_sp = get_pdk_metal_spacing_nm(rules, m)
            if m == "M1":
                prl_multi[m] = [
                    (300, 300, max(base_sp, 130)),
                    (1000, 600, max(base_sp, 220)),
                ]
                prl_single[m] = (300, 300, max(base_sp, 130))
                eol_map[m] = (120, 45, max(base_sp, 130))
            elif m in ("M2", "M3", "M4", "M5"):
                prl_multi[m] = [
                    (400, 400, max(base_sp, 160)),
                    (1200, 800, max(base_sp, 260)),
                ]
                prl_single[m] = (400, 400, max(base_sp, 160))
                eol_map[m] = (140, 50, max(base_sp, 140))
            else:
                prl_multi[m] = [(1200, 1000, max(base_sp, 500))]
                prl_single[m] = (1200, 1000, max(base_sp, 500))
                eol_map[m] = (450, 100, max(base_sp, 450))
        rules.prl_rules_nm = prl_multi
        rules.prl_single_rules_nm = prl_single
        rules.eol_rules_nm = eol_map

    return rules


def _prl_triggered_for_box(w: int, h: int, prl_val: int, wide_w: int, prl_thresh: int) -> bool:
    if prl_val <= 0:
        return False
    max_dim = max(w, h)
    min_dim = min(w, h)
    if max_dim >= wide_w and prl_val > prl_thresh:
        return True
    if min_dim >= wide_w and prl_val > min(prl_thresh, min_dim // 2):
        return True
    return False


def compute_required_metal_spacing(
    rules: UnifiedTechRules,
    layer_name: str,
    box_a: BoxLike,
    box_b: BoxLike,
    global_min_spacing: int = 1500,
    is_static_neighbor: bool = False,
) -> Tuple[str, int]:
    """Compute active `(rule_type, required_nm)` spacing between two metal rectangles."""
    lname = layer_name.upper()
    if rules.rule_mode == "panda-compat" and is_static_neighbor:
        base_sp = get_pdk_metal_spacing_nm(rules, lname)
    else:
        base_sp = metal_spacing(rules, lname, global_min_spacing=global_min_spacing)

    req_sp = base_sp
    rtype = "min_spacing"

    if rules.rule_mode != "pdk-accurate":
        return (rtype, req_sp)

    ra = _to_rect(box_a)
    rb = _to_rect(box_b)
    wa, ha = ra[2] - ra[0], ra[3] - ra[1]
    wb, hb = rb[2] - rb[0], rb[3] - rb[1]
    dx, dy = _gap_xy(ra, rb)
    prl = _prl_1d(ra, rb)

    # 1. Multi-tier Parallel-Run-Length (wide-wire / short-wide pad) spacing
    prl_tiers = ci_lookup(rules.prl_rules_nm, lname, default=None)
    if prl_tiers:
        # Support either List[Tuple[int,int,int]] or legacy single Tuple[int,int,int]
        if isinstance(prl_tiers[0], int):
            tiers = [tuple(prl_tiers)]  # type: ignore[list-item]
        else:
            tiers = list(prl_tiers)
        for wide_w, prl_thresh, wide_sp in tiers:
            if (
                _prl_triggered_for_box(wa, ha, prl, wide_w, prl_thresh)
                or _prl_triggered_for_box(wb, hb, prl, wide_w, prl_thresh)
            ):
                if wide_sp > req_sp:
                    req_sp = wide_sp
                    rtype = "prl_spacing"

    # 2. End-of-Line (EOL) spacing with lateral `eol_within` window
    eol_rule = ci_lookup(rules.eol_rules_nm, lname, default=None)
    if eol_rule is not None:
        eol_w, eol_within, eol_sp = eol_rule
        # Vertical gap (dy > 0) with head-on (dx == 0) or within lateral window (0 <= dx <= eol_within)
        if dy > 0 and 0 <= dx <= eol_within:
            a_is_eol = wa <= eol_w and ha > wa
            b_is_eol = wb <= eol_w and hb > wb
            if (a_is_eol or b_is_eol) and eol_sp > req_sp:
                req_sp = eol_sp
                rtype = "eol_spacing"
        # Horizontal gap (dx > 0) with head-on (dy == 0) or within vertical window (0 <= dy <= eol_within)
        if dx > 0 and 0 <= dy <= eol_within:
            a_is_eol_h = ha <= eol_w and wa > ha
            b_is_eol_h = hb <= eol_w and wb > hb
            if (a_is_eol_h or b_is_eol_h) and eol_sp > req_sp:
                req_sp = eol_sp
                rtype = "eol_spacing"

    return (rtype, req_sp)


def check_box_min_width(
    rules: UnifiedTechRules,
    layer_name: str,
    box: BoxLike,
) -> Tuple[bool, int, int]:
    """Check whether `box` meets minimum width on `layer_name`. Returns `(ok, actual_min_dim, required_min_w)`."""
    x0, y0, x1, y1 = _to_rect(box)
    actual_min_dim = min(x1 - x0, y1 - y0)
    req_min_w = get_min_width_nm(rules, layer_name, default=0)
    return (actual_min_dim >= req_min_w, actual_min_dim, req_min_w)


def _check_single_layer_enclosure(
    via_name: str,
    metal_layer: str,
    cut_rect: Rect4,
    metal_boxes: Iterable[BoxLike],
    primary_enc: Tuple[int, int],
    alt_enc: Tuple[Tuple[int, int], ...],
) -> Tuple[bool, str]:
    comp = _connected_metal_rects_for_cut(cut_rect, metal_boxes)
    if not comp:
        return (False, f"{metal_layer} has no metal intersecting {via_name} cut {cut_rect}")
    if not _rects_cover_box(comp, cut_rect):
        return (False, f"{metal_layer} only partially covers {via_name} cut {cut_rect}")

    candidates: List[Tuple[int, int]] = [primary_enc]
    for enc in alt_enc:
        if enc not in candidates:
            candidates.append(enc)
    if not alt_enc:
        rev = (primary_enc[1], primary_enc[0])
        if rev not in candidates:
            candidates.append(rev)

    cx0, cy0, cx1, cy1 = cut_rect
    for ex, ey in candidates:
        expanded: Rect4 = (cx0 - ex, cy0 - ey, cx1 + ex, cy1 + ey)
        if _rects_cover_box(comp, expanded):
            return (True, "ok")

    return (
        False,
        f"{metal_layer} enclosure violation on {via_name} cut={cut_rect}; required one of {candidates}",
    )


def check_via_enclosure_in_metals(
    via_rule: ViaRuleSpec,
    cut_box: BoxLike,
    lower_metal_boxes: Iterable[BoxLike],
    upper_metal_boxes: Iterable[BoxLike],
) -> Tuple[bool, str]:
    """Verify exact 2D coverage & directional enclosure of `cut_box` in lower and upper metal shapes."""
    cut_rect = _to_rect(cut_box)
    ok_low, msg_low = _check_single_layer_enclosure(
        via_rule.name,
        via_rule.lower_metal,
        cut_rect,
        lower_metal_boxes,
        (via_rule.enc_lower_x, via_rule.enc_lower_y),
        via_rule.alt_enc_lower,
    )
    if not ok_low:
        return (False, msg_low)

    ok_up, msg_up = _check_single_layer_enclosure(
        via_rule.name,
        via_rule.upper_metal,
        cut_rect,
        upper_metal_boxes,
        (via_rule.enc_upper_x, via_rule.enc_upper_y),
        via_rule.alt_enc_upper,
    )
    if not ok_up:
        return (False, msg_up)

    return (True, "ok")


def get_front_end_drc_rules(rules: UnifiedTechRules) -> Dict[str, int]:
    """Return normalized front-end N65 DRC constants in 1-nm DBU."""
    return {
        "od_min_w": max(80, get_min_width_nm(rules, "OD", default=rules.od_w_nm)),
        "od_min_sp": max(140, get_raw_spacing_nm(rules, "OD", "OD", default=140)),
        "po_min_w": max(65, get_min_width_nm(rules, "PO", default=65)),
        "po_min_sp": max(180, get_raw_spacing_nm(rules, "PO", "PO", default=180)),
        "co_min_w": max(90, get_min_width_nm(rules, "CO", default=90)),
        "co_min_sp": max(150, get_raw_spacing_nm(rules, "CO", "CO", default=150)),
        "np_min_w": max(180, get_min_width_nm(rules, "NP", default=180)),
        "np_min_sp": max(180, get_raw_spacing_nm(rules, "NP", "NP", default=180)),
        "pp_min_w": max(180, get_min_width_nm(rules, "PP", default=180)),
        "pp_min_sp": max(180, get_raw_spacing_nm(rules, "PP", "PP", default=180)),
        "nw_min_w": max(470, get_min_width_nm(rules, "NW", default=470)),
        "nw_min_sp": max(470, get_raw_spacing_nm(rules, "NW", "NW", default=470)),
        "nw_od": max(160, int(rules.nw_od_nm)),
        "np_od": max(20, int(rules.np_od_nm)),
        "m1_min_w": max(90, get_min_width_nm(rules, "M1", default=90)),
        "m1_min_sp": get_pdk_metal_spacing_nm(rules, "M1"),
    }
