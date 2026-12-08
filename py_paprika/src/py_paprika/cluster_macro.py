"""Cluster Macro Engine: PCell stripping (Mode A), tight DRC packing (Mode B),
micro-environment signatures (`DeviceEnvSignature`), generalized pair transforms
(`PairTransform`), and BSIM4 chain-state-aware junction capacitance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .db import (
    Box,
    DummyInstance,
    PCellTemplate,
    PlaceHierDB,
    PlaceInstance,
    mirror_partner_orientation,
    transform_box_panda,
)
from .gds_io import GdsCell, GdsLibrary, GdsPolygon, GdsText, write_gds
from .pdk_rules import (
    N65_BSIM4_JUNCTION_COEFFS,
    get_front_end_drc_rules,
    get_pdk_metal_spacing_nm,
)


def _poly_bbox(poly: GdsPolygon) -> Box:
    return Box(*poly.bbox)


def _clip_box_x(box: Box, xmin_clip: int, xmax_clip: int) -> Optional[Box]:
    x0 = max(box.xmin, xmin_clip)
    x1 = min(box.xmax, xmax_clip)
    if x1 <= x0:
        return None
    return Box(x0, box.ymin, x1, box.ymax)


def strip_private_bulk_tap_template(
    tmpl: PCellTemplate,
    rules: Any,
    *,
    is_pmos: bool,
    tap_cutoff_x: int = -305,
    active_xmax: int = 635,
) -> PCellTemplate:
    """Strip private Bulk Tap (`x <= -305`) and private `NW` from a PCell template (Mode A).

    Preserves exact `OD`, `PO`, `CO`, `M1` active coordinates (`OD` centered at `x = 165 nm`),
    maintains symmetric `NP`/`PP` envelope `[-305, -340, 635, 640]`, and removes `"B"` text labels.
    """
    nw_layer = rules.get_layer_id("NW", 3)
    od_layer = rules.get_layer_id("OD", 6)
    np_layer = rules.get_layer_id("NP", 26)
    pp_layer = rules.get_layer_id("PP", 25)
    m1_layer = rules.get_layer_id("M1", 31)

    new_polys: List[GdsPolygon] = []
    new_ods: List[Box] = []
    metal_boxes: Dict[int, List[Box]] = {}

    for poly in tmpl.polygons:
        pb = _poly_bbox(poly)
        # Drop private NWELL
        if poly.layer == nw_layer:
            continue
        # Drop any polygon lying strictly in private bulk tap region (`x <= tap_cutoff_x`)
        if pb.xmax <= tap_cutoff_x:
            continue
        # Drop opposite-polarity tap implant if it extends left of active cutoff
        if is_pmos and poly.layer == np_layer and pb.xmin < tap_cutoff_x:
            continue
        if (not is_pmos) and poly.layer == pp_layer and pb.xmin < tap_cutoff_x:
            continue

        # Clip substrate marker layers (e.g. L75) spanning across tap & active to symmetric active envelope
        if pb.xmin < tap_cutoff_x and pb.xmax > tap_cutoff_x:
            clipped = _clip_box_x(pb, tap_cutoff_x, active_xmax)
            if clipped is None:
                continue
            new_p = GdsPolygon.from_box(poly.layer, poly.datatype, clipped.xmin, clipped.ymin, clipped.xmax, clipped.ymax)
            new_polys.append(new_p)
            continue

        new_polys.append(poly)
        if poly.layer == od_layer:
            new_ods.append(pb)
        elif poly.layer == m1_layer:
            metal_boxes.setdefault(poly.layer, []).append(pb)

    new_texts: List[GdsText] = [t for t in tmpl.texts if t.string.strip().upper() != "B"]

    port_shapes_raw: Dict[str, List[Tuple[str, int, Box]]] = {}
    for t in new_texts:
        tx, ty = t.position
        matched: List[Tuple[str, int, Box]] = []
        for mb in metal_boxes.get(m1_layer, []):
            if mb.contains_point(tx, ty):
                matched.append(("M1", m1_layer, mb))
        if matched:
            lst = port_shapes_raw.setdefault(t.string, [])
            for item in matched:
                if item not in lst:
                    lst.append(item)

    if not new_polys:
        return tmpl

    xs0 = [p.bbox[0] for p in new_polys]
    ys0 = [p.bbox[1] for p in new_polys]
    xs1 = [p.bbox[2] for p in new_polys]
    ys1 = [p.bbox[3] for p in new_polys]
    raw_bbox = Box(min(xs0), min(ys0), max(xs1), max(ys1))

    return PCellTemplate(
        cell_name=tmpl.cell_name,
        instance_name=tmpl.instance_name,
        model_name=tmpl.model_name,
        raw_bbox=raw_bbox,
        polygons=new_polys,
        texts=new_texts,
        port_shapes_raw=port_shapes_raw,
        od_boxes_raw=new_ods,
        nw_boxes_raw=[],
    )


def build_generic_n65_active_template(
    instance_name: str,
    model_name: str,
    rules: Any,
    *,
    is_pmos: bool,
    nf: int = 2,
    w_nm: int = 200,
    l_nm: int = 65,
    include_b_tap: bool = False,
) -> PCellTemplate:
    """Generic parametric N65 CMOS PCell generator (1-finger, 2-finger, or multi-finger)."""
    nf = max(1, int(nf))
    w_nm = max(80, rules.snap(w_nm))
    l_nm = max(65, rules.snap(l_nm))
    pitch = 265 if l_nm == 65 else (l_nm + 200)

    od_lay = rules.get_layer_id("OD", 6)
    po_lay = rules.get_layer_id("PO", 17)
    co_lay = rules.get_layer_id("CO", 30)
    m1_lay = rules.get_layer_id("M1", 31)
    imp_lay = rules.get_layer_id("PP", 25) if is_pmos else rules.get_layer_id("NP", 26)
    nw_lay = rules.get_layer_id("NW", 3)

    od_dt = rules.get_datatype("OD", 0)
    po_dt = rules.get_datatype("PO", 0)
    co_dt = rules.get_datatype("CO", 0)
    m1_dt = rules.get_datatype("M1", 0)
    imp_dt = rules.get_datatype("PP" if is_pmos else "NP", 0)
    nw_dt = rules.get_datatype("NW", 0)

    polys: List[GdsPolygon] = []
    texts: List[GdsText] = []
    od_boxes: List[Box] = []
    nw_boxes: List[Box] = []
    port_shapes_raw: Dict[str, List[Tuple[str, int, Box]]] = {}

    last_gate_r = (nf - 1) * pitch + l_nm
    od_xmin = -175
    od_xmax = last_gate_r + 175
    od_ymin = 0
    od_ymax = w_nm

    # Segmented OD boxes matching foundry PCell style
    x_cur = od_xmin
    for f in range(nf):
        gx0 = f * pitch
        gx1 = gx0 + l_nm
        b_diff = Box(x_cur, od_ymin, gx0, od_ymax)
        b_ch = Box(gx0, od_ymin, gx1, od_ymax)
        for b in (b_diff, b_ch):
            od_boxes.append(b)
            polys.append(GdsPolygon.from_box(od_lay, od_dt, b.xmin, b.ymin, b.xmax, b.ymax))
        x_cur = gx1
    b_tail = Box(x_cur, od_ymin, od_xmax, od_ymax)
    od_boxes.append(b_tail)
    polys.append(GdsPolygon.from_box(od_lay, od_dt, b_tail.xmin, b_tail.ymin, b_tail.xmax, b_tail.ymax))

    # Gate poly fingers + top bridge
    for f in range(nf):
        gx0 = f * pitch
        gx1 = gx0 + l_nm
        for y0, y1 in ((-140, 0), (0, w_nm), (w_nm, w_nm + 100)):
            polys.append(GdsPolygon.from_box(po_lay, po_dt, gx0, y0, gx1, y1))

    if nf == 1:
        # 1-finger gate contact pad symmetric around gate center, snapped to 5nm grid
        po_top = Box(-20, w_nm + 100, 85, w_nm + 290)
        g_m1 = Box(-20, w_nm + 150, 85, w_nm + 240)
        g_co = Box(-10, w_nm + 150, 80, w_nm + 240)
        g_txt_pos = (35, w_nm + 195)
    else:
        po_top = Box(0, w_nm + 100, last_gate_r, w_nm + 290)
        g_m1 = Box(0, w_nm + 150, last_gate_r, w_nm + 240)
        gx_mid = rules.snap((0 + last_gate_r) // 2)
        g_co = Box(gx_mid - 45, w_nm + 150, gx_mid + 45, w_nm + 240)
        g_txt_pos = (gx_mid, w_nm + 195)

    polys.append(GdsPolygon.from_box(po_lay, po_dt, po_top.xmin, po_top.ymin, po_top.xmax, po_top.ymax))
    polys.append(GdsPolygon.from_box(co_lay, co_dt, g_co.xmin, g_co.ymin, g_co.xmax, g_co.ymax))
    polys.append(GdsPolygon.from_box(m1_lay, m1_dt, g_m1.xmin, g_m1.ymin, g_m1.xmax, g_m1.ymax))
    texts.append(GdsText(layer=131, texttype=0, position=g_txt_pos, string="G"))
    port_shapes_raw["G"] = [("M1", m1_lay, g_m1)]

    # S/D contacts & M1 bars (`S` at even index 0,2,...; `D` at odd index 1,3,...)
    co_cy = w_nm // 2
    for sd_idx in range(nf + 1):
        cx = -100 + sd_idx * pitch
        co_b = Box(cx - 45, co_cy - 45, cx + 45, co_cy + 45)
        m1_b = Box(cx - 45, -10, cx + 45, w_nm + 10)
        polys.append(GdsPolygon.from_box(co_lay, co_dt, co_b.xmin, co_b.ymin, co_b.xmax, co_b.ymax))
        polys.append(GdsPolygon.from_box(m1_lay, m1_dt, m1_b.xmin, m1_b.ymin, m1_b.xmax, m1_b.ymax))
        pname = "S" if (sd_idx % 2 == 0) else "D"
        texts.append(GdsText(layer=131, texttype=0, position=(cx, co_cy), string=pname))
        port_shapes_raw.setdefault(pname, []).append(("M1", m1_lay, m1_b))

    # Active implant (`NP`/`PP`) envelope
    imp_x0 = od_xmin - 130
    imp_x1 = od_xmax + 130
    imp_b1 = Box(imp_x0, 150, imp_x1, w_nm + 440)
    imp_b2 = Box(imp_x0, -340, imp_x1, w_nm + 340)
    polys.append(GdsPolygon.from_box(imp_lay, imp_dt, imp_b1.xmin, imp_b1.ymin, imp_b1.xmax, imp_b1.ymax))
    polys.append(GdsPolygon.from_box(imp_lay, imp_dt, imp_b2.xmin, imp_b2.ymin, imp_b2.xmax, imp_b2.ymax))

    if not is_pmos:
        polys.append(GdsPolygon.from_box(75, 0, imp_x0, -220, imp_x1, w_nm + 220))
    if include_b_tap:
        tap_imp_lay = rules.get_layer_id("PP", 25) if not is_pmos else rules.get_layer_id("NP", 26)
        tap_imp_dt = rules.get_datatype("PP" if not is_pmos else "NP", 0)
        tap_od = Box(-705, 0, -435, w_nm)
        tap_co = Box(-615, w_nm // 2 - 45, -525, w_nm // 2 + 45)
        tap_m1 = Box(-705, -10, -435, w_nm + 10)
        tap_imp = Box(-835, -130, -305, w_nm + 130)
        polys.append(GdsPolygon.from_box(tap_imp_lay, tap_imp_dt, tap_imp.xmin, tap_imp.ymin, tap_imp.xmax, tap_imp.ymax))
        polys.append(GdsPolygon.from_box(od_lay, od_dt, tap_od.xmin, tap_od.ymin, tap_od.xmax, tap_od.ymax))
        polys.append(GdsPolygon.from_box(co_lay, co_dt, tap_co.xmin, tap_co.ymin, tap_co.xmax, tap_co.ymax))
        polys.append(GdsPolygon.from_box(m1_lay, m1_dt, tap_m1.xmin, tap_m1.ymin, tap_m1.xmax, tap_m1.ymax))
        od_boxes.append(tap_od)
        texts.append(GdsText(layer=131, texttype=0, position=(-570, w_nm // 2), string="B"))
        port_shapes_raw.setdefault("B", []).append(("M1", m1_lay, tap_m1))
        if is_pmos:
            nw_b = Box(-925, -220, imp_x1 + 90, w_nm + 220)
            nw_boxes.append(nw_b)
            polys.append(GdsPolygon.from_box(nw_lay, nw_dt, nw_b.xmin, nw_b.ymin, nw_b.xmax, nw_b.ymax))
        else:
            polys.append(GdsPolygon.from_box(75, 0, -925, -220, imp_x1 + 90, w_nm + 220))

    xs0 = [p.bbox[0] for p in polys]
    ys0 = [p.bbox[1] for p in polys]
    xs1 = [p.bbox[2] for p in polys]
    ys1 = [p.bbox[3] for p in polys]
    raw_bbox = Box(min(xs0), min(ys0), max(xs1), max(ys1))

    return PCellTemplate(
        cell_name=f"n65_{'pch' if is_pmos else 'nch'}_nf{nf}",
        instance_name=instance_name,
        model_name=model_name,
        raw_bbox=raw_bbox,
        polygons=polys,
        texts=texts,
        port_shapes_raw=port_shapes_raw,
        od_boxes_raw=od_boxes,
        nw_boxes_raw=nw_boxes,
    )


def build_sd_swapped_template(tmpl: PCellTemplate) -> PCellTemplate:
    """Clone an even-finger `PCellTemplate` with `"S"` <-> `"D"` text & port labels swapped (`D-S-D` variant)."""
    new_texts = [
        GdsText(
            layer=t.layer,
            texttype=t.texttype,
            position=t.position,
            string=("D" if t.string == "S" else ("S" if t.string == "D" else t.string)),
        )
        for t in tmpl.texts
    ]
    new_ports: Dict[str, List[Tuple[str, int, Box]]] = {}
    for k, v in tmpl.port_shapes_raw.items():
        nk = "D" if k == "S" else ("S" if k == "D" else k)
        new_ports[nk] = list(v)
    return PCellTemplate(
        cell_name=tmpl.cell_name,
        instance_name=tmpl.instance_name,
        model_name=tmpl.model_name,
        raw_bbox=tmpl.raw_bbox,
        polygons=list(tmpl.polygons),
        texts=new_texts,
        port_shapes_raw=new_ports,
        od_boxes_raw=list(tmpl.od_boxes_raw),
        nw_boxes_raw=list(tmpl.nw_boxes_raw),
    )


def build_dummy_template(
    name: str,
    model_name: str,
    rules: Any,
    *,
    is_pmos: bool,
    base_template: Optional[PCellTemplate] = None,
    cluster_mode: str = "parametric",
) -> PCellTemplate:
    """Create a static dummy transistor template matching either Mode A (`nf=1` compact) or Mode B (full)."""
    if cluster_mode == "fixed-pcell-tight" and base_template is not None:
        return PCellTemplate(
            cell_name=f"dummy_{name}",
            instance_name=name,
            model_name=model_name,
            raw_bbox=base_template.raw_bbox,
            polygons=list(base_template.polygons),
            texts=[],
            port_shapes_raw={k: list(v) for k, v in base_template.port_shapes_raw.items()},
            od_boxes_raw=list(base_template.od_boxes_raw),
            nw_boxes_raw=list(base_template.nw_boxes_raw),
        )
    if cluster_mode == "parametric":
        w_nm = (
            base_template.od_boxes_raw[0].height
            if (base_template is not None and base_template.od_boxes_raw)
            else 200
        )
        l_nm = 65
        tmpl = build_generic_n65_active_template(
            name,
            model_name,
            rules,
            is_pmos=is_pmos,
            nf=1,
            w_nm=w_nm,
            l_nm=l_nm,
            include_b_tap=False,
        )
        return PCellTemplate(
            cell_name=f"dummy_{name}",
            instance_name=name,
            model_name=model_name,
            raw_bbox=tmpl.raw_bbox,
            polygons=tmpl.polygons,
            texts=[],
            port_shapes_raw=tmpl.port_shapes_raw,
            od_boxes_raw=tmpl.od_boxes_raw,
            nw_boxes_raw=tmpl.nw_boxes_raw,
        )
    if base_template is not None:
        stripped = strip_private_bulk_tap_template(base_template, rules, is_pmos=is_pmos)
        return PCellTemplate(
            cell_name=f"dummy_{name}",
            instance_name=name,
            model_name=model_name,
            raw_bbox=stripped.raw_bbox,
            polygons=list(stripped.polygons),
            texts=[],
            port_shapes_raw={k: list(v) for k, v in stripped.port_shapes_raw.items()},
            od_boxes_raw=list(stripped.od_boxes_raw),
            nw_boxes_raw=[],
        )
    tmpl = build_generic_n65_active_template(name, model_name, rules, is_pmos=is_pmos, nf=2)
    tmpl.texts.clear()
    return tmpl


def prepare_cluster_pcells(
    db: PlaceHierDB,
    output_dir: str | Path,
    cluster_mode: str = "parametric",
) -> Optional[Path]:
    """Prepare stripped Mode A PCells in `<output_dir>/cluster_pcells/` or preserve Mode B PCells."""
    db.cluster_mode = cluster_mode
    if cluster_mode != "parametric":
        db.cluster_pcell_dir = None
        return None

    cdir = Path(output_dir) / "cluster_pcells"
    cdir.mkdir(parents=True, exist_ok=True)
    db.cluster_pcell_dir = str(cdir)

    for inst in db.ordered_instances():
        is_pmos = db.rules.is_pmos(inst.model_name)
        try:
            nf_val = max(1, int(round(float(inst.params.get("nf", "2")))))
        except ValueError:
            nf_val = 2
        if inst.template is not None:
            stripped = strip_private_bulk_tap_template(inst.template, db.rules, is_pmos=is_pmos)
        else:
            stripped = build_generic_n65_active_template(
                inst.instance_name, inst.model_name, db.rules, is_pmos=is_pmos, nf=nf_val
            )
        inst.template = stripped
        if (
            nf_val >= 2
            and nf_val % 2 == 0
            and "S" in stripped.port_shapes_raw
            and "D" in stripped.port_shapes_raw
        ):
            inst.variants = [stripped, build_sd_swapped_template(stripped)]
        else:
            inst.variants = [stripped]
        inst.variant_idx = 0

        for pidx in inst.pin_indices:
            pin = db.pins[pidx]
            pin.raw_boxes = list(stripped.port_shapes_raw.get(pin.port_name, []))

        gds_path = cdir / f"{db.top_cell}__{inst.instance_name}.gds"
        cell = GdsCell(name=f"{db.top_cell}__{inst.instance_name}", polygons=stripped.polygons, texts=stripped.texts)
        lib = GdsLibrary(
            name=f"{db.top_cell}_CLUSTER_LIB",
            user_units_per_dbu=db.rules.unit_r,
            meters_per_dbu=1e-9,
            cells={cell.name: cell},
        )
        write_gds(lib, gds_path)

    return cdir


def compute_drc_row_step_nm(
    tmpl_left: PCellTemplate,
    mir_left: int,
    rot_left: int,
    tmpl_right: PCellTemplate,
    mir_right: int,
    rot_right: int,
    rules: Any,
    *,
    same_net_outer: bool,
    same_polarity: bool = True,
) -> int:
    """Compute exact minimum DRC horizontal center-origin step `Δx` between two row neighbors.

    - When `same_net_outer=True` and outer `M1` S/D pins can coincide cleanly with `PO >= 180nm`
      and `OD` overlapping, returns exact port-coincident abutment step (e.g. `530nm` in Mode A,
      `1060nm` for `mir=(0,1)` in Mode B, `265nm` for 1-finger->2-finger).
    - When `same_net_outer=False`, enforces `OD` break gap `>= 160nm` (no dummy-gate isolation),
      `PO >= 180nm`, `M1 >= 90nm`, `CO >= 150nm`, and no `NP-PP` implant overlap.
    """
    drc = get_front_end_drc_rules(rules)
    od_sp = max(160, drc["od_min_sp"])
    po_sp = drc["po_min_sp"]
    co_sp = drc["co_min_sp"]
    m1_sp = get_pdk_metal_spacing_nm(rules, "M1")
    od_lay = rules.get_layer_id("OD", 6)
    po_lay = rules.get_layer_id("PO", 17)
    co_lay = rules.get_layer_id("CO", 30)
    m1_lay = rules.get_layer_id("M1", 31)
    np_lay = rules.get_layer_id("NP", 26)
    pp_lay = rules.get_layer_id("PP", 25)

    def _x_boxes(tmpl: PCellTemplate, rot: int, mir: int, layer: int) -> List[Box]:
        return [
            transform_box_panda(_poly_bbox(p), tmpl.raw_bbox, 0, 0, rot, mir)
            for p in tmpl.polygons
            if p.layer == layer
        ]

    l_od = _x_boxes(tmpl_left, rot_left, mir_left, od_lay)
    r_od = _x_boxes(tmpl_right, rot_right, mir_right, od_lay)
    l_po = _x_boxes(tmpl_left, rot_left, mir_left, po_lay)
    r_po = _x_boxes(tmpl_right, rot_right, mir_right, po_lay)
    l_co = _x_boxes(tmpl_left, rot_left, mir_left, co_lay)
    r_co = _x_boxes(tmpl_right, rot_right, mir_right, co_lay)
    l_m1 = _x_boxes(tmpl_left, rot_left, mir_left, m1_lay)
    r_m1 = _x_boxes(tmpl_right, rot_right, mir_right, m1_lay)
    l_np = _x_boxes(tmpl_left, rot_left, mir_left, np_lay)
    r_np = _x_boxes(tmpl_right, rot_right, mir_right, np_lay)
    l_pp = _x_boxes(tmpl_left, rot_left, mir_left, pp_lay)
    r_pp = _x_boxes(tmpl_right, rot_right, mir_right, pp_lay)

    def _min_dx_for_pair(boxes_a: List[Box], boxes_b: List[Box], min_gap: int) -> int:
        req = 0
        for a in boxes_a:
            for b in boxes_b:
                if a.ymax > b.ymin and a.ymin < b.ymax:
                    req = max(req, a.xmax + min_gap - b.xmin)
                elif (a.ymin - b.ymax) < min_gap and (b.ymin - a.ymax) < min_gap:
                    req = max(req, a.xmax + min_gap - b.xmin)
        return req

    # Non-overlapping implant rule (`NP` must never overlap `PP`)
    dx_imp = max(
        _min_dx_for_pair(l_np, r_pp, 0),
        _min_dx_for_pair(l_pp, r_np, 0),
    )
    dx_po = _min_dx_for_pair(l_po, r_po, po_sp)

    if same_net_outer:
        # Find exact outer M1 port alignment (rightmost active S/D on left vs leftmost active S/D on right)
        l_sd_m1 = [b for b in l_m1 if b.height <= 260 and b.width <= 120]
        r_sd_m1 = [b for b in r_m1 if b.height <= 260 and b.width <= 120]
        if l_sd_m1 and r_sd_m1:
            l_outer = max(l_sd_m1, key=lambda b: b.xmax)
            r_outer = min(r_sd_m1, key=lambda b: b.xmin)
            cand_dx = l_outer.xmin - r_outer.xmin
            # Check all non-abutting M1, PO, CO, and opposite-implant constraints at cand_dx
            m1_ok = True
            for ma in l_m1:
                for mb in r_m1:
                    mb_s = mb.translated(cand_dx, 0)
                    if ma == l_outer and mb == r_outer and ma.overlap_area(mb_s) > 0:
                        continue
                    dx_g, dy_g = ma.gap_xy(mb_s)
                    if dx_g * dx_g + dy_g * dy_g < m1_sp * m1_sp:
                        m1_ok = False
                        break
                if not m1_ok:
                    break
            co_ok = True
            for ca in l_co:
                for cb in r_co:
                    cb_s = cb.translated(cand_dx, 0)
                    if ca.overlap_area(cb_s) > 0 and l_outer.contains_box(ca) and r_outer.translated(cand_dx, 0).contains_box(cb_s):
                        continue
                    dx_g, dy_g = ca.gap_xy(cb_s)
                    if dx_g * dx_g + dy_g * dy_g < co_sp * co_sp:
                        co_ok = False
                        break
                if not co_ok:
                    break
            if cand_dx >= dx_po and cand_dx >= dx_imp and m1_ok and co_ok:
                return rules.snap_up(cand_dx)

    # Hetero-net OD break (or fallback if abutment not geometrically legal)
    dx_od = _min_dx_for_pair(l_od, r_od, od_sp)
    dx_co = _min_dx_for_pair(l_co, r_co, co_sp)
    dx_m1 = _min_dx_for_pair(l_m1, r_m1, m1_sp)
    req_dx = max(dx_od, dx_po, dx_co, dx_m1, dx_imp)
    if not same_polarity:
        nw_gap = max(160, drc["nw_od"])
        req_dx = max(req_dx, _min_dx_for_pair(l_od, r_od, 2 * nw_gap))
    return rules.snap_up(req_dx)


# ---------------------------------------------------------------------------
# Micro-Environment Signature (DeviceEnvSignature), PairTransform, & D_env
# ---------------------------------------------------------------------------


@dataclass
class DeviceEnvSignature:
    """Quantitative micro-environment signature sigma_i for mismatch auditing."""

    inst_name: str
    polarity: int
    theta: int  # 0 or 180 (vertical gate constraint)
    mirror_flag: int
    lod_stress: float
    wpe_distances: Tuple[int, int, int, int]  # (dist_left, dist_right, dist_bottom, dist_top)
    neighbor_multiset: Dict[int, str]         # {-2, -1, +1, +2} -> category
    ose_od_length_nm: int
    m1_m2_coverage: Tuple[float, float] = (0.0, 0.0)
    terminal_contacts: Tuple[int, int, int] = (0, 0, 0)  # (D, G, S)

    @property
    def contact_count(self) -> int:
        return int(sum(self.terminal_contacts))


@dataclass
class PairTransform:
    """Generalized isometric pair mapping T_ij between symmetric instances (i, j)."""

    left_inst: str
    right_inst: str
    transform_type: str  # "vertical_mirror", "horizontal_mirror", "translation", "central"
    axis_x: int
    axis_y: int
    dx: int = 0
    dy: int = 0


def infer_pair_transform(
    li: PlaceInstance,
    ri: PlaceInstance,
    axis_x: int = 0,
    axis_y: int = 0,
) -> PairTransform:
    """Automatically classify the local spatial relationship T_ij between `(li, ri)`."""
    lb = li.bbox
    rb = ri.bbox
    rot_l = int(li.rotate_time) % 360
    rot_r = int(ri.rotate_time) % 360
    mir_l = 1 if li.mirror_flag else 0
    mir_r = 1 if ri.mirror_flag else 0

    if rot_l == rot_r and mir_l != mir_r and abs(lb.ymin - rb.ymin) <= 5:
        local_ax = axis_x if (axis_x != 0 and abs((lb.xmin + rb.xmax) - 2 * axis_x) <= 5) else (lb.xmin + rb.xmax) // 2
        return PairTransform(
            left_inst=li.instance_name,
            right_inst=ri.instance_name,
            transform_type="vertical_mirror",
            axis_x=local_ax,
            axis_y=axis_y,
            dx=rb.xmin - lb.xmin,
            dy=0,
        )
    exp_h_rot, exp_h_mir = mirror_partner_orientation(rot_l, mir_l, vertical_axis=False)
    if abs(lb.xmin - rb.xmin) <= 5 and (rot_r, mir_r) == (exp_h_rot, exp_h_mir):
        local_ay = axis_y if (axis_y != 0 and abs((lb.ymin + rb.ymax) - 2 * axis_y) <= 5) else (lb.ymin + rb.ymax) // 2
        return PairTransform(
            left_inst=li.instance_name,
            right_inst=ri.instance_name,
            transform_type="horizontal_mirror",
            axis_x=axis_x,
            axis_y=local_ay,
            dx=0,
            dy=rb.ymin - lb.ymin,
        )
    if rot_l == rot_r and mir_l == mir_r:
        return PairTransform(
            left_inst=li.instance_name,
            right_inst=ri.instance_name,
            transform_type="translation",
            axis_x=axis_x,
            axis_y=axis_y,
            dx=rb.xmin - lb.xmin,
            dy=rb.ymin - lb.ymin,
        )
    local_ax = (lb.xmin + rb.xmax) // 2
    local_ay = (lb.ymin + rb.ymax) // 2
    return PairTransform(
        left_inst=li.instance_name,
        right_inst=ri.instance_name,
        transform_type="central",
        axis_x=local_ax,
        axis_y=local_ay,
        dx=rb.xmin - lb.xmin,
        dy=rb.ymin - lb.ymin,
    )


def _merge_horizontal_od_islands(od_boxes: Sequence[Tuple[str, Box]], y_tol: int = 20) -> List[Box]:
    """Merge abutting/overlapping OD boxes into continuous OD islands."""
    if not od_boxes:
        return []
    sorted_od = sorted([b for _, b in od_boxes], key=lambda b: (b.ymin, b.xmin))
    islands: List[Box] = []
    for b in sorted_od:
        merged = False
        for idx, isl in enumerate(islands):
            if abs(isl.ymin - b.ymin) <= y_tol and abs(isl.ymax - b.ymax) <= y_tol:
                if b.xmin <= isl.xmax + 5 and b.xmax >= isl.xmin - 5:
                    islands[idx] = isl.union(b)
                    merged = True
                    break
        if not merged:
            islands.append(b)
    # Iteratively merge chained OD islands
    changed = True
    while changed:
        changed = False
        for i in range(len(islands)):
            for j in range(i + 1, len(islands)):
                if abs(islands[i].ymin - islands[j].ymin) <= y_tol and abs(islands[i].ymax - islands[j].ymax) <= y_tol:
                    if islands[i].xmin <= islands[j].xmax + 5 and islands[i].xmax >= islands[j].xmin - 5:
                        islands[i] = islands[i].union(islands[j])
                        islands.pop(j)
                        changed = True
                        break
            if changed:
                break
    return islands


def _rects_union_area_in_target(rects: Sequence[Box], target: Box) -> int:
    """Exact 2D union area of `rects` clipped to `target`."""
    clipped: List[Box] = []
    xs = {target.xmin, target.xmax}
    ys = {target.ymin, target.ymax}
    for r in rects:
        cx0 = max(target.xmin, r.xmin)
        cy0 = max(target.ymin, r.ymin)
        cx1 = min(target.xmax, r.xmax)
        cy1 = min(target.ymax, r.ymax)
        if cx0 < cx1 and cy0 < cy1:
            clipped.append(Box(cx0, cy0, cx1, cy1))
            xs.add(cx0)
            xs.add(cx1)
            ys.add(cy0)
            ys.add(cy1)
    if not clipped:
        return 0
    sx = sorted(xs)
    sy = sorted(ys)
    area = 0
    for i in range(len(sx) - 1):
        x0, x1 = sx[i], sx[i + 1]
        dx = x1 - x0
        for j in range(len(sy) - 1):
            y0, y1 = sy[j], sy[j + 1]
            if any(c.xmin <= x0 and c.xmax >= x1 and c.ymin <= y0 and c.ymax >= y1 for c in clipped):
                area += dx * (y1 - y0)
    return area


def compute_all_env_signatures(
    db: PlaceHierDB,
    well_bounds: Optional[Sequence[Box] | Dict[int, Box]] = None,
    well_bounds_by_pol: Optional[Dict[int, Box]] = None,
) -> Dict[str, DeviceEnvSignature]:
    """Compute real-time `DeviceEnvSignature` for every active instance in `db`."""
    rules = db.rules
    od_lay = rules.get_layer_id("OD", 6)
    po_lay = rules.get_layer_id("PO", 17)
    co_lay = rules.get_layer_id("CO", 30)
    m1_lay = rules.get_layer_id("M1", 31)
    m2_lay = rules.get_layer_id("M2", 32)

    od_by_pol: Dict[int, List[Tuple[str, Box]]] = {-1: [], 1: [], 0: []}
    m1_all_boxes: List[Box] = []
    m2_all_boxes: List[Box] = []
    # Physical poly gate fingers: (cx, cy, owner_name, is_dummy, owner_u_od, is_clk_agg)
    fingers_by_pol: Dict[int, List[Tuple[int, int, str, bool, Box, bool]]] = {-1: [], 1: [], 0: []}
    inst_finger_cxs: Dict[str, List[int]] = {}
    inst_u_od: Dict[str, Box] = {}
    pitch_samples: List[int] = []

    def _inst_has_clk(inst: PlaceInstance) -> bool:
        for plabel, hnet in inst.ports_by_index:
            if plabel == "G" and hnet in db.nets and db.nets[hnet].is_aggressor:
                return True
        return False

    def _active_od_boxes_for_tmpl(tmpl: Optional[PCellTemplate], x: int, y: int, rot: int, mir: int) -> List[Box]:
        if tmpl is None:
            return []
        po_boxes = [
            transform_box_panda(_poly_bbox(p), tmpl.raw_bbox, x, y, rot, mir)
            for p in tmpl.polygons
            if p.layer == po_lay
        ]
        od_boxes = [
            transform_box_panda(_poly_bbox(p), tmpl.raw_bbox, x, y, rot, mir)
            for p in tmpl.polygons
            if p.layer == od_lay
        ]
        if not po_boxes:
            return od_boxes
        po_union = Box(
            min(b.xmin for b in po_boxes) - 200,
            min(b.ymin for b in po_boxes) - 50,
            max(b.xmax for b in po_boxes) + 200,
            max(b.ymax for b in po_boxes) + 50,
        )
        act_ods = [b for b in od_boxes if b.intersects(po_union, proper=False)]
        return act_ods if act_ods else od_boxes

    def _gate_po_fingers(tmpl: Optional[PCellTemplate], x: int, y: int, rot: int, mir: int, u_od: Box) -> List[Box]:
        if tmpl is None:
            return []
        raw_po = [
            transform_box_panda(_poly_bbox(p), tmpl.raw_bbox, x, y, rot, mir)
            for p in tmpl.polygons
            if p.layer == po_lay
        ]
        # Gate fingers overlap active OD height and are narrower than gate contact bridge
        fingers = [
            tb
            for tb in raw_po
            if tb.height <= max(260, u_od.height + 20)
            and tb.ymin >= u_od.ymin - 5
            and tb.ymax <= u_od.ymax + 5
            and tb.width <= 150
        ]
        # Deduplicate split PO segments with identical X intervals
        by_x: Dict[Tuple[int, int], Box] = {}
        for f in fingers:
            key = (f.xmin, f.xmax)
            if key in by_x:
                by_x[key] = by_x[key].union(f)
            else:
                by_x[key] = f
        return sorted(by_x.values(), key=lambda b: b.xmin)

    for inst in db.ordered_instances():
        pol = 1 if rules.is_pmos(inst.model_name) else (-1 if rules.is_nmos(inst.model_name) else 0)
        tmpl = inst.active_template()
        ods = _active_od_boxes_for_tmpl(tmpl, inst.x, inst.y, inst.rotate_time, inst.mirror_flag)
        for b in ods:
            od_by_pol[pol].append((inst.instance_name, b))
        u_od = (
            Box(min(b.xmin for b in ods), min(b.ymin for b in ods), max(b.xmax for b in ods), max(b.ymax for b in ods))
            if ods
            else inst.bbox
        )
        inst_u_od[inst.instance_name] = u_od
        po_fingers = _gate_po_fingers(tmpl, inst.x, inst.y, inst.rotate_time, inst.mirror_flag, u_od)
        if not po_fingers:
            po_fingers = [Box(u_od.center[0] - 32, u_od.ymin, u_od.center[0] + 32, u_od.ymax)]
        fcxs = sorted(pf.center[0] for pf in po_fingers)
        inst_finger_cxs[inst.instance_name] = fcxs
        for k in range(len(fcxs) - 1):
            if fcxs[k + 1] > fcxs[k]:
                pitch_samples.append(fcxs[k + 1] - fcxs[k])
        is_clk = _inst_has_clk(inst)
        for fcx in fcxs:
            fingers_by_pol[pol].append((fcx, u_od.center[1], inst.instance_name, False, u_od, is_clk))
        if tmpl is not None:
            for p in tmpl.polygons:
                if p.layer in (m1_lay, m2_lay):
                    tb = transform_box_panda(_poly_bbox(p), tmpl.raw_bbox, inst.x, inst.y, inst.rotate_time, inst.mirror_flag)
                    if p.layer == m1_lay:
                        m1_all_boxes.append(tb)
                    else:
                        m2_all_boxes.append(tb)

    for dum in db.dummy_instances:
        ods = _active_od_boxes_for_tmpl(dum.template, dum.x, dum.y, dum.rotate_time, dum.mirror_flag)
        for b in ods:
            od_by_pol[dum.polarity].append((dum.name, b))
        u_od = (
            Box(min(b.xmin for b in ods), min(b.ymin for b in ods), max(b.xmax for b in ods), max(b.ymax for b in ods))
            if ods
            else dum.bbox
        )
        po_fingers = _gate_po_fingers(dum.template, dum.x, dum.y, dum.rotate_time, dum.mirror_flag, u_od)
        if not po_fingers:
            po_fingers = [Box(u_od.center[0] - 32, u_od.ymin, u_od.center[0] + 32, u_od.ymax)]
        fcxs = sorted(pf.center[0] for pf in po_fingers)
        for k in range(len(fcxs) - 1):
            if fcxs[k + 1] > fcxs[k]:
                pitch_samples.append(fcxs[k + 1] - fcxs[k])
        for fcx in fcxs:
            fingers_by_pol[dum.polarity].append((fcx, u_od.center[1], dum.name, True, u_od, False))
        if dum.template is not None:
            for p in dum.template.polygons:
                if p.layer in (m1_lay, m2_lay):
                    tb = transform_box_panda(_poly_bbox(p), dum.template.raw_bbox, dum.x, dum.y, dum.rotate_time, dum.mirror_flag)
                    if p.layer == m1_lay:
                        m1_all_boxes.append(tb)
                    else:
                        m2_all_boxes.append(tb)

    for rec in db.post_metals_tagged:
        glay = int(rec.get("gds_layer", 0))
        if glay == m1_lay:
            m1_all_boxes.append(Box(*rec["bbox"]))
        elif glay == m2_lay:
            m2_all_boxes.append(Box(*rec["bbox"]))

    poly_pitch_nm = min(pitch_samples) if pitch_samples else 265
    scan_window_nm = 2.5 * float(poly_pitch_nm)

    islands_by_pol: Dict[int, List[Box]] = {
        pol: _merge_horizontal_od_islands(lst) for pol, lst in od_by_pol.items()
    }

    core_bb = db.compute_core_bbox()
    for dum in db.dummy_instances:
        core_bb = core_bb.union(dum.bbox)

    # Resolve real N-Well boundaries (including pickup expansion when provided or via synthesize_nwells)
    nwell_list: List[Box] = []
    if well_bounds is not None:
        if isinstance(well_bounds, dict):
            if 1 in well_bounds:
                nwell_list = [well_bounds[1]]
        else:
            nwell_list = list(well_bounds)
    elif well_bounds_by_pol is not None:
        if 1 in well_bounds_by_pol:
            nwell_list = [well_bounds_by_pol[1]]
    elif db.nwell_boxes:
        nwell_list = list(db.nwell_boxes)
    else:
        from .post_place import synthesize_nwells
        nwell_list = synthesize_nwells(db)

    abut_set = set()
    for a, b in db.abutment_pairs:
        abut_set.add((a, b))
        abut_set.add((b, a))

    sigs: Dict[str, DeviceEnvSignature] = {}
    for inst in db.ordered_instances():
        pol = 1 if rules.is_pmos(inst.model_name) else (-1 if rules.is_nmos(inst.model_name) else 0)
        u_od = inst_u_od.get(inst.instance_name, inst.bbox)

        isl_box = u_od
        for cand_isl in islands_by_pol.get(pol, []):
            if cand_isl.intersects(u_od, proper=False) and abs(cand_isl.ymin - u_od.ymin) <= 20:
                isl_box = cand_isl
                break

        tmpl = inst.active_template()
        po_fingers = _gate_po_fingers(tmpl, inst.x, inst.y, inst.rotate_time, inst.mirror_flag, u_od)
        if not po_fingers:
            po_fingers = [Box(u_od.center[0] - 32, u_od.ymin, u_od.center[0] + 32, u_od.ymax)]

        # BSIM4 LOD metric across fingers
        lod_sum = 0.0
        for pf in po_fingers:
            l_gate = max(65, pf.width)
            sa = max(20, pf.xmin - isl_box.xmin)
            sb = max(20, isl_box.xmax - pf.xmax)
            lod_sum += (1.0 / (sa + 0.5 * l_gate)) + (1.0 / (sb + 0.5 * l_gate))
        lod_stress = lod_sum / max(1, len(po_fingers))

        # Real WPE distances (PMOS: to enclosing N-Well edges; NMOS: to nearest PMOS N-Well boundary, capped at 3000nm)
        if pol > 0:
            if nwell_list:
                wb = next((nw for nw in nwell_list if nw.contains_box(u_od)), None)
                if wb is None:
                    wb = max(
                        nwell_list,
                        key=lambda nw: (nw.overlap_area(u_od), -u_od.euclidean_distance(nw)),
                    )
            else:
                wb = core_bb
            wpe = (
                max(0, u_od.xmin - wb.xmin),
                max(0, wb.xmax - u_od.xmax),
                max(0, u_od.ymin - wb.ymin),
                max(0, wb.ymax - u_od.ymax),
            )
        else:
            if not nwell_list:
                wpe = (3000, 3000, 3000, 3000)
            else:
                d_left, d_right, d_bot, d_top = 3000, 3000, 3000, 3000
                for wb in nwell_list:
                    if wb.xmax <= u_od.xmin:
                        d_left = min(d_left, u_od.xmin - wb.xmax)
                    elif wb.xmin <= u_od.xmin:
                        d_left = min(d_left, u_od.xmin - wb.xmin)
                    if wb.xmin >= u_od.xmax:
                        d_right = min(d_right, wb.xmin - u_od.xmax)
                    elif wb.xmax >= u_od.xmax:
                        d_right = min(d_right, wb.xmax - u_od.xmax)
                    if wb.ymax <= u_od.ymin:
                        d_bot = min(d_bot, u_od.ymin - wb.ymax)
                    elif wb.ymin <= u_od.ymin:
                        d_bot = min(d_bot, u_od.ymin - wb.ymin)
                    if wb.ymin >= u_od.ymax:
                        d_top = min(d_top, wb.ymin - u_od.ymax)
                    elif wb.ymax >= u_od.ymax:
                        d_top = min(d_top, wb.ymax - u_od.ymax)
                wpe = (min(3000, d_left), min(3000, d_right), min(3000, d_bot), min(3000, d_top))

        # M1 & M2 coverage fraction over active OD
        od_area = max(1, u_od.area)
        cov_m1 = min(1.0, _rects_union_area_in_target(m1_all_boxes, u_od) / float(od_area))
        cov_m2 = min(1.0, _rects_union_area_in_target(m2_all_boxes, u_od) / float(od_area))

        # Terminal CO contact counts (D, G, S)
        c_d, c_g, c_s = 0, 0, 0
        if tmpl is not None:
            pboxes = inst.transformed_port_boxes()
            d_m1 = [b for _, lay, b in pboxes.get("D", []) if lay == m1_lay]
            g_m1 = [b for _, lay, b in pboxes.get("G", []) if lay == m1_lay]
            s_m1 = [b for _, lay, b in pboxes.get("S", []) if lay == m1_lay]
            for p in tmpl.polygons:
                if p.layer == co_lay:
                    cb = transform_box_panda(_poly_bbox(p), tmpl.raw_bbox, inst.x, inst.y, inst.rotate_time, inst.mirror_flag)
                    if any(cb.touches_or_overlaps(mb) for mb in d_m1):
                        c_d += 1
                    elif any(cb.touches_or_overlaps(mb) for mb in g_m1):
                        c_g += 1
                    elif any(cb.touches_or_overlaps(mb) for mb in s_m1):
                        c_s += 1

        # Scan physical +-1, +-2 poly gate fingers within 2.5 * poly_pitch_nm in same row
        nb_map: Dict[int, str] = {-2: "none", -1: "none", 1: "none", 2: "none"}
        my_fcxs = inst_finger_cxs.get(inst.instance_name, [u_od.center[0]])
        my_left_cx = min(my_fcxs)
        my_right_cx = max(my_fcxs)
        row_fingers = [
            f for f in fingers_by_pol.get(pol, [])
            if abs(f[1] - u_od.center[1]) <= 200 and f[2] != inst.instance_name
        ]
        left_fingers = sorted(
            [f for f in row_fingers if f[0] < my_left_cx and (my_left_cx - f[0]) <= scan_window_nm],
            key=lambda f: f[0],
            reverse=True,
        )
        right_fingers = sorted(
            [f for f in row_fingers if f[0] > my_right_cx and (f[0] - my_right_cx) <= scan_window_nm],
            key=lambda f: f[0],
        )

        def _classify_finger(f_entry: Tuple[int, int, str, bool, Box, bool]) -> str:
            _, _, nb_name, nb_is_dum, nb_od, nb_is_clk = f_entry
            is_abut = (inst.instance_name, nb_name) in abut_set or isl_box.contains_box(nb_od)
            if nb_is_dum:
                return "static_dummy"
            if nb_is_clk:
                return "clk_aggressor_abut" if is_abut else "clk_aggressor_isolated"
            if is_abut:
                return "same_net_active"
            return "diff_net_active"

        for idx, offset in enumerate((-1, -2)):
            if idx < len(left_fingers):
                nb_map[offset] = _classify_finger(left_fingers[idx])
        for idx, offset in enumerate((1, 2)):
            if idx < len(right_fingers):
                nb_map[offset] = _classify_finger(right_fingers[idx])

        sigs[inst.instance_name] = DeviceEnvSignature(
            inst_name=inst.instance_name,
            polarity=pol,
            theta=int(inst.rotate_time) % 360,
            mirror_flag=int(inst.mirror_flag),
            lod_stress=lod_stress,
            wpe_distances=wpe,
            neighbor_multiset=nb_map,
            ose_od_length_nm=isl_box.width,
            m1_m2_coverage=(round(cov_m1, 4), round(cov_m2, 4)),
            terminal_contacts=(c_d, c_g, c_s),
        )
    return sigs


def compute_pair_env_distance(
    sig_i: DeviceEnvSignature,
    sig_j: DeviceEnvSignature,
    transform: PairTransform,
) -> float:
    """Compute micro-environment mismatch distance `D_env(i, j)` under `T_ij`."""
    penalty = 0.0

    # Vertical gate hard constraint
    if sig_i.theta not in (0, 180) or sig_j.theta not in (0, 180):
        penalty += 200.0

    ttype = transform.transform_type
    if ttype in ("vertical_mirror", "translation"):
        if sig_i.theta != sig_j.theta:
            penalty += 100.0
    elif ttype in ("horizontal_mirror", "central"):
        expected_j = (180 - sig_i.theta) % 360 if ttype == "horizontal_mirror" else (sig_i.theta + 180) % 360
        if sig_j.theta != expected_j:
            penalty += 100.0

    # Neighbor multiset equivalence under T_ij
    flip_x = ttype in ("vertical_mirror", "central")
    for k in (-2, -1, 1, 2):
        mapped_k = -k if flip_x else k
        if sig_i.neighbor_multiset.get(k, "none") != sig_j.neighbor_multiset.get(mapped_k, "none"):
            penalty += 50.0

    # Continuous physical stress mismatch (LOD, WPE, OSE, contact count)
    lod_ref = max(1e-6, 0.5 * (sig_i.lod_stress + sig_j.lod_stress))
    lod_err = ((sig_i.lod_stress - sig_j.lod_stress) / lod_ref) ** 2

    wi = sig_i.wpe_distances
    wj = sig_j.wpe_distances
    if ttype == "vertical_mirror":
        wj_mapped = (wj[1], wj[0], wj[2], wj[3])
    elif ttype == "horizontal_mirror":
        wj_mapped = (wj[0], wj[1], wj[3], wj[2])
    elif ttype == "central":
        wj_mapped = (wj[1], wj[0], wj[3], wj[2])
    else:
        wj_mapped = wj
    wpe_err = sum(((a - b) / 200.0) ** 2 for a, b in zip(wi, wj_mapped))

    ose_ref = max(100.0, 0.5 * (sig_i.ose_od_length_nm + sig_j.ose_od_length_nm))
    ose_err = ((sig_i.ose_od_length_nm - sig_j.ose_od_length_nm) / ose_ref) ** 2
    cov_err = sum(((a - b) / 0.10) ** 2 for a, b in zip(sig_i.m1_m2_coverage, sig_j.m1_m2_coverage))
    co_err = float(sum(abs(a - b) for a, b in zip(sig_i.terminal_contacts, sig_j.terminal_contacts)))

    return penalty + lod_err + wpe_err + ose_err + cov_err + co_err


def _parse_spice_length_um(raw_val: Any) -> Optional[float]:
    """Parse SPICE dimension string (`200n`, `0.4u`, `1e-6`, `2u`) into micrometers (`um`)."""
    if raw_val is None:
        return None
    s = str(raw_val).strip().lower()
    if not s:
        return None
    scale_map = {
        "f": 1e-9,
        "p": 1e-6,
        "n": 1e-3,
        "u": 1.0,
        "m": 1e3,
    }
    if s.endswith("um"):
        s = s[:-1]
    elif s.endswith("nm"):
        s = s[:-1]
    suffix = s[-1]
    if suffix in scale_map:
        try:
            return max(0.0, float(s[:-1]) * scale_map[suffix])
        except ValueError:
            return None
    try:
        val = float(s)
        if val <= 0.0:
            return None
        return val * 1e6 if val < 0.01 else val
    except ValueError:
        return None


def compute_bsim4_net_junction_cap_ff(db: PlaceHierDB) -> Dict[str, float]:
    """Compute chain-state-aware BSIM4 diffusion junction capacitance `C_junc(n)` (fF) per net.

    Shared abutting outer S/D nodes have `P_STI = 0` on the shared side, yielding strictly
    smaller `C_junc` than isolated OD-break ends while remaining strictly non-negative.
    """
    rules = db.rules
    od_lay = rules.get_layer_id("OD", 6)
    abut_counts: Dict[str, int] = {}
    abut_partners: Dict[str, List[str]] = {}
    for a, b in db.abutment_pairs:
        abut_counts[a] = abut_counts.get(a, 0) + 1
        abut_counts[b] = abut_counts.get(b, 0) + 1
        abut_partners.setdefault(a, []).append(b)
        abut_partners.setdefault(b, []).append(a)

    c_junc: Dict[str, float] = {n: 0.0 for n in db.nets}
    for inst in db.ordered_instances():
        pol = 1 if rules.is_pmos(inst.model_name) else -1
        coeff = N65_BSIM4_JUNCTION_COEFFS[pol]
        nf = int(float(inst.params.get("nf", "2"))) if "nf" in inst.params else 2

        w_um = _parse_spice_length_um(inst.params.get("w"))
        if w_um is None:
            tmpl = inst.active_template()
            if tmpl is not None and tmpl.od_boxes_raw:
                od_hs = [b.height for b in tmpl.od_boxes_raw]
                w_um = max(od_hs) / 1000.0
            elif tmpl is not None:
                od_hs = [Box(*p.bbox).height for p in tmpl.polygons if p.layer == od_lay]
                w_um = (max(od_hs) / 1000.0) if od_hs else 0.200
            else:
                w_um = 0.200

        l_sd_outer_um = 0.175
        l_sd_mid_um = 0.200

        ports_map = {pl: hnet for pl, hnet in inst.ports_by_index}
        s_net = ports_map.get("S", "")
        d_net = ports_map.get("D", "")

        n_shared_outer = min(2, abut_counts.get(inst.instance_name, 0))
        if nf == 1:
            # 1 S outer + 1 D outer: check which outer end(s) share diffusion with abutting partners
            s_shared = False
            d_shared = False
            pboxes = inst.transformed_port_boxes()
            s_m1 = [b for _, _, b in pboxes.get("S", [])]
            d_m1 = [b for _, _, b in pboxes.get("D", [])]
            for pname in abut_partners.get(inst.instance_name, []):
                part = db.instances.get(pname)
                if part is None:
                    continue
                part_pboxes = part.transformed_port_boxes()
                part_sd = [b for _, _, b in part_pboxes.get("S", []) + part_pboxes.get("D", [])]
                part_pmap = {pl: hn for pl, hn in part.ports_by_index}
                hit_geom = False
                if s_m1 and part_sd and any(sb.touches_or_overlaps(pb) for sb in s_m1 for pb in part_sd):
                    s_shared = True
                    hit_geom = True
                if d_m1 and part_sd and any(dbx.touches_or_overlaps(pb) for dbx in d_m1 for pb in part_sd):
                    d_shared = True
                    hit_geom = True
                if not hit_geom:
                    if s_net and s_net in (part_pmap.get("S", ""), part_pmap.get("D", "")):
                        s_shared = True
                    elif d_net and d_net in (part_pmap.get("S", ""), part_pmap.get("D", "")):
                        d_shared = True
            if n_shared_outer >= 2:
                s_shared = True
                d_shared = True
            elif n_shared_outer == 1 and not s_shared and not d_shared:
                s_shared = True

            area_um2 = w_um * l_sd_outer_um
            p_gate_um = w_um
            if s_net in c_junc:
                p_sti_s = (2 * l_sd_outer_um) if s_shared else (w_um + 2 * l_sd_outer_um)
                factor_s = 0.5 if s_shared else 1.0
                c_junc[s_net] += factor_s * (
                    coeff.cj_ff_per_um2 * area_um2
                    + coeff.cjswg_ff_per_um * p_gate_um
                    + coeff.cjsw_ff_per_um * p_sti_s
                )
            if d_net in c_junc:
                p_sti_d = (2 * l_sd_outer_um) if d_shared else (w_um + 2 * l_sd_outer_um)
                factor_d = 0.5 if d_shared else 1.0
                c_junc[d_net] += factor_d * (
                    coeff.cj_ff_per_um2 * area_um2
                    + coeff.cjswg_ff_per_um * p_gate_um
                    + coeff.cjsw_ff_per_um * p_sti_d
                )
        else:
            # nf >= 2: 2 outer regions + (nf // 2) middle regions (`D-S-D` if variant_idx == 1 else `S-D-S`)
            is_dsd = (nf % 2 == 0) and (inst.variant_idx == 1)
            outer_net = d_net if is_dsd else s_net
            mid_net = s_net if is_dsd else d_net
            outer_area = w_um * l_sd_outer_um
            for k in range(2):
                is_shared = k < n_shared_outer
                p_sti = (2 * l_sd_outer_um) if is_shared else (w_um + 2 * l_sd_outer_um)
                factor = 0.5 if is_shared else 1.0
                if outer_net in c_junc:
                    c_junc[outer_net] += factor * (
                        coeff.cj_ff_per_um2 * outer_area
                        + coeff.cjswg_ff_per_um * w_um
                        + coeff.cjsw_ff_per_um * p_sti
                    )
            n_mid = max(1, nf // 2)
            mid_area = w_um * l_sd_mid_um
            if mid_net in c_junc:
                c_junc[mid_net] += n_mid * (
                    coeff.cj_ff_per_um2 * mid_area
                    + coeff.cjswg_ff_per_um * (2 * w_um)
                    + coeff.cjsw_ff_per_um * (2 * l_sd_mid_um)
                )

    return c_junc
