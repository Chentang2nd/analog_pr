"""Post-Placement Engine: Contiguous NWELL, N+ Well Pickup, Tight P+ Guard Ring,
Safe S==Bulk / Static Dummy Ties, and M6/VIA5..VIA1 Power Stack Synthesis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .db import Box, PlaceHierDB
from .gds_io import GdsPolygon
from .pdk_rules import (
    compute_required_metal_spacing,
    extract_via_rules,
    get_front_end_drc_rules,
    get_pdk_metal_spacing_nm,
)


@dataclass
class PostPlaceSummary:
    """Metadata describing synthesized post-placement layout structures."""

    nwell_boxes: List[Box] = field(default_factory=list)
    nwell_pickup_boxes: List[Box] = field(default_factory=list)
    guard_ring_inner_bbox: Box = field(default_factory=lambda: Box(0, 0, 0, 0))
    guard_ring_outer_bbox: Box = field(default_factory=lambda: Box(0, 0, 0, 0))
    guard_ring_contact_count: int = 0
    pickup_contact_count: int = 0
    latchup_max_tap_distance_nm: float = 0.0
    vdd_stripe_bbox: Box = field(default_factory=lambda: Box(0, 0, 0, 0))
    vss_stripe_bbox: Box = field(default_factory=lambda: Box(0, 0, 0, 0))
    total_post_polygons: int = 0


def _snap_grid_up(val: int, step: int) -> int:
    rem = val % step
    return val if rem == 0 else val + (step - rem)


def _snap_grid_down(val: int, step: int) -> int:
    rem = val % step
    return val if rem == 0 else val - rem


def _box_to_gds_poly(box: Box, layer: int, datatype: int = 0) -> GdsPolygon:
    return GdsPolygon.from_box(layer, datatype, box.xmin, box.ymin, box.xmax, box.ymax)


def synthesize_nwells(
    db: PlaceHierDB,
    extra_pmos_od_boxes: Optional[Sequence[Box]] = None,
) -> List[Box]:
    """Synthesize contiguous NWELL (`NW`, layer 3) rectangle(s) enclosing all PMOS OD by `nw_od_nm`
    while strictly avoiding any NMOS OD + `nw_od_nm` keepout."""
    rules = db.rules
    nw_od = rules.nw_od_nm

    pmos_req_boxes: List[Box] = []
    nmos_keepout_boxes: List[Box] = []

    for inst in db.ordered_instances():
        if rules.is_pmos(inst.model_name):
            inst_parts: List[Box] = []
            for od_b in inst.transformed_od_boxes():
                inst_parts.append(od_b.expanded(nw_od))
            for nw_b in inst.transformed_nw_boxes():
                inst_parts.append(nw_b)
            if inst_parts:
                pmos_req_boxes.append(
                    Box(
                        min(b.xmin for b in inst_parts),
                        min(b.ymin for b in inst_parts),
                        max(b.xmax for b in inst_parts),
                        max(b.ymax for b in inst_parts),
                    )
                )
        elif rules.is_nmos(inst.model_name):
            for od_b in inst.transformed_od_boxes():
                nmos_keepout_boxes.append(od_b.expanded(nw_od))

    for dum in db.dummy_instances:
        if dum.polarity > 0:
            for od_b in dum.transformed_od_boxes():
                pmos_req_boxes.append(od_b.expanded(nw_od))
            for nw_b in dum.transformed_nw_boxes():
                pmos_req_boxes.append(nw_b)
        elif dum.polarity < 0:
            for od_b in dum.transformed_od_boxes():
                nmos_keepout_boxes.append(od_b.expanded(nw_od))

    if extra_pmos_od_boxes:
        for od_b in extra_pmos_od_boxes:
            pmos_req_boxes.append(od_b.expanded(nw_od))

    if not pmos_req_boxes:
        return []

    def _conflicts_nmos(cand: Box) -> bool:
        return any(cand.overlaps(nb) for nb in nmos_keepout_boxes)

    single_nw = Box(
        rules.snap_down(min(b.xmin for b in pmos_req_boxes)),
        rules.snap_down(min(b.ymin for b in pmos_req_boxes)),
        rules.snap_up(max(b.xmax for b in pmos_req_boxes)),
        rules.snap_up(max(b.ymax for b in pmos_req_boxes)),
    )
    if not _conflicts_nmos(single_nw):
        return [single_nw]

    clusters: List[Box] = [
        Box(rules.snap_down(b.xmin), rules.snap_down(b.ymin), rules.snap_up(b.xmax), rules.snap_up(b.ymax))
        for b in pmos_req_boxes
    ]
    merged_any = True
    while merged_any and len(clusters) > 1:
        merged_any = False
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                u = clusters[i].union(clusters[j])
                if not _conflicts_nmos(u):
                    clusters[i] = u
                    clusters.pop(j)
                    merged_any = True
                    break
            if merged_any:
                break
    return clusters


def _generate_ring_contacts(strip: Box, horizontal: bool, co_size: int, co_pitch: int, end_margin: int) -> List[Box]:
    """Populate `CO` square contacts along the centerline of a Guard Ring / Pickup strip."""
    contacts: List[Box] = []
    half = co_size // 2
    if horizontal:
        cy = (strip.ymin + strip.ymax) // 2
        x_start = strip.xmin + end_margin + half
        x_end = strip.xmax - end_margin - half
        if x_end < x_start:
            cx = (strip.xmin + strip.xmax) // 2
            if strip.width >= co_size + 20:
                contacts.append(Box(cx - half, cy - half, cx + half, cy + half))
            return contacts
        span = x_end - x_start
        n_cuts = max(1, span // co_pitch + 1)
        actual_span = (n_cuts - 1) * co_pitch
        x0 = (strip.xmin + strip.xmax - actual_span) // 2
        for k in range(n_cuts):
            cx = x0 + k * co_pitch
            contacts.append(Box(cx - half, cy - half, cx + half, cy + half))
    else:
        cx = (strip.xmin + strip.xmax) // 2
        y_start = strip.ymin + end_margin + half
        y_end = strip.ymax - end_margin - half
        if y_end < y_start:
            cy = (strip.ymin + strip.ymax) // 2
            if strip.height >= co_size + 20:
                contacts.append(Box(cx - half, cy - half, cx + half, cy + half))
            return contacts
        span = y_end - y_start
        n_cuts = max(1, span // co_pitch + 1)
        actual_span = (n_cuts - 1) * co_pitch
        y0 = (strip.ymin + strip.ymax - actual_span) // 2
        for k in range(n_cuts):
            cy = y0 + k * co_pitch
            contacts.append(Box(cx - half, cy - half, cx + half, cy + half))
    return contacts


def _run_legacy_post_placement(db: PlaceHierDB) -> PostPlaceSummary:
    """Original Paprika post-placement (preserved 100% for legacy modes & tests)."""
    rules = db.rules
    cfg = db.shared_cfg

    nw_layer = rules.get_layer_id("NW", 3)
    od_layer = rules.get_layer_id("OD", 6)
    pp_layer = rules.get_layer_id("PP", 25)
    co_layer = rules.get_layer_id("CO", 30)
    m1_layer = rules.get_layer_id("M1", 31)
    m6_layer = rules.get_layer_id("M6", 36)

    nw_dt = rules.get_datatype("NW", 0)
    od_dt = rules.get_datatype("OD", 0)
    pp_dt = rules.get_datatype("PP", 0)
    co_dt = rules.get_datatype("CO", 0)
    m1_dt = rules.get_datatype("M1", 0)
    m6_dt = 0

    post_polys: List[GdsPolygon] = []

    nwell_boxes = synthesize_nwells(db)
    for nwb in nwell_boxes:
        post_polys.append(_box_to_gds_poly(nwb, nw_layer, nw_dt))

    core_bb = db.compute_core_bbox()
    ref_bb = core_bb
    for nwb in nwell_boxes:
        ref_bb = ref_bb.union(nwb)

    grid_step = max(100, cfg.grid_step)
    gr_margin = max(1200, cfg.guard_ring_margin)

    ix0 = _snap_grid_down(ref_bb.xmin - gr_margin, grid_step)
    ox0 = _snap_grid_up(ref_bb.xmax + gr_margin, grid_step)
    iy0 = _snap_grid_down(ref_bb.ymin - gr_margin, grid_step)
    oy0 = _snap_grid_up(ref_bb.ymax + gr_margin, grid_step)

    m1_ring_w = max(400, 2 * grid_step)
    od_enc = 40
    pp_enc = 200

    m1_bot = Box(ix0 - m1_ring_w, iy0 - m1_ring_w, ox0 + m1_ring_w, iy0)
    m1_top = Box(ix0 - m1_ring_w, oy0, ox0 + m1_ring_w, oy0 + m1_ring_w)
    m1_left = Box(ix0 - m1_ring_w, iy0 - m1_ring_w, ix0, oy0 + m1_ring_w)
    m1_right = Box(ox0, iy0 - m1_ring_w, ox0 + m1_ring_w, oy0 + m1_ring_w)
    m1_strips = [m1_bot, m1_top, m1_left, m1_right]

    od_strips = [b.expanded(od_enc) for b in m1_strips]
    pp_strips = [b.expanded(pp_enc) for b in m1_strips]

    for b in od_strips:
        post_polys.append(_box_to_gds_poly(b, od_layer, od_dt))
    for b in pp_strips:
        post_polys.append(_box_to_gds_poly(b, pp_layer, pp_dt))
    for b in m1_strips:
        post_polys.append(_box_to_gds_poly(b, m1_layer, m1_dt))

    co_size = max(90, rules.get_min_width_nm("CO", 90))
    co_size = (co_size // 10) * 10 if (co_size // 2) % rules.mfg_grid_nm != 0 else co_size
    co_pitch = max(260, co_size + rules.sp_via_nm + 40)
    co_boxes: List[Box] = []
    co_boxes.extend(_generate_ring_contacts(m1_bot, True, co_size, co_pitch, end_margin=150))
    co_boxes.extend(_generate_ring_contacts(m1_top, True, co_size, co_pitch, end_margin=150))
    m1_left_inner = Box(m1_left.xmin, iy0 + 100, m1_left.xmax, oy0 - 100)
    m1_right_inner = Box(m1_right.xmin, iy0 + 100, m1_right.xmax, oy0 - 100)
    co_boxes.extend(_generate_ring_contacts(m1_left_inner, False, co_size, co_pitch, end_margin=100))
    co_boxes.extend(_generate_ring_contacts(m1_right_inner, False, co_size, co_pitch, end_margin=100))

    for cb in co_boxes:
        post_polys.append(_box_to_gds_poly(cb, co_layer, co_dt))

    gr_outer_bb = Box(ix0 - m1_ring_w, iy0 - m1_ring_w, ox0 + m1_ring_w, oy0 + m1_ring_w)
    stripe_h = _snap_grid_up(max(1800, rules.get_min_width_nm("M6", 400)), grid_step)
    stripe_gap = _snap_grid_up(max(1000, rules.get_spacing_nm("M6", "M6", 400)), grid_step)
    stripe_xmin = gr_outer_bb.xmin
    stripe_xmax = max(gr_outer_bb.xmax, stripe_xmin + 2400)

    vss_stripe = Box(stripe_xmin, gr_outer_bb.ymin - stripe_gap - stripe_h, stripe_xmax, gr_outer_bb.ymin - stripe_gap)
    vdd_stripe = Box(stripe_xmin, gr_outer_bb.ymax + stripe_gap, stripe_xmax, gr_outer_bb.ymax + stripe_gap + stripe_h)

    post_polys.append(_box_to_gds_poly(vss_stripe, m6_layer, m6_dt))
    post_polys.append(_box_to_gds_poly(vdd_stripe, m6_layer, m6_dt))

    db.post_place_polygons = post_polys
    db.nwell_boxes = nwell_boxes
    db.guard_ring_boxes = m1_strips
    db.power_stripe_boxes = {"VDD": vdd_stripe, "VSS": vss_stripe}
    db.post_metals_tagged = []
    db.post_vias_tagged = []

    return PostPlaceSummary(
        nwell_boxes=nwell_boxes,
        guard_ring_inner_bbox=Box(ix0, iy0, ox0, oy0),
        guard_ring_outer_bbox=gr_outer_bb,
        guard_ring_contact_count=len(co_boxes),
        vdd_stripe_bbox=vdd_stripe,
        vss_stripe_bbox=vss_stripe,
        total_post_polygons=len(post_polys),
    )


def _is_clear_of_obstacles(
    cand: Box,
    obstacles: Sequence[Box],
    min_sp: int,
    rules: Any = None,
    layer_name: str = "M1",
) -> bool:
    for obs in obstacles:
        req = min_sp
        if rules is not None:
            _, pdk_req = compute_required_metal_spacing(rules, layer_name, cand, obs)
            req = max(req, pdk_req)
        dx, dy = cand.gap_xy(obs)
        if dx * dx + dy * dy < req * req:
            return False
    return True


def _emit_power_via_stack(
    *,
    db: PlaceHierDB,
    x_span_min: int,
    x_span_max: int,
    center_y: int,
    net_name: str,
    post_polys: List[GdsPolygon],
    tagged_metals: List[Dict[str, Any]],
    tagged_vias: List[Dict[str, Any]],
    existing_via5_boxes: Optional[List[Box]] = None,
) -> List[Box]:
    """Emit compliant `M1..M6` and `VIA1..VIA5` power via stack (`M6/VIA5` with `dt=40`, 80nm enclosure)."""
    rules = db.rules
    via_rules = rules.get_via_rules()
    v5 = via_rules["VIA5"]
    cut_w = v5.cut_w_nm  # 360 nm
    cut_sp = v5.cut_sp_nm  # 560 nm
    pitch = cut_w + cut_sp  # 920 nm
    enc_v5 = max(70, v5.enc_bot_nm, v5.enc_top_nm)  # 80 nm

    usable_w = max(cut_w, (x_span_max - x_span_min) - 2 * enc_v5)
    n_cuts = max(1, (usable_w + cut_sp) // pitch)
    total_cut_span = n_cuts * cut_w + (n_cuts - 1) * cut_sp
    x0 = rules.snap((x_span_min + x_span_max - total_cut_span) // 2)

    via5_boxes: List[Box] = []
    half_c = cut_w // 2
    cy = rules.snap(center_y)
    for k in range(n_cuts):
        vx0 = x0 + k * pitch
        cand_vb = Box(vx0, cy - half_c, vx0 + cut_w, cy + half_c)
        if existing_via5_boxes:
            conflict = False
            for ev in existing_via5_boxes:
                dx_v, dy_v = cand_vb.gap_xy(ev)
                if dx_v * dx_v + dy_v * dy_v < cut_sp * cut_sp:
                    conflict = True
                    break
            if conflict:
                continue
        via5_boxes.append(cand_vb)

    if not via5_boxes:
        return []

    m5_h = rules.snap_up(max(v5.min_w_top_nm, cut_w + 2 * v5.enc_bot_nm))  # 520 nm
    if (m5_h // 2) % max(1, rules.mfg_grid_nm) != 0:
        m5_h += rules.mfg_grid_nm
    pad_xmin = min(b.xmin for b in via5_boxes) - enc_v5
    pad_xmax = max(b.xmax for b in via5_boxes) + enc_v5

    for vb in via5_boxes:
        post_polys.append(_box_to_gds_poly(vb, v5.gds_layer, v5.datatype))
        tagged_vias.append(
            {
                "layer": "VIA5",
                "gds_layer": v5.gds_layer,
                "datatype": v5.datatype,
                "net": net_name,
                "role": "power_via_cut",
                "bbox": vb.to_list(),
            }
        )

    for mname in ("M5", "M4", "M3", "M2"):
        mlay = rules.get_layer_id(mname, 30 + int(mname[1:]))
        mdt = rules.get_datatype(mname, 0)
        mh = m5_h if mname == "M5" else 240
        mb = Box(pad_xmin, cy - mh // 2, pad_xmax, cy + mh // 2)
        post_polys.append(_box_to_gds_poly(mb, mlay, mdt))
        tagged_metals.append(
            {
                "layer": mname,
                "gds_layer": mlay,
                "datatype": mdt,
                "net": net_name,
                "role": "power_via_pad",
                "bbox": mb.to_list(),
            }
        )

    for vname in ("VIA4", "VIA3", "VIA2", "VIA1"):
        vr = via_rules[vname]
        vw = vr.cut_w_nm  # 100 nm
        vhalf = vw // 2
        for v5b in via5_boxes:
            vcx = (v5b.xmin + v5b.xmax) // 2
            for dx_off in (-120, 120):
                vb = Box(vcx + dx_off - vhalf, cy - vhalf, vcx + dx_off + vhalf, cy + vhalf)
                post_polys.append(_box_to_gds_poly(vb, vr.gds_layer, vr.datatype))
                tagged_vias.append(
                    {
                        "layer": vname,
                        "gds_layer": vr.gds_layer,
                        "datatype": vr.datatype,
                        "net": net_name,
                        "role": "power_via_cut",
                        "bbox": vb.to_list(),
                    }
                )
    return via5_boxes


def run_post_placement(
    db: PlaceHierDB,
    *,
    guard_ring_margin_nm: Optional[int] = None,
) -> PostPlaceSummary:
    """Synthesize NWELL, continuous N+ Well Pickup, tight P+ Guard Ring, safe `S==Bulk`/Dummy ties,
    and `M6`/`VIA5..VIA1` power stack. Preserves exact legacy behavior when `db.cluster_mode == "legacy"`.
    """
    if db.cluster_mode == "legacy":
        return _run_legacy_post_placement(db)

    rules = db.rules
    cfg = db.shared_cfg
    drc = get_front_end_drc_rules(rules)
    m1_sp = get_pdk_metal_spacing_nm(rules, "M1")
    m2_sp = get_pdk_metal_spacing_nm(rules, "M2")

    nw_layer = rules.get_layer_id("NW", 3)
    od_layer = rules.get_layer_id("OD", 6)
    po_layer = rules.get_layer_id("PO", 17)
    pp_layer = rules.get_layer_id("PP", 25)
    np_layer = rules.get_layer_id("NP", 26)
    co_layer = rules.get_layer_id("CO", 30)
    m1_layer = rules.get_layer_id("M1", 31)
    m2_layer = rules.get_layer_id("M2", 32)
    m6_layer = rules.get_layer_id("M6", 36)

    nw_dt = rules.get_datatype("NW", 0)
    od_dt = rules.get_datatype("OD", 0)
    pp_dt = rules.get_datatype("PP", 0)
    np_dt = rules.get_datatype("NP", 0)
    co_dt = rules.get_datatype("CO", 0)
    m1_dt = rules.get_datatype("M1", 0)
    m6_dt = rules.get_datatype("M6", 40)

    gnd_net = cfg.gnd_net
    pwr_net = next((n for n in cfg.io_nets if n != gnd_net), "VDD")

    post_polys: List[GdsPolygon] = []
    tagged_metals: List[Dict[str, Any]] = []
    tagged_vias: List[Dict[str, Any]] = []

    pmos_ods: List[Box] = []
    pmos_pos: List[Box] = []
    pmos_m1s: List[Box] = []
    pmos_pps: List[Box] = []
    nmos_ods: List[Box] = []
    nmos_keepouts: List[Box] = []
    all_dev_ods: List[Box] = []
    all_dev_pos: List[Box] = []
    non_vdd_m1s: List[Box] = []
    non_vss_m1s: List[Box] = []

    for inst in db.ordered_instances():
        is_p = rules.is_pmos(inst.model_name)
        is_n = rules.is_nmos(inst.model_name)
        port_nets = {pl: hn for pl, hn in inst.ports_by_index}
        pboxes = inst.transformed_port_boxes()
        for plabel, items in pboxes.items():
            hnet = port_nets.get(plabel, "")
            for _, glay, mb in items:
                if glay == m1_layer:
                    if hnet != pwr_net:
                        non_vdd_m1s.append(mb)
                    if hnet != gnd_net:
                        non_vss_m1s.append(mb)
        for p in inst.transformed_polygons():
            pb = Box(*p.bbox)
            if p.layer == od_layer:
                all_dev_ods.append(pb)
                if is_n:
                    nmos_ods.append(pb)
                    nmos_keepouts.append(pb.expanded(rules.nw_od_nm))
            elif p.layer == po_layer:
                all_dev_pos.append(pb)
            if is_p:
                if p.layer == od_layer:
                    pmos_ods.append(pb)
                elif p.layer == po_layer:
                    pmos_pos.append(pb)
                elif p.layer == m1_layer:
                    pmos_m1s.append(pb)
                elif p.layer == pp_layer:
                    pmos_pps.append(pb)

    for dum in db.dummy_instances:
        for p in dum.transformed_polygons():
            pb = Box(*p.bbox)
            if p.layer == od_layer:
                all_dev_ods.append(pb)
                if dum.polarity < 0:
                    nmos_ods.append(pb)
                    nmos_keepouts.append(pb.expanded(rules.nw_od_nm))
            elif p.layer == po_layer:
                all_dev_pos.append(pb)
            if dum.polarity > 0:
                if p.layer == od_layer:
                    pmos_ods.append(pb)
                elif p.layer == po_layer:
                    pmos_pos.append(pb)
                elif p.layer == m1_layer:
                    pmos_m1s.append(pb)
                elif p.layer == pp_layer:
                    pmos_pps.append(pb)
            elif p.layer == m1_layer:
                non_vdd_m1s.append(pb)

    # 1. Continuous N+ Well Pickup Tap Row (`OD + NP + CO + M1`, net = VDD) for EVERY N-Well island
    pickup_od_boxes: List[Box] = []
    pickup_np_boxes: List[Box] = []
    pickup_m1_boxes: List[Box] = []
    pickup_contacts = 0

    co_size = max(90, drc["co_min_w"])
    co_size = (co_size // 10) * 10 if (co_size // 2) % rules.mfg_grid_nm != 0 else co_size
    co_pitch = max(260, co_size + rules.sp_via_nm + 40)
    m1_prl_safe_sp = max(m1_sp, 140)  # covers 130nm PRL/EOL margin on wide pickup M1

    core_bb = db.compute_core_bbox()
    for dum in db.dummy_instances:
        core_bb = core_bb.union(dum.bbox)

    base_nwells = synthesize_nwells(db)
    for nw_isl in base_nwells:
        isl_ods = [b for b in pmos_ods if nw_isl.intersects(b, proper=False)]
        if not isl_ods:
            continue
        isl_pos = [b for b in pmos_pos if nw_isl.expanded(200).intersects(b, proper=False)]
        isl_m1s = [b for b in pmos_m1s if nw_isl.expanded(200).intersects(b, proper=False)]
        isl_pps = [b for b in pmos_pps if nw_isl.expanded(200).intersects(b, proper=False)]

        p_od_xmin = rules.snap_down(min(b.xmin for b in isl_ods))
        p_od_xmax = rules.snap_up(max(b.xmax for b in isl_ods))
        if p_od_xmax - p_od_xmin < 600:
            mid_px = rules.snap((p_od_xmin + p_od_xmax) // 2)
            p_od_xmin = mid_px - 300
            p_od_xmax = mid_px + 300

        max_od_y = max(b.ymax for b in isl_ods)
        min_od_y = min(b.ymin for b in isl_ods)
        max_po_y = max(b.ymax for b in isl_pos) if isl_pos else max_od_y
        min_po_y = min(b.ymin for b in isl_pos) if isl_pos else min_od_y
        max_m1_y = max(b.ymax for b in isl_m1s) if isl_m1s else max_od_y
        min_m1_y = min(b.ymin for b in isl_m1s) if isl_m1s else min_od_y
        max_pp_y = max(b.ymax for b in isl_pps) if isl_pps else max_od_y
        min_pp_y = min(b.ymin for b in isl_pps) if isl_pps else min_od_y

        def _pickup_legal(pu_od_cand: Box) -> bool:
            nw_req = pu_od_cand.expanded(rules.nw_od_nm)
            if any(nw_req.overlaps(nk) for nk in nmos_keepouts):
                return False
            pu_m1_cand = Box(pu_od_cand.xmin, pu_od_cand.ymin - 20, pu_od_cand.xmax, pu_od_cand.ymax + 20)
            for nb_m1 in non_vdd_m1s:
                _, req_sp = compute_required_metal_spacing(rules, "M1", pu_m1_cand, nb_m1)
                dx_g, dy_g = pu_m1_cand.gap_xy(nb_m1)
                if dx_g * dx_g + dy_g * dy_g < req_sp * req_sp:
                    return False
            for other_od in all_dev_ods + pickup_od_boxes:
                dx_g, dy_g = pu_od_cand.gap_xy(other_od)
                if dx_g * dx_g + dy_g * dy_g < drc["od_min_sp"] * drc["od_min_sp"]:
                    return False
            for other_po in all_dev_pos:
                if pu_od_cand.overlaps(other_po):
                    return False
            return True

        pu_od_above_y0 = rules.snap_up(
            max(
                max_od_y + max(160, drc["od_min_sp"]),
                max_po_y + drc["po_min_sp"],
                max_m1_y + m1_prl_safe_sp + 30,
                max_pp_y + 30,
            )
        )
        pu_od_below_y1 = rules.snap_down(
            min(
                min_od_y - max(160, drc["od_min_sp"]),
                min_po_y - drc["po_min_sp"],
                min_m1_y - m1_prl_safe_sp - 30,
                min_pp_y - 30,
            )
        )
        candidates: List[Tuple[Box, bool]] = [
            (Box(p_od_xmin, pu_od_above_y0, p_od_xmax, pu_od_above_y0 + 200), True),
            (Box(p_od_xmin, pu_od_below_y1 - 200, p_od_xmax, pu_od_below_y1), True),
        ]
        # Side vertical pickup fallbacks if both above and below conflict with NMOS
        p_od_ymin_v = rules.snap_down(min_od_y)
        p_od_ymax_v = rules.snap_up(max_od_y)
        if p_od_ymax_v - p_od_ymin_v < 600:
            mid_py = rules.snap((p_od_ymin_v + p_od_ymax_v) // 2)
            p_od_ymin_v = mid_py - 300
            p_od_ymax_v = mid_py + 300
        left_x1 = rules.snap_down(min(b.xmin for b in isl_ods) - max(160, drc["od_min_sp"]) - 30)
        right_x0 = rules.snap_up(max(b.xmax for b in isl_ods) + max(160, drc["od_min_sp"]) + 30)
        candidates.append((Box(left_x1 - 200, p_od_ymin_v, left_x1, p_od_ymax_v), False))
        candidates.append((Box(right_x0, p_od_ymin_v, right_x0 + 200, p_od_ymax_v), False))

        chosen_pu_od, is_horiz_pu = candidates[0]
        for cand_od, cand_horiz in candidates:
            if _pickup_legal(cand_od):
                chosen_pu_od, is_horiz_pu = cand_od, cand_horiz
                break

        pu_od = chosen_pu_od
        pu_np = Box(pu_od.xmin - 30, pu_od.ymin - 30, pu_od.xmax + 30, pu_od.ymax + 30)
        pu_m1 = (
            Box(pu_od.xmin, pu_od.ymin - 20, pu_od.xmax, pu_od.ymax + 20)
            if is_horiz_pu
            else Box(pu_od.xmin - 20, pu_od.ymin, pu_od.xmax + 20, pu_od.ymax)
        )

        pickup_od_boxes.append(pu_od)
        pickup_np_boxes.append(pu_np)
        pickup_m1_boxes.append(pu_m1)

        post_polys.append(_box_to_gds_poly(pu_od, od_layer, od_dt))
        post_polys.append(_box_to_gds_poly(pu_np, np_layer, np_dt))
        post_polys.append(_box_to_gds_poly(pu_m1, m1_layer, m1_dt))
        tagged_metals.append(
            {
                "layer": "M1",
                "gds_layer": m1_layer,
                "datatype": m1_dt,
                "net": pwr_net,
                "role": "nwell_pickup",
                "bbox": pu_m1.to_list(),
            }
        )
        pu_cos = _generate_ring_contacts(pu_od, is_horiz_pu, co_size, co_pitch, end_margin=55)
        pickup_contacts += len(pu_cos)
        for cb in pu_cos:
            post_polys.append(_box_to_gds_poly(cb, co_layer, co_dt))

    # 2. Contiguous PMOS NWELL enclosing both PMOS OD and N+ Well Pickup OD
    nwell_boxes = synthesize_nwells(db, extra_pmos_od_boxes=pickup_od_boxes)
    for nwb in nwell_boxes:
        post_polys.append(_box_to_gds_poly(nwb, nw_layer, nw_dt))

    max_latchup_dist = 0.0
    if pickup_od_boxes and pmos_ods:
        for od_b in pmos_ods:
            cx, cy = od_b.center
            best_d = min(
                ((cx - max(pu_b.xmin, min(cx, pu_b.xmax))) ** 2 + (cy - max(pu_b.ymin, min(cy, pu_b.ymax))) ** 2) ** 0.5
                for pu_b in pickup_od_boxes
            )
            max_latchup_dist = max(max_latchup_dist, best_d)

    # 3. Tight P+ Substrate Guard Ring (`OD + PP + CO + M1`, net = VSS) with 220 nm margin
    ref_bb = core_bb
    for nwb in nwell_boxes:
        ref_bb = ref_bb.union(nwb)
    for npb in pickup_np_boxes:
        ref_bb = ref_bb.union(npb)

    gr_margin = 220 if guard_ring_margin_nm is None else max(180, int(guard_ring_margin_nm))
    step_5 = max(5, rules.mfg_grid_nm)

    ix0 = _snap_grid_down(ref_bb.xmin - gr_margin, step_5)
    ox0 = _snap_grid_up(ref_bb.xmax + gr_margin, step_5)
    iy0 = _snap_grid_down(ref_bb.ymin - gr_margin, step_5)
    oy0 = _snap_grid_up(ref_bb.ymax + gr_margin, step_5)

    m1_ring_w = max(240, cfg.power_wire_width)
    od_enc = 40
    pp_enc = 60

    m1_bot = Box(ix0 - m1_ring_w, iy0 - m1_ring_w, ox0 + m1_ring_w, iy0)
    m1_top = Box(ix0 - m1_ring_w, oy0, ox0 + m1_ring_w, oy0 + m1_ring_w)
    m1_left = Box(ix0 - m1_ring_w, iy0 - m1_ring_w, ix0, oy0 + m1_ring_w)
    m1_right = Box(ox0, iy0 - m1_ring_w, ox0 + m1_ring_w, oy0 + m1_ring_w)
    m1_strips = [m1_bot, m1_top, m1_left, m1_right]

    od_strips = [b.expanded(od_enc) for b in m1_strips]
    pp_strips = [b.expanded(pp_enc) for b in m1_strips]

    for b in od_strips:
        post_polys.append(_box_to_gds_poly(b, od_layer, od_dt))
    for b in pp_strips:
        post_polys.append(_box_to_gds_poly(b, pp_layer, pp_dt))
    for b in m1_strips:
        post_polys.append(_box_to_gds_poly(b, m1_layer, m1_dt))
        tagged_metals.append(
            {
                "layer": "M1",
                "gds_layer": m1_layer,
                "datatype": m1_dt,
                "net": gnd_net,
                "role": "guard_ring",
                "bbox": b.to_list(),
            }
        )

    co_boxes: List[Box] = []
    co_boxes.extend(_generate_ring_contacts(m1_bot, True, co_size, co_pitch, end_margin=120))
    co_boxes.extend(_generate_ring_contacts(m1_top, True, co_size, co_pitch, end_margin=120))
    m1_left_inner = Box(m1_left.xmin, iy0 + 80, m1_left.xmax, oy0 - 80)
    m1_right_inner = Box(m1_right.xmin, iy0 + 80, m1_right.xmax, oy0 - 80)
    co_boxes.extend(_generate_ring_contacts(m1_left_inner, False, co_size, co_pitch, end_margin=80))
    co_boxes.extend(_generate_ring_contacts(m1_right_inner, False, co_size, co_pitch, end_margin=80))
    for cb in co_boxes:
        post_polys.append(_box_to_gds_poly(cb, co_layer, co_dt))

    # 4. Top-Layer Power Stripes (`M6` dt=40, min_w >= 520 nm for 80nm VIA5 enclosure) + `VIA5..VIA1` Power Stack
    gr_outer_bb = Box(ix0 - m1_ring_w, iy0 - m1_ring_w, ox0 + m1_ring_w, oy0 + m1_ring_w)
    v5_rule = rules.get_via_rules()["VIA5"]
    m6_w = rules.snap_up(max(v5_rule.min_w_top_nm, v5_rule.cut_w_nm + 2 * v5_rule.enc_top_nm))  # 520 nm
    if (m6_w // 2) % max(1, rules.mfg_grid_nm) != 0:
        m6_w += rules.mfg_grid_nm
    half_m6 = m6_w // 2

    vss_cy = rules.snap((m1_bot.ymin + m1_bot.ymax) // 2)
    vss_stripe = Box(gr_outer_bb.xmin, vss_cy - half_m6, gr_outer_bb.xmax, vss_cy + half_m6)

    post_polys.append(_box_to_gds_poly(vss_stripe, m6_layer, m6_dt))
    tagged_metals.append(
        {
            "layer": "M6",
            "gds_layer": m6_layer,
            "datatype": m6_dt,
            "net": gnd_net,
            "role": "power_stripe",
            "bbox": vss_stripe.to_list(),
        }
    )

    emitted_via5: List[Box] = _emit_power_via_stack(
        db=db,
        x_span_min=m1_bot.xmin,
        x_span_max=m1_bot.xmax,
        center_y=vss_cy,
        net_name=gnd_net,
        post_polys=post_polys,
        tagged_metals=tagged_metals,
        tagged_vias=tagged_vias,
    )

    vdd_stripes: List[Box] = []
    if pickup_m1_boxes:
        m6_sp_min = max(400, rules.get_pdk_metal_spacing_nm("M6"))
        for pu_m1 in pickup_m1_boxes:
            cy_i = rules.snap((pu_m1.ymin + pu_m1.ymax) // 2)
            covered_stripe = next(
                (st for st in vdd_stripes if st.ymin <= cy_i - v5_rule.cut_w_nm // 2 - v5_rule.enc_top_nm and st.ymax >= cy_i + v5_rule.cut_w_nm // 2 + v5_rule.enc_top_nm),
                None,
            )
            if covered_stripe is None:
                cand_st = Box(gr_outer_bb.xmin, cy_i - half_m6, gr_outer_bb.xmax, cy_i + half_m6)
                if cand_st.gap_xy(vss_stripe)[1] >= m6_sp_min or not cand_st.expanded(0, m6_sp_min).intersects(vss_stripe, proper=True):
                    post_polys.append(_box_to_gds_poly(cand_st, m6_layer, m6_dt))
                    tagged_metals.append(
                        {
                            "layer": "M6",
                            "gds_layer": m6_layer,
                            "datatype": m6_dt,
                            "net": pwr_net,
                            "role": "power_stripe",
                            "bbox": cand_st.to_list(),
                        }
                    )
                    vdd_stripes.append(cand_st)
                    covered_stripe = cand_st
            if covered_stripe is not None:
                span_x0 = pu_m1.xmin if pu_m1.width >= v5_rule.cut_w_nm + 2 * v5_rule.enc_top_nm else gr_outer_bb.xmin
                span_x1 = pu_m1.xmax if pu_m1.width >= v5_rule.cut_w_nm + 2 * v5_rule.enc_top_nm else gr_outer_bb.xmax
                new_v5 = _emit_power_via_stack(
                    db=db,
                    x_span_min=span_x0,
                    x_span_max=span_x1,
                    center_y=cy_i,
                    net_name=pwr_net,
                    post_polys=post_polys,
                    tagged_metals=tagged_metals,
                    tagged_vias=tagged_vias,
                    existing_via5_boxes=emitted_via5,
                )
                emitted_via5.extend(new_v5)
        vdd_stripe = max(vdd_stripes, key=lambda b: b.ymax) if vdd_stripes else Box(gr_outer_bb.xmin, rules.snap((m1_top.ymin + m1_top.ymax) // 2) - half_m6, gr_outer_bb.xmax, rules.snap((m1_top.ymin + m1_top.ymax) // 2) + half_m6)
    else:
        vdd_cy = rules.snap((m1_top.ymin + m1_top.ymax) // 2)
        vdd_stripe = Box(gr_outer_bb.xmin, vdd_cy - half_m6, gr_outer_bb.xmax, vdd_cy + half_m6)
        post_polys.append(_box_to_gds_poly(vdd_stripe, m6_layer, m6_dt))
        tagged_metals.append(
            {
                "layer": "M6",
                "gds_layer": m6_layer,
                "datatype": m6_dt,
                "net": pwr_net,
                "role": "power_stripe",
                "bbox": vdd_stripe.to_list(),
            }
        )

    # 5. Safe Static Dummy Ties (`G=S=D` + rail tie) & strict `S == Bulk` Active Source Ties
    def _add_tagged_metal(box: Box, net: str, role: str, layer_name: str = "M1") -> None:
        lay_id = rules.get_layer_id(layer_name, m1_layer if layer_name == "M1" else m2_layer)
        dt_id = rules.get_datatype(layer_name, 0)
        post_polys.append(_box_to_gds_poly(box, lay_id, dt_id))
        tagged_metals.append(
            {
                "layer": layer_name,
                "gds_layer": lay_id,
                "datatype": dt_id,
                "net": net,
                "role": role,
                "bbox": box.to_list(),
            }
        )

    m2_used_vdd: List[Box] = [Box(*r["bbox"]) for r in tagged_metals if r["layer"] == "M2" and r["net"] == pwr_net]
    m2_used_vss: List[Box] = [Box(*r["bbox"]) for r in tagged_metals if r["layer"] == "M2" and r["net"] == gnd_net]
    via1_rule = rules.get_via_rules()["VIA1"]
    via1_used: List[Box] = [Box(*r["bbox"]) for r in tagged_vias if r["layer"] == "VIA1"]

    def _find_clear_via1_x(cx_pref: int, cy_dst: int, rail_box: Box) -> Optional[int]:
        lo = rail_box.xmin + 90
        hi = rail_box.xmax - 90
        if hi < lo:
            return None
        base_tx = rules.snap(max(lo, min(cx_pref, hi)))
        step = max(10, rules.mfg_grid_nm * 2)
        offsets = [0]
        for k in range(1, (hi - lo) // step + 2):
            offsets.append(k * step)
            offsets.append(-k * step)
        for off in offsets:
            tx = base_tx + off
            if tx < lo or tx > hi:
                continue
            cand_v = Box(tx - 50, cy_dst - 50, tx + 50, cy_dst + 50)
            if _is_clear_of_obstacles(cand_v, via1_used, via1_rule.cut_sp_nm):
                return tx
        return None

    def _tie_dummy_via_m2(
        *,
        anchors: Sequence[Box],
        target_rail: Box,
        tie_net: str,
        role: str,
        obstacles_m1: Sequence[Box],
        active_non_tie_m1s: Sequence[Box],
        m2_used_same: List[Box],
        m2_used_other: Sequence[Box],
    ) -> bool:
        """Route a narrow M2 strap from a dummy anchor to `target_rail` without burying active signal M1 pins."""
        if not anchors:
            return False
        tcy = rules.snap((target_rail.ymin + target_rail.ymax) // 2)
        lo_x = target_rail.xmin + 90
        hi_x = target_rail.xmax - 90
        if hi_x < lo_x:
            return False

        best_plan: Optional[Tuple[int, int, Box, Box, Box, List[Box]]] = None
        for anc in anchors:
            cx = rules.snap(anc.center[0])
            cy = rules.snap(anc.center[1])
            v_src = Box(cx - 50, cy - 50, cx + 50, cy + 50)
            m1_src_pad = Box(cx - 55, cy - 90, cx + 55, cy + 90)
            if not (
                _is_clear_of_obstacles(v_src, via1_used, via1_rule.cut_sp_nm)
                and _is_clear_of_obstacles(m1_src_pad, obstacles_m1, m1_sp, rules, "M1")
            ):
                continue

            tx = _find_clear_via1_x(cx, tcy, target_rail)
            if tx is None:
                continue
            v_dst = Box(tx - 50, tcy - 50, tx + 50, tcy + 50)

            m2_segs: List[Box] = [
                Box(cx - 60, cy - 90, cx + 60, cy + 90),
                Box(tx - 60, tcy - 90, tx + 60, tcy + 90),
                Box(cx - 50, min(cy, tcy) - 50, cx + 50, max(cy, tcy) + 50),
            ]
            if tx != cx:
                m2_segs.append(Box(min(cx, tx) - 50, tcy - 50, max(cx, tx) + 50, tcy + 50))

            if not all(_is_clear_of_obstacles(mb, m2_used_other, max(m2_sp, 160), rules, "M2") for mb in m2_segs):
                continue

            pin_ovl = sum(mb.overlap_area(pm) for mb in m2_segs for pm in active_non_tie_m1s)
            score = (pin_ovl, abs(tx - cx) + abs(tcy - cy))
            if best_plan is None or score < (best_plan[0], best_plan[1]):
                best_plan = (score[0], score[1], m1_src_pad, v_src, v_dst, m2_segs)
            if pin_ovl == 0:
                break

        if best_plan is None:
            return False
        _, _, m1_src_pad, v_src, v_dst, m2_segs = best_plan
        _add_tagged_metal(m1_src_pad, tie_net, role, "M1")
        for vb in (v_src, v_dst):
            post_polys.append(_box_to_gds_poly(vb, via1_rule.gds_layer, via1_rule.datatype))
            tagged_vias.append(
                {
                    "layer": "VIA1",
                    "gds_layer": via1_rule.gds_layer,
                    "datatype": via1_rule.datatype,
                    "net": tie_net,
                    "role": "power_via_cut",
                    "bbox": vb.to_list(),
                }
            )
            via1_used.append(vb)
        for mb in m2_segs:
            _add_tagged_metal(mb, tie_net, role, "M2")
            m2_used_same.append(mb)
        return True

    for dum in db.dummy_instances:
        is_p = dum.polarity > 0
        tie_net = pwr_net if is_p else gnd_net
        role = "pmos_dummy_tie" if is_p else "nmos_dummy_tie"
        obstacles_m1 = non_vdd_m1s if is_p else non_vss_m1s
        if is_p:
            obstacles_m1 = obstacles_m1 + m1_strips
        elif pickup_m1_boxes:
            obstacles_m1 = obstacles_m1 + pickup_m1_boxes

        pboxes = dum.transformed_port_boxes()
        s_boxes = [b for _, lay, b in pboxes.get("S", []) if lay == m1_layer]
        d_boxes = [b for _, lay, b in pboxes.get("D", []) if lay == m1_layer]
        g_boxes = [b for _, lay, b in pboxes.get("G", []) if lay == m1_layer]
        body_role = "pmos_dummy_body" if is_p else "nmos_dummy_body"
        for mb in s_boxes + d_boxes + g_boxes:
            tagged_metals.append(
                {
                    "layer": "M1",
                    "gds_layer": m1_layer,
                    "datatype": m1_dt,
                    "net": tie_net,
                    "role": body_role,
                    "bbox": mb.to_list(),
                }
            )

        sd_strap_added: Optional[Box] = None
        sd_all = s_boxes + d_boxes
        if sd_all:
            sd_y_mid = rules.snap(sum(b.center[1] for b in sd_all) // len(sd_all))
            sd_strap = Box(
                min(b.xmin for b in sd_all),
                sd_y_mid - 45,
                max(b.xmax for b in sd_all),
                sd_y_mid + 45,
            )
            if _is_clear_of_obstacles(sd_strap, obstacles_m1, m1_sp, rules, "M1"):
                _add_tagged_metal(sd_strap, tie_net, role, "M1")
                sd_strap_added = sd_strap

        dg_anchor = d_boxes[0] if d_boxes else (s_boxes[0] if s_boxes else None)
        if dg_anchor is not None and g_boxes:
            gb = g_boxes[0]
            if sd_strap_added is not None and (sd_strap_added.xmin + 45 <= gb.center[0] <= sd_strap_added.xmax - 45):
                cx = rules.snap(gb.center[0])
                y_lo = min(sd_strap_added.ymin, gb.ymin)
                y_hi = max(sd_strap_added.ymax, gb.ymax)
            else:
                cx = rules.snap(dg_anchor.center[0])
                y_lo = min(dg_anchor.ymin, gb.ymin)
                y_hi = max(dg_anchor.ymax, gb.ymax)
            dg_strap = Box(cx - 45, y_lo, cx + 45, y_hi)
            if _is_clear_of_obstacles(dg_strap, obstacles_m1, m1_sp, rules, "M1"):
                _add_tagged_metal(dg_strap, tie_net, role, "M1")

        anchors = s_boxes + d_boxes + g_boxes
        tied_to_rail = False
        if is_p and pickup_m1_boxes:
            dum_c = dum.bbox.center
            pu_m1 = min(
                pickup_m1_boxes,
                key=lambda pm: ((dum_c[0] - max(pm.xmin, min(dum_c[0], pm.xmax))) ** 2 + (dum_c[1] - max(pm.ymin, min(dum_c[1], pm.ymax))) ** 2),
            )
            for anc in anchors:
                cx = rules.snap(anc.center[0])
                vx_min = max(pu_m1.xmin + 45, min(cx, pu_m1.xmax - 45))
                cand_v = Box(vx_min - 45, min(anc.ymax, pu_m1.ymin), vx_min + 45, max(anc.ymin, pu_m1.ymax))
                if abs(vx_min - cx) <= 45 and _is_clear_of_obstacles(cand_v, obstacles_m1, m1_sp, rules, "M1"):
                    _add_tagged_metal(cand_v, tie_net, role, "M1")
                    tied_to_rail = True
                    break
            if not tied_to_rail:
                tied_to_rail = _tie_dummy_via_m2(
                    anchors=anchors,
                    target_rail=pu_m1,
                    tie_net=tie_net,
                    role=role,
                    obstacles_m1=obstacles_m1,
                    active_non_tie_m1s=non_vdd_m1s,
                    m2_used_same=m2_used_vdd,
                    m2_used_other=m2_used_vss,
                )
        elif not is_p:
            for anc in s_boxes + d_boxes:
                cy = rules.snap(anc.center[1])
                cx = rules.snap(anc.center[0])
                cand_bot = Box(cx - 45, m1_bot.ymin, cx + 45, anc.ymax)
                cand_left = Box(m1_left.xmin, cy - 45, anc.xmax, cy + 45)
                cand_right = Box(anc.xmin, cy - 45, m1_right.xmax, cy + 45)
                for cand in (cand_bot, cand_left, cand_right):
                    if _is_clear_of_obstacles(cand, obstacles_m1, m1_sp, rules, "M1"):
                        _add_tagged_metal(cand, tie_net, role, "M1")
                        tied_to_rail = True
                        break
                if tied_to_rail:
                    break
            if not tied_to_rail:
                tied_to_rail = _tie_dummy_via_m2(
                    anchors=anchors,
                    target_rail=m1_bot,
                    tie_net=tie_net,
                    role=role,
                    obstacles_m1=obstacles_m1,
                    active_non_tie_m1s=non_vss_m1s,
                    m2_used_same=m2_used_vss,
                    m2_used_other=m2_used_vdd,
                )

    # Active MOS: ONLY tie S directly to Pickup/Guard Ring when `S_net == B_net` and `S_net in {VDD, VSS}`
    for inst in db.ordered_instances():
        pmap = {pl: hn for pl, hn in inst.ports_by_index}
        s_net = pmap.get("S", "")
        b_net = pmap.get("B", "")
        if not s_net or s_net != b_net or s_net not in (pwr_net, gnd_net):
            continue
        is_p = rules.is_pmos(inst.model_name)
        if is_p and s_net != pwr_net:
            continue
        if (not is_p) and s_net != gnd_net:
            continue
        obstacles_m1 = (non_vdd_m1s + m1_strips) if is_p else (non_vss_m1s + pickup_m1_boxes)
        s_boxes = [b for _, lay, b in inst.transformed_port_boxes().get("S", []) if lay == m1_layer]
        for sb in s_boxes:
            cx = rules.snap(sb.center[0])
            if is_p and pickup_m1_boxes:
                sc = sb.center
                pu_m1 = min(
                    pickup_m1_boxes,
                    key=lambda pm: ((sc[0] - max(pm.xmin, min(sc[0], pm.xmax))) ** 2 + (sc[1] - max(pm.ymin, min(sc[1], pm.ymax))) ** 2),
                )
                if pu_m1.xmin + 45 <= cx <= pu_m1.xmax - 45:
                    cand = Box(cx - 45, sb.ymax, cx + 45, pu_m1.ymin)
                    if cand.height > 0 and cand.height <= 600 and _is_clear_of_obstacles(cand, obstacles_m1, m1_sp, rules, "M1"):
                        _add_tagged_metal(Box(cx - 45, sb.ymin, cx + 45, pu_m1.ymax), pwr_net, "source_bulk_tie", "M1")
            elif not is_p:
                cand = Box(cx - 45, m1_bot.ymax, cx + 45, sb.ymin)
                if cand.height > 0 and cand.height <= 600 and _is_clear_of_obstacles(cand, obstacles_m1, m1_sp, rules, "M1"):
                    _add_tagged_metal(Box(cx - 45, m1_bot.ymin, cx + 45, sb.ymax), gnd_net, "source_bulk_tie", "M1")

    db.post_place_polygons = post_polys
    db.nwell_boxes = nwell_boxes
    db.guard_ring_boxes = m1_strips
    db.power_stripe_boxes = {"VDD": vdd_stripe, "VSS": vss_stripe}
    db.post_metals_tagged = tagged_metals
    db.post_vias_tagged = tagged_vias

    return PostPlaceSummary(
        nwell_boxes=nwell_boxes,
        nwell_pickup_boxes=pickup_od_boxes,
        guard_ring_inner_bbox=Box(ix0, iy0, ox0, oy0),
        guard_ring_outer_bbox=gr_outer_bb,
        guard_ring_contact_count=len(co_boxes),
        pickup_contact_count=pickup_contacts,
        latchup_max_tap_distance_nm=round(max_latchup_dist, 2),
        vdd_stripe_bbox=vdd_stripe,
        vss_stripe_bbox=vss_stripe,
        total_post_polygons=len(post_polys),
    )
