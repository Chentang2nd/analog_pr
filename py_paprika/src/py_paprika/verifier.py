"""Independent Geometric Placement & Post-Placement GDSII Verifier.

Re-reads the emitted `<top>.gp.gds` and `<top>.pp.gds` binaries directly from disk via `read_gds`
to independently certify:
1. Binary GDSII stream integrity (`ENDLIB`, expected polygon counts)
2. Zero illegal device overlaps (allowing only same-net OD abutment in `abutment_pairs`) & front-end N65 DRC
3. Exact 0-nm port & OD transform symmetry across `pair_transforms` (`vertical_mirror`, `translation`, etc.)
4. Legal NWELL enclosure of PMOS OD, continuous N+ Well Pickup (< 15 um Latch-up), & zero `S != Bulk` shorts
5. Static dummy power ties (zero floating dummies), 100% vertical gates `{0, 180}`, & `D_env == 0`
6. Full-layer GDS DRC (`M1..M6`, `VIA1..VIA5`, including `M6/VIA5` `datatype=40` & `360nm/560nm/400nm` rules).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .cluster_macro import compute_all_env_signatures, compute_pair_env_distance, infer_pair_transform
from .db import Box, PlaceHierDB
from .gds_io import audit_gds_file, read_gds
from .pdk_rules import (
    ViaRuleSpec,
    check_box_min_width,
    check_via_enclosure_in_metals,
    compute_required_metal_spacing,
    extract_via_rules,
    get_front_end_drc_rules,
    get_pdk_metal_spacing_nm,
)


@dataclass
class PairSymmetryAudit:
    """Symmetry/transform audit for a single `(left_inst, right_inst)` pair."""

    left_inst: str
    right_inst: str
    bbox_reflection_error_nm: int
    max_port_reflection_error_nm: int
    max_od_reflection_error_nm: int
    mirrored_ok: bool
    transform_type: str = "vertical_mirror"


@dataclass
class PlacementVerificationReport:
    """Complete independent geometric verification result."""

    total_instances: int
    placed_instances: int
    all_instances_on_mfg_grid: bool
    zero_device_overlaps: bool
    device_overlap_pairs: List[Tuple[str, str, int]]
    min_horizontal_channel_nm: int
    min_vertical_channel_nm: int
    symmetric_pairs_checked: int
    symmetric_pairs_passed: int
    all_sym_pairs_mirrored: bool
    max_sym_port_error_nm: int
    pair_audits: List[Dict[str, Any]]
    well_separation_legal: bool
    pmos_od_enclosed_count: int
    pmos_od_unecovered_count: int
    nmos_od_in_nwell_count: int
    zero_pin_shorts_or_drc: bool
    inter_net_short_count: int
    metal_spacing_violation_count: int
    gp_gds_audit: Dict[str, Any] = field(default_factory=dict)
    pp_gds_audit: Dict[str, Any] = field(default_factory=dict)
    gp_polygons_match_db: bool = False
    # v2 compact metrics
    nwell_pickup_legal: bool = True
    no_sb_mismatch_shorts: bool = True
    dummies_tied_legal: bool = True
    vertical_gates_only: bool = True
    d_env_zero_legal: bool = True
    max_d_env: float = 0.0
    m6_via5_drc_legal: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _edge_gap_1d(a0: int, a1: int, b0: int, b1: int) -> int:
    if a1 <= b0:
        return b0 - a1
    if b1 <= a0:
        return a0 - b1
    return 0


def _box_distance_chebyshev_or_axis(a: Box, b: Box) -> Tuple[int, int]:
    """Return `(dx, dy)` Euclidean/axis gaps (`0` along overlapping axis)."""
    return (_edge_gap_1d(a.xmin, a.xmax, b.xmin, b.xmax), _edge_gap_1d(a.ymin, a.ymax, b.ymin, b.ymax))


def _apply_pair_transform_box(b: Box, tf: Dict[str, Any]) -> Box:
    ttype = tf.get("transform_type", "vertical_mirror")
    ax = int(tf.get("axis_x", 0))
    ay = int(tf.get("axis_y", 0))
    dx = int(tf.get("dx", 0))
    dy = int(tf.get("dy", 0))
    if ttype == "vertical_mirror":
        return Box(2 * ax - b.xmax, b.ymin, 2 * ax - b.xmin, b.ymax)
    if ttype == "horizontal_mirror":
        return Box(b.xmin, 2 * ay - b.ymax, b.xmax, 2 * ay - b.ymin)
    if ttype == "translation":
        return Box(b.xmin + dx, b.ymin + dy, b.xmax + dx, b.ymax + dy)
    return Box(2 * ax - b.xmax, 2 * ay - b.ymax, 2 * ax - b.xmin, 2 * ay - b.ymin)


def _boxes_connected_component(seed_boxes: List[Box], net_boxes: List[Box]) -> List[Box]:
    """Return subset of `net_boxes` reachable from `seed_boxes` via touching/overlapping."""
    visited = [False] * len(net_boxes)
    queue = list(seed_boxes)
    comp: List[Box] = list(seed_boxes)
    while queue:
        cur = queue.pop()
        for idx, cand in enumerate(net_boxes):
            if not visited[idx] and cur.touches_or_overlaps(cand):
                visited[idx] = True
                queue.append(cand)
                comp.append(cand)
    return comp


def verify_placement_gds(
    db: PlaceHierDB,
    gp_gds_path: str | Path,
    pp_gds_path: str | Path,
) -> PlacementVerificationReport:
    """Re-read `<top>.gp.gds` and `<top>.pp.gds` from disk and verify all physical invariants."""
    rules = db.rules
    is_v2 = db.cluster_mode != "legacy"

    nw_layer = rules.get_layer_id("NW", 3)
    od_layer = rules.get_layer_id("OD", 6)
    po_layer = rules.get_layer_id("PO", 17)
    pp_layer = rules.get_layer_id("PP", 25)
    np_layer = rules.get_layer_id("NP", 26)
    co_layer = rules.get_layer_id("CO", 30)
    m1_layer = rules.get_layer_id("M1", 31)
    m2_layer = rules.get_layer_id("M2", 32)
    m5_layer = rules.get_layer_id("M5", 35)
    m6_layer = rules.get_layer_id("M6", 36)
    via1_layer = rules.get_layer_id("VIA1", 51)
    via5_layer = rules.get_layer_id("VIA5", 55)

    gp_audit = audit_gds_file(gp_gds_path)
    pp_audit = audit_gds_file(pp_gds_path)

    gp_lib = read_gds(gp_gds_path)
    pp_lib = read_gds(pp_gds_path)
    gp_cell = gp_lib.flatten_cell(gp_lib.top_cells()[0].name)
    pp_cell = pp_lib.flatten_cell(pp_lib.top_cells()[0].name)

    insts = db.ordered_instances()
    total_insts = len(insts)
    placed_insts = sum(1 for inst in insts if inst.template is not None)
    grid_ok = all((inst.x % rules.mfg_grid_nm == 0 and inst.y % rules.mfg_grid_nm == 0) for inst in insts)
    if is_v2:
        grid_ok = grid_ok and all((d.x % rules.mfg_grid_nm == 0 and d.y % rules.mfg_grid_nm == 0) for d in db.dummy_instances)

    # 1. Verify that `<top>.gp.gds` polygons match transformed templates 1-to-1
    expected_gp_polys: List[Tuple[int, Tuple[int, int, int, int]]] = []
    for inst in insts:
        for p in inst.transformed_polygons():
            expected_gp_polys.append((p.layer, p.bbox))
    if is_v2:
        for dum in db.dummy_instances:
            for p in dum.transformed_polygons():
                expected_gp_polys.append((p.layer, p.bbox))
            if db.dummy_lvs_marker is not None:
                m_lay, _ = db.dummy_lvs_marker
                dbb = dum.bbox
                expected_gp_polys.append((m_lay, (dbb.xmin, dbb.ymin, dbb.xmax, dbb.ymax)))
    actual_gp_polys = [(p.layer, p.bbox) for p in gp_cell.polygons]
    gp_polys_match = (expected_gp_polys == actual_gp_polys) and bool(gp_audit["valid_endlib"])

    gp_m1_boxes_on_disk: Set[Tuple[int, int, int, int]] = {
        p.bbox for p in gp_cell.polygons if p.layer == m1_layer
    }

    # 2. Device overlaps & front-end N65 DRC
    overlap_pairs: List[Tuple[str, str, int]] = []
    min_h_chan: List[int] = []
    min_v_chan: List[int] = []

    if not is_v2:
        for i in range(total_insts):
            bi = insts[i].bbox
            for j in range(i + 1, total_insts):
                bj = insts[j].bbox
                ovl_area = bi.overlap_area(bj)
                if ovl_area > 0:
                    overlap_pairs.append((insts[i].instance_name, insts[j].instance_name, ovl_area))
                else:
                    dx, dy = _box_distance_chebyshev_or_axis(bi, bj)
                    if dy == 0 and dx > 0:
                        min_h_chan.append(dx)
                    if dx == 0 and dy > 0:
                        min_v_chan.append(dy)
    else:
        drc = get_front_end_drc_rules(rules)
        po_sp = drc["po_min_sp"]
        od_sp = drc["od_min_sp"]
        m1_sp_fe = get_pdk_metal_spacing_nm(rules, "M1")
        abut_set: Set[Tuple[str, str]] = set()
        for a, b in db.abutment_pairs:
            abut_set.add((a, b))
            abut_set.add((b, a))

        all_devs: List[Tuple[str, bool, int, str, List[Any], Box]] = []
        for inst in insts:
            pol = 1 if rules.is_pmos(inst.model_name) else -1
            pmap_i = dict(inst.ports_by_index)
            outer_key = "D" if (inst.variant_idx == 1) else "S"
            s_net = pmap_i.get(outer_key, pmap_i.get("S", ""))
            all_devs.append((inst.instance_name, False, pol, s_net, inst.transformed_polygons(), inst.bbox))
        for dum in db.dummy_instances:
            all_devs.append((dum.name, True, dum.polarity, dum.tie_net, dum.transformed_polygons(), dum.bbox))

        n_devs = len(all_devs)
        for i in range(n_devs):
            ni, dum_i, poli, sni, polys_i, bi = all_devs[i]
            od_i = [Box(*p.bbox) for p in polys_i if p.layer == od_layer]
            po_i = [Box(*p.bbox) for p in polys_i if p.layer == po_layer]
            np_i = [Box(*p.bbox) for p in polys_i if p.layer == np_layer]
            pp_i = [Box(*p.bbox) for p in polys_i if p.layer == pp_layer]
            m1_i = [Box(*p.bbox) for p in polys_i if p.layer == m1_layer]

            for j in range(i + 1, n_devs):
                nj, dum_j, polj, snj, polys_j, bj = all_devs[j]
                if not bi.expanded(250).intersects(bj, proper=True):
                    dx, dy = _box_distance_chebyshev_or_axis(bi, bj)
                    if (not dum_i) and (not dum_j):
                        if dy == 0 and dx > 0:
                            min_h_chan.append(dx)
                        if dx == 0 and dy > 0:
                            min_v_chan.append(dy)
                    continue

                od_j = [Box(*p.bbox) for p in polys_j if p.layer == od_layer]
                po_j = [Box(*p.bbox) for p in polys_j if p.layer == po_layer]
                np_j = [Box(*p.bbox) for p in polys_j if p.layer == np_layer]
                pp_j = [Box(*p.bbox) for p in polys_j if p.layer == pp_layer]
                m1_j = [Box(*p.bbox) for p in polys_j if p.layer == m1_layer]

                # Opposite implant NP-PP must never overlap
                imp_ovl = sum(a.overlap_area(b) for a in np_i for b in pp_j) + sum(
                    a.overlap_area(b) for a in pp_i for b in np_j
                )
                if imp_ovl > 0:
                    overlap_pairs.append((ni, nj, imp_ovl))
                    continue

                # PO spacing >= 180 nm (and zero PO overlap)
                po_viol = False
                for pa in po_i:
                    for pb in po_j:
                        dx_g, dy_g = pa.gap_xy(pb)
                        if dx_g * dx_g + dy_g * dy_g < po_sp * po_sp:
                            po_viol = True
                            break
                    if po_viol:
                        break
                if po_viol:
                    overlap_pairs.append((ni, nj, max(1, bi.overlap_area(bj))))
                    continue

                is_legal_abut = (ni, nj) in abut_set or (
                    (dum_i or dum_j) and poli == polj and bool(sni) and sni == snj
                    and any(a.overlaps(b) for a in od_i for b in od_j)
                )
                if is_legal_abut:
                    if poli != polj:
                        overlap_pairs.append((ni, nj, max(1, bi.overlap_area(bj))))
                        continue
                    # Only outer shared S M1 may coincide; any non-coincident M1 must meet 90nm
                    m1_viol = False
                    for ma in m1_i:
                        for mb in m1_j:
                            if ma == mb:
                                continue
                            dx_g, dy_g = ma.gap_xy(mb)
                            if dx_g * dx_g + dy_g * dy_g < m1_sp_fe * m1_sp_fe:
                                m1_viol = True
                                break
                        if m1_viol:
                            break
                    if m1_viol:
                        overlap_pairs.append((ni, nj, max(1, bi.overlap_area(bj))))
                else:
                    # Non-abutting devices: zero OD/M1 overlap & OD >= 140nm, M1 >= 90nm
                    od_viol = False
                    for oa in od_i:
                        for ob in od_j:
                            dx_g, dy_g = oa.gap_xy(ob)
                            if dx_g * dx_g + dy_g * dy_g < od_sp * od_sp:
                                od_viol = True
                                break
                        if od_viol:
                            break
                    m1_ovl = sum(a.overlap_area(b) for a in m1_i for b in m1_j)
                    if od_viol or m1_ovl > 0:
                        overlap_pairs.append((ni, nj, max(1, m1_ovl, sum(a.overlap_area(b) for a in od_i for b in od_j))))

    zero_overlaps = len(overlap_pairs) == 0

    # 3. Exact symmetry / transform check across `pair_transforms`
    axis_x = db.symmetry_axis_x
    pair_audits: List[Dict[str, Any]] = []
    sym_checked = 0
    sym_passed = 0
    max_port_err = 0

    for sg in db.symmetry_groups:
        for lname, rname in sg.pairs:
            if lname not in db.instances or rname not in db.instances:
                continue
            sym_checked += 1
            li = db.instances[lname]
            ri = db.instances[rname]
            lb = li.bbox
            rb = ri.bbox

            if is_v2:
                tf = db.pair_transforms.get(f"{lname}:{rname}")
                if tf is None:
                    tf = asdict(infer_pair_transform(li, ri, axis_x))
            else:
                tf = {"transform_type": "vertical_mirror", "axis_x": axis_x, "axis_y": 0, "dx": 0, "dy": 0}
            ttype = str(tf.get("transform_type", "vertical_mirror"))

            expected_rb = _apply_pair_transform_box(lb, tf)
            bbox_err = max(
                abs(expected_rb.xmin - rb.xmin),
                abs(expected_rb.ymin - rb.ymin),
                abs(expected_rb.xmax - rb.xmax),
                abs(expected_rb.ymax - rb.ymax),
            )

            l_ports = li.transformed_port_boxes()
            r_ports = ri.transformed_port_boxes()
            port_err = 0
            disk_present = True
            for pname in ("D", "G", "S", "B"):
                l_list = [item[2] for item in l_ports.get(pname, [])]
                r_list = [item[2] for item in r_ports.get(pname, [])]
                if not l_list and not r_list:
                    continue
                if len(l_list) != len(r_list):
                    port_err = max(port_err, 999999)
                    continue
                for lb_p in l_list:
                    if (lb_p.xmin, lb_p.ymin, lb_p.xmax, lb_p.ymax) not in gp_m1_boxes_on_disk:
                        disk_present = False
                    reflected = _apply_pair_transform_box(lb_p, tf)
                    best_d = min(
                        max(
                            abs(reflected.xmin - rb_p.xmin),
                            abs(reflected.ymin - rb_p.ymin),
                            abs(reflected.xmax - rb_p.xmax),
                            abs(reflected.ymax - rb_p.ymax),
                        )
                        for rb_p in r_list
                    )
                    port_err = max(port_err, best_d)
                for rb_p in r_list:
                    if (rb_p.xmin, rb_p.ymin, rb_p.xmax, rb_p.ymax) not in gp_m1_boxes_on_disk:
                        disk_present = False

            l_ods = li.transformed_od_boxes()
            r_ods = ri.transformed_od_boxes()
            od_err = 0
            if len(l_ods) != len(r_ods):
                od_err = 999999
            else:
                for lo in l_ods:
                    refl_o = _apply_pair_transform_box(lo, tf)
                    best_od_d = min(
                        max(
                            abs(refl_o.xmin - ro.xmin),
                            abs(refl_o.ymin - ro.ymin),
                            abs(refl_o.xmax - ro.xmax),
                            abs(refl_o.ymax - ro.ymax),
                        )
                        for ro in r_ods
                    )
                    od_err = max(od_err, best_od_d)

            pair_ok = (bbox_err == 0) and (port_err == 0) and (od_err == 0) and disk_present
            if pair_ok:
                sym_passed += 1
            max_port_err = max(max_port_err, port_err)
            pair_audits.append(
                asdict(
                    PairSymmetryAudit(
                        left_inst=lname,
                        right_inst=rname,
                        bbox_reflection_error_nm=bbox_err,
                        max_port_reflection_error_nm=port_err,
                        max_od_reflection_error_nm=od_err,
                        mirrored_ok=pair_ok,
                        transform_type=ttype,
                    )
                )
            )

    all_sym_ok = (sym_checked == sym_passed) and (max_port_err == 0)

    # 4. Well separation verification on `<top>.pp.gds`
    dev_poly_count = len(expected_gp_polys)
    post_polys_disk = pp_cell.polygons[dev_poly_count:]
    post_nw_boxes = [Box(*p.bbox) for p in post_polys_disk if p.layer == nw_layer]
    all_nw_boxes = [Box(*p.bbox) for p in pp_cell.polygons if p.layer == nw_layer]

    nw_od = rules.nw_od_nm
    pmos_enclosed = 0
    pmos_uncovered = 0
    nmos_in_nwell = 0

    for inst in insts:
        if rules.is_pmos(inst.model_name):
            for od_b in inst.transformed_od_boxes():
                req = od_b.expanded(nw_od)
                if any(
                    nwb.xmin <= req.xmin and nwb.ymin <= req.ymin and nwb.xmax >= req.xmax and nwb.ymax >= req.ymax
                    for nwb in post_nw_boxes
                ):
                    pmos_enclosed += 1
                else:
                    pmos_uncovered += 1
        elif rules.is_nmos(inst.model_name):
            for od_b in inst.transformed_od_boxes():
                keepout = od_b.expanded(nw_od)
                if any(keepout.overlaps(nwb) for nwb in all_nw_boxes):
                    nmos_in_nwell += 1

    if is_v2:
        for dum in db.dummy_instances:
            if dum.polarity > 0:
                for od_b in dum.transformed_od_boxes():
                    req = od_b.expanded(nw_od)
                    if any(nwb.contains_box(req) for nwb in post_nw_boxes):
                        pmos_enclosed += 1
                    else:
                        pmos_uncovered += 1
            elif dum.polarity < 0:
                for od_b in dum.transformed_od_boxes():
                    keepout = od_b.expanded(nw_od)
                    if any(keepout.overlaps(nwb) for nwb in all_nw_boxes):
                        nmos_in_nwell += 1

    nw_sp_rule = rules.get_spacing_nm("NW", "NW", 470)
    nw_sp_ok = True
    for i in range(len(post_nw_boxes)):
        for j in range(i + 1, len(post_nw_boxes)):
            if not post_nw_boxes[i].touches_or_overlaps(post_nw_boxes[j]):
                dx, dy = _box_distance_chebyshev_or_axis(post_nw_boxes[i], post_nw_boxes[j])
                if max(dx, dy) < nw_sp_rule:
                    nw_sp_ok = False

    well_legal = (pmos_uncovered == 0) and (nmos_in_nwell == 0) and nw_sp_ok and (
        len(post_nw_boxes) > 0 or pmos_enclosed == 0
    )

    # 5. Inter-net short & metal/via spacing DRC audit
    gnd_net = db.shared_cfg.gnd_net
    pwr_net = next((n for n in db.shared_cfg.io_nets if n != gnd_net), "VDD")

    net_metal_shapes: List[Tuple[str, str, int, Box]] = []
    for pin in db.pins.values():
        inst = db.instances[pin.instance_name]
        pboxes = inst.transformed_port_boxes().get(pin.port_name, [])
        for _, glayer, box in pboxes:
            net_metal_shapes.append((pin.instance_name, pin.net_name, glayer, box))

    if is_v2 and db.post_metals_tagged:
        for dum in db.dummy_instances:
            for pname, plist in dum.transformed_port_boxes().items():
                for _, glay, box in plist:
                    net_metal_shapes.append((dum.name, dum.tie_net, glay, box))
        for idx_tm, rec in enumerate(db.post_metals_tagged):
            net_metal_shapes.append(
                (f"__post_{rec['role']}_{idx_tm}__", str(rec["net"]), int(rec["gds_layer"]), Box(*rec["bbox"]))
            )
    else:
        post_m6_boxes_leg = sorted([Box(*p.bbox) for p in post_polys_disk if p.layer == m6_layer], key=lambda b: b.ymin)
        for idx_gr, p in enumerate(post_polys_disk):
            if p.layer == m1_layer:
                net_metal_shapes.append((f"__guard_ring_{idx_gr}__", gnd_net, m1_layer, Box(*p.bbox)))
        if len(post_m6_boxes_leg) >= 2:
            net_metal_shapes.append(("__vss_stripe__", gnd_net, m6_layer, post_m6_boxes_leg[0]))
            net_metal_shapes.append(("__vdd_stripe__", pwr_net, m6_layer, post_m6_boxes_leg[-1]))

    short_count = 0
    sp_viol_count = 0
    m1_sp_min = get_pdk_metal_spacing_nm(rules, "M1")
    m6_sp_min = rules.get_spacing_nm("M6", "M6", 400)
    m6_w_min = rules.get_min_width_nm("M6", 400)

    post_m6_boxes = [Box(*p.bbox) for p in post_polys_disk if p.layer == m6_layer]
    for mb in post_m6_boxes:
        if min(mb.width, mb.height) < m6_w_min:
            sp_viol_count += 1

    n_shapes = len(net_metal_shapes)
    for i in range(n_shapes):
        oi, ni, li_lay, bi = net_metal_shapes[i]
        for j in range(i + 1, n_shapes):
            oj, nj, lj_lay, bj = net_metal_shapes[j]
            if li_lay != lj_lay or ni == nj:
                continue
            if bi.touches_or_overlaps(bj):
                short_count += 1
            elif oi != oj:
                dx, dy = _box_distance_chebyshev_or_axis(bi, bj)
                lname = rules.gds_to_layer.get(li_lay, "").upper()
                if is_v2 and lname in ("M1", "M2", "M3", "M4", "M5", "M6"):
                    _, req_sp = compute_required_metal_spacing(rules, lname, bi, bj)
                elif li_lay == m1_layer:
                    req_sp = m1_sp_min
                elif li_lay == m6_layer:
                    req_sp = m6_sp_min
                else:
                    req_sp = get_pdk_metal_spacing_nm(rules, lname or "M2")
                if dx * dx + dy * dy < req_sp * req_sp:
                    sp_viol_count += 1

    # 6. Additional v2 compact verification checks
    nwell_pickup_legal = True
    no_sb_mismatch_shorts = True
    dummies_tied_legal = True
    vertical_gates_only = True
    d_env_zero_legal = True
    max_d_env = 0.0
    m6_via5_drc_legal = True

    if is_v2:
        # 6a. Multi-island N+ Well Pickup check (`all(...)` N-Wells) + Latch-up < 15 um (PMOS->Pickup & NMOS->GuardRing)
        has_pmos = any(rules.is_pmos(inst.model_name) for inst in insts)
        has_nmos = any(rules.is_nmos(inst.model_name) for inst in insts)
        pickup_m1_list = [
            Box(*rec["bbox"])
            for rec in db.post_metals_tagged
            if rec.get("role") == "nwell_pickup" and rec.get("net") == pwr_net
        ]
        gr_m1_list = [
            Box(*rec["bbox"])
            for rec in db.post_metals_tagged
            if rec.get("role") == "guard_ring" and rec.get("net") == gnd_net
        ]
        post_od_disk = [Box(*p.bbox) for p in post_polys_disk if p.layer == od_layer]
        post_co_disk = [Box(*p.bbox) for p in post_polys_disk if p.layer == co_layer]
        if has_pmos:
            if not pickup_m1_list or not post_nw_boxes:
                nwell_pickup_legal = False
            else:
                all_pu_ods: List[Box] = []
                for nwb in post_nw_boxes:
                    isl_pu_m1s = [pm for pm in pickup_m1_list if nwb.intersects(pm, proper=False)]
                    isl_pu_ods = [od for od in post_od_disk if any(od.overlaps(pm) for pm in isl_pu_m1s)]
                    isl_pu_cos = [co for co in post_co_disk if any(pm.contains_box(co) for pm in isl_pu_m1s)]
                    if (
                        not isl_pu_m1s
                        or not isl_pu_ods
                        or not isl_pu_cos
                        or not all(nwb.contains_box(pod.expanded(nw_od)) for pod in isl_pu_ods)
                    ):
                        nwell_pickup_legal = False
                    all_pu_ods.extend(isl_pu_ods)

                if not all_pu_ods:
                    nwell_pickup_legal = False
                else:
                    for inst in insts:
                        if rules.is_pmos(inst.model_name):
                            for od_b in inst.transformed_od_boxes():
                                cx, cy = od_b.center
                                min_d = min(
                                    ((cx - max(po.xmin, min(cx, po.xmax))) ** 2 + (cy - max(po.ymin, min(cy, po.ymax))) ** 2) ** 0.5
                                    for po in all_pu_ods
                                )
                                if min_d >= 15000.0:
                                    nwell_pickup_legal = False

        if has_nmos:
            gr_ods = [od for od in post_od_disk if any(od.overlaps(gm) for gm in gr_m1_list)]
            gr_refs = gr_ods if gr_ods else gr_m1_list
            if not gr_refs:
                nwell_pickup_legal = False
            else:
                for inst in insts:
                    if rules.is_nmos(inst.model_name):
                        for od_b in inst.transformed_od_boxes():
                            cx, cy = od_b.center
                            min_d = min(
                                ((cx - max(gr.xmin, min(cx, gr.xmax))) ** 2 + (cy - max(gr.ymin, min(cy, gr.ymax))) ** 2) ** 0.5
                                for gr in gr_refs
                            )
                            if min_d >= 15000.0:
                                nwell_pickup_legal = False
                for dum in db.dummy_instances:
                    if dum.polarity < 0:
                        for od_b in dum.transformed_od_boxes():
                            cx, cy = od_b.center
                            min_d = min(
                                ((cx - max(gr.xmin, min(cx, gr.xmax))) ** 2 + (cy - max(gr.ymin, min(cy, gr.ymax))) ** 2) ** 0.5
                                for gr in gr_refs
                            )
                            if min_d >= 15000.0:
                                nwell_pickup_legal = False

        # 6b. Verify S != B sources never touch/short VDD/VSS post-place M1
        power_m1_boxes = [
            Box(*rec["bbox"])
            for rec in db.post_metals_tagged
            if int(rec["gds_layer"]) == m1_layer and str(rec["net"]) in (pwr_net, gnd_net)
        ]
        for inst in insts:
            pmap = {pl: hn for pl, hn in inst.ports_by_index}
            s_net = pmap.get("S", "")
            b_net = pmap.get("B", "")
            if s_net != b_net:
                for _, glay, sb in inst.transformed_port_boxes().get("S", []):
                    if glay == m1_layer and any(sb.touches_or_overlaps(pb) for pb in power_m1_boxes):
                        no_sb_mismatch_shorts = False

        # 6c. Verify every Dummy has G=S=D tied to VDD/VSS rail (zero floating dummies)
        vdd_m1_all = [Box(*r["bbox"]) for r in db.post_metals_tagged if int(r["gds_layer"]) == m1_layer and r["net"] == pwr_net]
        vss_m1_all = [Box(*r["bbox"]) for r in db.post_metals_tagged if int(r["gds_layer"]) == m1_layer and r["net"] == gnd_net]
        vdd_m2_all = [Box(*r["bbox"]) for r in db.post_metals_tagged if int(r["gds_layer"]) == m2_layer and r["net"] == pwr_net]
        vss_m2_all = [Box(*r["bbox"]) for r in db.post_metals_tagged if int(r["gds_layer"]) == m2_layer and r["net"] == gnd_net]
        vdd_v1 = [Box(*r["bbox"]) for r in db.post_vias_tagged if int(r["gds_layer"]) == via1_layer and r["net"] == pwr_net]
        vss_v1 = [Box(*r["bbox"]) for r in db.post_vias_tagged if int(r["gds_layer"]) == via1_layer and r["net"] == gnd_net]

        for dum in db.dummy_instances:
            is_p = dum.polarity > 0
            rail_seeds = pickup_m1_list if is_p else [Box(*r["bbox"]) for r in db.post_metals_tagged if r.get("role") == "guard_ring"]
            m1_pool = (vdd_m1_all if is_p else vss_m1_all) + [
                b for _, lay, b in sum(dum.transformed_port_boxes().values(), []) if lay == m1_layer
            ]
            # Include all same-net dummy ports in M1 pool
            for d2 in db.dummy_instances:
                if d2.polarity == dum.polarity:
                    for plist in d2.transformed_port_boxes().values():
                        for _, lay, b in plist:
                            if lay == m1_layer:
                                m1_pool.append(b)
            # Also propagate across VIA1 <-> M2 bridges
            m2_pool = vdd_m2_all if is_p else vss_m2_all
            v1_pool = vdd_v1 if is_p else vss_v1
            comp_m1 = _boxes_connected_component(rail_seeds, m1_pool)
            # Expand through M2 bridges if any
            if m2_pool and v1_pool:
                m2_seeds = [m2b for m2b in m2_pool if any(m2b.overlaps(v1b) and any(v1b.overlaps(c) for c in comp_m1) for v1b in v1_pool)]
                m2_comp = _boxes_connected_component(m2_seeds, m2_pool)
                extra_m1_seeds = [
                    m1b for m1b in m1_pool
                    if any(m1b.overlaps(v1b) and any(v1b.overlaps(m2c) for m2c in m2_comp) for v1b in v1_pool)
                ]
                if extra_m1_seeds:
                    comp_m1 = _boxes_connected_component(comp_m1 + extra_m1_seeds, m1_pool)

            dports = dum.transformed_port_boxes()
            for pname in ("D", "G", "S"):
                for _, lay, pb in dports.get(pname, []):
                    if lay == m1_layer and not any(pb.touches_or_overlaps(cb) for cb in comp_m1):
                        dummies_tied_legal = False

        # 6d. 100% vertical gates {0, 180}
        for inst in insts:
            if (inst.rotate_time % 360) not in (0, 180):
                vertical_gates_only = False
        for dum in db.dummy_instances:
            if (dum.rotate_time % 360) not in (0, 180):
                vertical_gates_only = False

        # 6e. Micro-environment D_env == 0 check using real N-Well bounds from disk
        sigs = compute_all_env_signatures(db, well_bounds=post_nw_boxes)
        for sg in db.symmetry_groups:
            for lname, rname in sg.pairs:
                if lname == rname or lname not in sigs or rname not in sigs:
                    continue
                tf_obj = infer_pair_transform(db.instances[lname], db.instances[rname], axis_x)
                d_ij = compute_pair_env_distance(sigs[lname], sigs[rname], tf_obj)
                max_d_env = max(max_d_env, d_ij)
        d_env_zero_legal = max_d_env < 1e-6

        # 6f. Full-layer M1..M6 min width, PRL/EOL spacing, and VIA1..VIA5 4-way enclosure DRC check on `.pp.gds`
        via_rules = extract_via_rules(rules)
        m6_dt_req = rules.get_datatype("M6", 40)

        post_metals_disk: Dict[str, List[Box]] = {}
        for idx_m in range(1, 7):
            mname = f"M{idx_m}"
            mlay_id = rules.get_layer_id(mname, 30 + idx_m)
            mpolys = [p for p in post_polys_disk if p.layer == mlay_id]
            post_metals_disk[mname] = [Box(*p.bbox) for p in mpolys]
            req_dt = rules.get_datatype(mname, 40 if idx_m == 6 else 0)
            for mp in mpolys:
                mb = Box(*mp.bbox)
                ok_w, _, _ = check_box_min_width(rules, mname, mb)
                if not ok_w or mp.datatype != req_dt:
                    sp_viol_count += 1
                    if idx_m == 6:
                        m6_via5_drc_legal = False

        # Include device & dummy M1 port boxes as valid landing metal for VIA1
        dev_m1_ports: List[Box] = []
        for pin in db.pins.values():
            inst = db.instances[pin.instance_name]
            for _, glay, bx in inst.transformed_port_boxes().get(pin.port_name, []):
                if glay == m1_layer:
                    dev_m1_ports.append(bx)
        for dum in db.dummy_instances:
            for plist in dum.transformed_port_boxes().values():
                for _, glay, bx in plist:
                    if glay == m1_layer:
                        dev_m1_ports.append(bx)

        for idx_v in range(1, 6):
            vname = f"VIA{idx_v}"
            vr = via_rules[vname]
            vspec = getattr(rules, "via_rules", {}).get(vname)
            if vspec is None:
                vspec = ViaRuleSpec(
                    name=vname,
                    gds_layer=vr.gds_layer,
                    datatype=vr.datatype,
                    lower_metal=vr.bot_layer,
                    upper_metal=vr.top_layer,
                    cut_w_nm=vr.cut_w_nm,
                    cut_h_nm=vr.cut_w_nm,
                    cut_sp_nm=vr.cut_sp_nm,
                    enc_lower_x=vr.enc_bot_nm,
                    enc_lower_y=vr.enc_bot_nm,
                    enc_upper_x=vr.enc_top_nm,
                    enc_upper_y=vr.enc_top_nm,
                    min_w_bot_nm=vr.min_w_bot_nm,
                    min_w_top_nm=vr.min_w_top_nm,
                    sp_top_nm=vr.sp_top_nm,
                )
            vpolys = [p for p in post_polys_disk if p.layer == vr.gds_layer]
            low_boxes = (post_metals_disk.get("M1", []) + dev_m1_ports) if idx_v == 1 else post_metals_disk.get(vr.bot_layer, [])
            up_boxes = post_metals_disk.get(vr.top_layer, [])

            for vp in vpolys:
                vb = Box(*vp.bbox)
                if vp.datatype != vr.datatype or min(vb.width, vb.height) < vr.cut_w_nm:
                    sp_viol_count += 1
                    if idx_v == 5:
                        m6_via5_drc_legal = False
                ok_enc, _ = check_via_enclosure_in_metals(vspec, vb, low_boxes, up_boxes)
                if not ok_enc:
                    sp_viol_count += 1
                    if idx_v == 5:
                        m6_via5_drc_legal = False

            for i_v in range(len(vpolys)):
                for j_v in range(i_v + 1, len(vpolys)):
                    dx_v, dy_v = Box(*vpolys[i_v].bbox).gap_xy(Box(*vpolys[j_v].bbox))
                    if dx_v * dx_v + dy_v * dy_v < vr.cut_sp_nm * vr.cut_sp_nm:
                        sp_viol_count += 1
                        if idx_v == 5:
                            m6_via5_drc_legal = False

        m6_polys_disk = [p for p in post_polys_disk if p.layer == m6_layer]
        for mp in m6_polys_disk:
            mb = Box(*mp.bbox)
            if mp.datatype != m6_dt_req or min(mb.width, mb.height) < m6_w_min:
                m6_via5_drc_legal = False

    zero_shorts_drc = (short_count == 0) and (sp_viol_count == 0) and m6_via5_drc_legal

    return PlacementVerificationReport(
        total_instances=total_insts,
        placed_instances=placed_insts,
        all_instances_on_mfg_grid=grid_ok,
        zero_device_overlaps=zero_overlaps,
        device_overlap_pairs=overlap_pairs,
        min_horizontal_channel_nm=min(min_h_chan) if min_h_chan else 0,
        min_vertical_channel_nm=min(min_v_chan) if min_v_chan else 0,
        symmetric_pairs_checked=sym_checked,
        symmetric_pairs_passed=sym_passed,
        all_sym_pairs_mirrored=all_sym_ok,
        max_sym_port_error_nm=max_port_err,
        pair_audits=pair_audits,
        well_separation_legal=well_legal,
        pmos_od_enclosed_count=pmos_enclosed,
        pmos_od_unecovered_count=pmos_uncovered,
        nmos_od_in_nwell_count=nmos_in_nwell,
        zero_pin_shorts_or_drc=zero_shorts_drc,
        inter_net_short_count=short_count,
        metal_spacing_violation_count=sp_viol_count,
        gp_gds_audit=gp_audit,
        pp_gds_audit=pp_audit,
        gp_polygons_match_db=gp_polys_match,
        nwell_pickup_legal=nwell_pickup_legal,
        no_sb_mismatch_shorts=no_sb_mismatch_shorts,
        dummies_tied_legal=dummies_tied_legal,
        vertical_gates_only=vertical_gates_only,
        d_env_zero_legal=d_env_zero_legal,
        max_d_env=round(max_d_env, 6),
        m6_via5_drc_legal=m6_via5_drc_legal,
    )
