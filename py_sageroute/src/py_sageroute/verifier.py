"""Independent geometric 3D connectivity, short-circuit, and LVS label verifier.

Reads the final binary `<top>.route.gds` from disk and extracts true physical
3D connected components over `M1..M6` and `VIA1..VIA5` without relying on router state.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared_analog_pnr.pdk_rules import (  # noqa: E402
    check_box_min_width,
    check_via_enclosure_in_metals,
)

from .db import Box, HierDB
from .drc import DrcEngine
from .gds_io import GdsCell, read_gds
from .parasitic_model import NetParasitics, extract_layout_parasitics


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


@dataclass
class GeometricVerificationReport:
    """Signoff report produced from independent physical polygon extraction."""

    all_multi_pin_nets_connected: bool
    zero_inter_net_shorts: bool
    all_lvs_ports_labeled: bool
    connected_multi_pin_nets: List[str] = field(default_factory=list)
    open_nets: Dict[str, int] = field(default_factory=dict)  # net -> distinct physical component count
    shorted_net_pairs: List[Tuple[str, str]] = field(default_factory=list)
    missing_lvs_labels: List[str] = field(default_factory=list)
    labeled_ports_found: List[str] = field(default_factory=list)
    metal_polygon_counts: Dict[str, int] = field(default_factory=dict)
    via_polygon_counts: Dict[str, int] = field(default_factory=dict)


@dataclass
class DrcVerificationReport:
    """Independent full-layer GDS DRC signoff report."""

    drc_clean: bool
    violation_count: int
    checked_metals: List[str] = field(default_factory=list)
    checked_vias: List[str] = field(default_factory=list)
    violations: List[Dict[str, object]] = field(default_factory=list)


@dataclass
class PairMatchingRecord:
    """Electrical & via-count matching result for one symmetric differential pair."""

    net_a: str
    net_b: str
    c_total_a_ff: float
    c_total_b_ff: float
    delta_c_ff: float
    r_eff_a_ohm: float
    r_eff_b_ohm: float
    delta_r_ohm: float
    k_clk_a_ff: float
    k_clk_b_ff: float
    delta_k_clk_ff: float
    via_diff_by_layer: Dict[str, int] = field(default_factory=dict)
    cap_tol_ff: float = 0.10
    coup_tol_ff: float = 0.05
    res_tol_ohm: float = 5.0
    passed: bool = True


@dataclass
class ElectricalMatchingReport:
    """Post-route electrical parasitic extraction and differential matching signoff report."""

    all_pairs_matched: bool
    cap_tol_ff: float
    coup_tol_ff: float
    res_tol_ohm: float = 5.0
    net_parasitics: Dict[str, Dict[str, object]] = field(default_factory=dict)
    pair_matching: List[PairMatchingRecord] = field(default_factory=list)


def _extract_gds_connectivity(
    flat: GdsCell,
    db: HierDB,
    check_all_pin_shapes: bool = True,
) -> Tuple[
    List[Tuple[str, Box, int]],
    Dict[str, List[int]],
    Dict[str, Dict[Tuple[int, int], List[int]]],
    _UnionFind,
    Dict[int, Set[str]],
    Dict[str, Set[int]],
    List[str],
    Dict[str, int],
]:
    """Shared GDS 3D polygon extraction + Union-Find connectivity builder."""
    rules = db.rules
    metal_names = set(rules.routing_metals)
    via_names = set(rules.routing_vias)

    shapes: List[Tuple[str, Box, int]] = []  # (layer_name, Box, datatype)
    by_layer: Dict[str, List[int]] = {m: [] for m in metal_names | via_names}

    for poly in flat.polygons:
        lname = rules.gds_to_layer.get(poly.layer)
        if lname in by_layer:
            idx = len(shapes)
            shapes.append((lname, Box(*poly.bbox), poly.datatype))
            by_layer[lname].append(idx)

    uf = _UnionFind(len(shapes))
    bucket_nm = 1000

    for mname in rules.routing_metals:
        indices = by_layer.get(mname, [])
        grid: Dict[Tuple[int, int], List[int]] = {}
        for sidx in indices:
            b = shapes[sidx][1]
            for cx in range(b.xmin // bucket_nm, b.xmax // bucket_nm + 1):
                for cy in range(b.ymin // bucket_nm, b.ymax // bucket_nm + 1):
                    for other_idx in grid.get((cx, cy), ()):
                        if shapes[other_idx][1].intersects(b, proper=False):
                            uf.union(sidx, other_idx)
                    grid.setdefault((cx, cy), []).append(sidx)

    metal_grids: Dict[str, Dict[Tuple[int, int], List[int]]] = {}
    for mname in rules.routing_metals:
        mg: Dict[Tuple[int, int], List[int]] = {}
        for sidx in by_layer.get(mname, []):
            b = shapes[sidx][1]
            for cx in range(b.xmin // bucket_nm, b.xmax // bucket_nm + 1):
                for cy in range(b.ymin // bucket_nm, b.ymax // bucket_nm + 1):
                    mg.setdefault((cx, cy), []).append(sidx)
        metal_grids[mname] = mg

    for vname, vrule in rules.via_rules.items():
        v_indices = by_layer.get(vname, [])
        low_grid = metal_grids.get(vrule.lower_metal, {})
        up_grid = metal_grids.get(vrule.upper_metal, {})
        for vidx in v_indices:
            vbox = shapes[vidx][1]
            for target_grid in (low_grid, up_grid):
                for cx in range(vbox.xmin // bucket_nm, vbox.xmax // bucket_nm + 1):
                    for cy in range(vbox.ymin // bucket_nm, vbox.ymax // bucket_nm + 1):
                        for midx in target_grid.get((cx, cy), ()):
                            if shapes[midx][1].intersects(vbox, proper=False):
                                uf.union(vidx, midx)

    net_roots: Dict[str, Set[int]] = {}
    connected_multi: List[str] = []
    open_nets: Dict[str, int] = {}

    for net_name in sorted(db.nets.keys()):
        pins = db.net_pins(net_name)
        pin_comp_sets: List[Set[int]] = []

        for p in pins:
            this_pin_roots: Set[int] = set()
            for sh in p.shapes:
                mg = metal_grids.get(sh.layer_name, {})
                b = sh.box
                matched_root: Optional[int] = None
                for cx in range(b.xmin // bucket_nm, b.xmax // bucket_nm + 1):
                    for cy in range(b.ymin // bucket_nm, b.ymax // bucket_nm + 1):
                        for midx in mg.get((cx, cy), ()):
                            if shapes[midx][1].contains_box(b) or shapes[midx][1].intersects(b, proper=True):
                                matched_root = uf.find(midx)
                                break
                        if matched_root is not None:
                            break
                    if matched_root is not None:
                        break

                if matched_root is not None:
                    this_pin_roots.add(matched_root)
                else:
                    this_pin_roots.add(-(p.idx * 100 + len(this_pin_roots) + 1))

                if check_all_pin_shapes and not p.is_io and not p.is_guard_ring:
                    pin_comp_sets.append({matched_root if matched_root is not None else -(p.idx * 100 + 99)})

            if not (check_all_pin_shapes and not p.is_io and not p.is_guard_ring) and this_pin_roots:
                pin_comp_sets.append(this_pin_roots)

        all_roots_for_net: Set[int] = set()
        for rs in pin_comp_sets:
            all_roots_for_net |= rs
        net_roots[net_name] = all_roots_for_net

        if len(pin_comp_sets) >= 2:
            common = set(pin_comp_sets[0])
            for rs in pin_comp_sets[1:]:
                common &= rs
            if len(common) >= 1 and all(r >= 0 for r in common):
                connected_multi.append(net_name)
            else:
                open_nets[net_name] = len(all_roots_for_net)

    root_to_nets: Dict[int, Set[str]] = {}
    for net_name, roots in net_roots.items():
        for r in roots:
            if r >= 0:
                root_to_nets.setdefault(r, set()).add(net_name)

    return (shapes, by_layer, metal_grids, uf, root_to_nets, net_roots, connected_multi, open_nets)


def verify_routed_gds(
    route_gds_path: str | Path,
    db: HierDB,
    check_all_pin_shapes: bool = True,
) -> GeometricVerificationReport:
    """Independently extract 3D electrical connectivity and shorts from `<top>.route.gds`."""
    lib = read_gds(route_gds_path)
    top = lib.top_cells()[0]
    flat = lib.flatten_cell(top.name)
    rules = db.rules

    _, by_layer, _, _, root_to_nets, _, connected_multi, open_nets = _extract_gds_connectivity(
        flat, db, check_all_pin_shapes=check_all_pin_shapes
    )

    short_pairs_set: Set[Tuple[str, str]] = set()
    for nset in root_to_nets.values():
        if len(nset) > 1:
            nsorted = sorted(nset)
            for i in range(len(nsorted)):
                for j in range(i + 1, len(nsorted)):
                    short_pairs_set.add((nsorted[i], nsorted[j]))

    # LVS port text verification
    found_labels = {t.string for t in flat.texts}
    expected_labels = db.config.lvs_pins if db.config.lvs_pins else [
        n.name for n in db.nets.values() if n.is_external_port
    ]
    missing_labels = [lbl for lbl in expected_labels if lbl not in found_labels]

    metal_counts = {m: len(by_layer.get(m, [])) for m in rules.routing_metals}
    via_counts = {v: len(by_layer.get(v, [])) for v in rules.routing_vias}

    return GeometricVerificationReport(
        all_multi_pin_nets_connected=(len(open_nets) == 0),
        zero_inter_net_shorts=(len(short_pairs_set) == 0),
        all_lvs_ports_labeled=(len(missing_labels) == 0),
        connected_multi_pin_nets=connected_multi,
        open_nets=open_nets,
        shorted_net_pairs=sorted(short_pairs_set),
        missing_lvs_labels=missing_labels,
        labeled_ports_found=sorted(found_labels),
        metal_polygon_counts=metal_counts,
        via_polygon_counts=via_counts,
    )


def verify_gds_drc(
    route_gds_path: str | Path,
    db: HierDB,
) -> DrcVerificationReport:
    """Independent full-layer spacing/via-cut DRC check over polygons extracted from `<top>.route.gds`."""
    lib = read_gds(route_gds_path)
    top = lib.top_cells()[0]
    flat = lib.flatten_cell(top.name)
    rules = db.rules
    drc = DrcEngine(rules, db.config)

    shapes, by_layer, _, uf, root_to_nets, _, _, _ = _extract_gds_connectivity(flat, db, check_all_pin_shapes=True)

    # Identify static polygon signatures so pre-existing PCell/pp.gds static-to-static pairs are distinguished
    base_sigs: Set[Tuple[str, Box]] = set()
    for poly in db.base_polygons:
        lname = rules.gds_to_layer.get(poly.layer)
        if lname:
            base_sigs.add((lname, Box(*poly.bbox)))

    post_sigs: Set[Tuple[str, Box]] = set()
    for poly in db.post_place_polygons:
        lname = rules.gds_to_layer.get(poly.layer)
        if lname:
            post_sigs.add((lname, Box(*poly.bbox)))

    static_sigs: Set[Tuple[str, Box]] = base_sigs | post_sigs
    unified = rules.to_unified_rules()

    violations: List[Dict[str, object]] = []
    bucket_nm = 1000

    # Group metal rectangles by (layer_name, connectivity_root) for min_width & via_enclosure checks
    metal_by_layer_root: Dict[Tuple[str, int], List[Box]] = {}
    for mname in rules.routing_metals:
        for sidx in by_layer.get(mname, []):
            metal_by_layer_root.setdefault((mname, uf.find(sidx)), []).append(shapes[sidx][1])

    # Check minimum metal width on all routed wires, via pads, and post-place metals (skipping raw PCell base_polygons)
    for mname in rules.routing_metals:
        for sidx in by_layer.get(mname, []):
            b = shapes[sidx][1]
            if (mname, b) in base_sigs:
                continue
            ok_mw, actual_w, req_w = check_box_min_width(unified, mname, b)
            if not ok_mw:
                ra = uf.find(sidx)
                # Ignore legacy PANDA pp.gds redundant corner filler slivers strictly inside a larger same-root bar
                if (mname, b) in post_sigs and any(
                    ob != b and ob.contains_box(b) for ob in metal_by_layer_root.get((mname, ra), ())
                ):
                    continue
                na = ",".join(sorted(root_to_nets.get(ra, {"__OBS__"})))
                violations.append(
                    {
                        "rule": "min_width",
                        "layer": mname,
                        "net_a": na,
                        "net_b": na,
                        "actual_nm": float(actual_w),
                        "required_nm": float(req_w),
                        "box": b.to_list(),
                    }
                )

    # Check metal spacing (min, PRL, EOL) across distinct physical connectivity roots
    for mname in rules.routing_metals:
        indices = by_layer.get(mname, [])
        if len(indices) < 2:
            continue
        prl_max = rules.prl_rules_nm.get(mname, (0, 0, 0))[2]
        for tier in rules.prl_multi_rules_nm.get(mname, ()):
            if tier[2] > prl_max:
                prl_max = tier[2]
        halo = max(
            rules.metal_spacing(mname, db.config.min_spacing),
            prl_max,
            rules.eol_rules_nm.get(mname, (0, 0, 0))[2],
        ) + 10
        grid: Dict[Tuple[int, int], List[int]] = {}
        for sidx in indices:
            b = shapes[sidx][1]
            cx0, cy0 = (b.xmin - halo) // bucket_nm, (b.ymin - halo) // bucket_nm
            cx1, cy1 = (b.xmax + halo) // bucket_nm, (b.ymax + halo) // bucket_nm
            seen_other: Set[int] = set()
            is_stat_a = (mname, b) in static_sigs
            ra = uf.find(sidx)
            for cx in range(cx0, cx1 + 1):
                for cy in range(cy0, cy1 + 1):
                    for oidx in grid.get((cx, cy), ()):
                        if oidx in seen_other:
                            continue
                        seen_other.add(oidx)
                        if uf.find(oidx) == ra:
                            continue
                        ob = shapes[oidx][1]
                        is_stat_b = (mname, ob) in static_sigs
                        if is_stat_a and is_stat_b:
                            continue
                        rtype, req_sp = drc.required_metal_spacing(
                            mname, b, ob, is_static_neighbor=(is_stat_a or is_stat_b)
                        )
                        dist = b.euclidean_distance(ob)
                        if dist < float(req_sp) - 1e-6:
                            na = ",".join(sorted(root_to_nets.get(ra, {"__OBS__"})))
                            nb = ",".join(sorted(root_to_nets.get(uf.find(oidx), {"__OBS__"})))
                            violations.append(
                                {
                                    "rule": rtype,
                                    "layer": mname,
                                    "net_a": na,
                                    "net_b": nb,
                                    "actual_nm": round(dist, 2),
                                    "required_nm": float(req_sp),
                                }
                            )
            for cx in range(b.xmin // bucket_nm, b.xmax // bucket_nm + 1):
                for cy in range(b.ymin // bucket_nm, b.ymax // bucket_nm + 1):
                    grid.setdefault((cx, cy), []).append(sidx)

    # Check via cut-to-cut spacing
    for vname, vrule in rules.via_rules.items():
        indices = by_layer.get(vname, [])
        if len(indices) < 2:
            continue
        req_sp = vrule.cut_spacing
        halo = req_sp + 10
        grid_v: Dict[Tuple[int, int], List[int]] = {}
        for sidx in indices:
            b = shapes[sidx][1]
            is_stat_a = (vname, b) in static_sigs
            cx0, cy0 = (b.xmin - halo) // bucket_nm, (b.ymin - halo) // bucket_nm
            cx1, cy1 = (b.xmax + halo) // bucket_nm, (b.ymax + halo) // bucket_nm
            seen_other = set()
            for cx in range(cx0, cx1 + 1):
                for cy in range(cy0, cy1 + 1):
                    for oidx in grid_v.get((cx, cy), ()):
                        if oidx in seen_other:
                            continue
                        seen_other.add(oidx)
                        ob = shapes[oidx][1]
                        if b == ob:
                            continue
                        is_stat_b = (vname, ob) in static_sigs
                        if is_stat_a and is_stat_b:
                            continue
                        dist = b.euclidean_distance(ob)
                        if dist < float(req_sp) - 1e-6:
                            ra = uf.find(sidx)
                            rb = uf.find(oidx)
                            violations.append(
                                {
                                    "rule": "via_spacing",
                                    "layer": vname,
                                    "net_a": ",".join(sorted(root_to_nets.get(ra, {"__OBS__"}))),
                                    "net_b": ",".join(sorted(root_to_nets.get(rb, {"__OBS__"}))),
                                    "actual_nm": round(dist, 2),
                                    "required_nm": float(req_sp),
                                }
                            )
            for cx in range(b.xmin // bucket_nm, b.xmax // bucket_nm + 1):
                for cy in range(b.ymin // bucket_nm, b.ymax // bucket_nm + 1):
                    grid_v.setdefault((cx, cy), []).append(sidx)

    # Check 4-way via enclosure in lower & upper connected-component metal shapes
    for vname, vrule in rules.via_rules.items():
        v_spec = unified.via_rules.get(vname) or vrule.to_spec()
        for vidx in by_layer.get(vname, []):
            vbox = shapes[vidx][1]
            if (vname, vbox) in base_sigs:
                continue
            rv = uf.find(vidx)
            low_boxes = metal_by_layer_root.get((vrule.lower_metal, rv), [])
            up_boxes = metal_by_layer_root.get((vrule.upper_metal, rv), [])
            ok_enc, msg_enc = check_via_enclosure_in_metals(v_spec, vbox, low_boxes, up_boxes)
            if not ok_enc:
                na = ",".join(sorted(root_to_nets.get(rv, {"__OBS__"})))
                violations.append(
                    {
                        "rule": "via_enclosure",
                        "layer": vname,
                        "net_a": na,
                        "net_b": msg_enc,
                        "actual_nm": 0.0,
                        "required_nm": float(
                            max(
                                v_spec.enc_lower_x,
                                v_spec.enc_lower_y,
                                v_spec.enc_upper_x,
                                v_spec.enc_upper_y,
                            )
                        ),
                        "box": vbox.to_list(),
                    }
                )

    return DrcVerificationReport(
        drc_clean=(len(violations) == 0),
        violation_count=len(violations),
        checked_metals=list(rules.routing_metals),
        checked_vias=list(rules.routing_vias),
        violations=violations,
    )


def verify_electrical_and_matching(
    db: HierDB,
    *,
    cap_tol_ff: float = 0.10,
    coup_tol_ff: float = 0.05,
    res_tol_ohm: float = 5.0,
) -> ElectricalMatchingReport:
    """Extract per-net R/C/aggressor parasitics and verify symmetric pair matching tolerances."""
    parasitics: Dict[str, NetParasitics] = extract_layout_parasitics(db)
    net_dict: Dict[str, Dict[str, object]] = {}
    for nname, np_rec in sorted(parasitics.items()):
        net_dict[nname] = {
            "r_eff_ohm": np_rec.r_eff_ohm,
            "c_gnd_ff": np_rec.c_gnd_ff,
            "c_couple_ff": np_rec.c_couple_ff,
            "c_total_ff": np_rec.c_total_ff,
            "k_clk_ff": np_rec.k_clk_ff,
            "wirelength_nm": np_rec.wirelength_nm,
            "via_counts_by_layer": dict(np_rec.via_counts_by_layer),
        }

    pair_records: List[PairMatchingRecord] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    for raw_a, raw_b in db.symmetric_net_pairs:
        na = db.resolve_net_name(raw_a)
        nb = db.resolve_net_name(raw_b)
        if na == nb or na not in parasitics or nb not in parasitics:
            continue
        # Only verify multi-pin routed pairs (skip single-pin IO inputs like vinp/vinn)
        if not db.routed_wires.get(na) and not db.routed_wires.get(nb):
            continue
        key = (min(na, nb), max(na, nb))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)

        pa = parasitics[na]
        pb = parasitics[nb]
        dc = round(abs(pa.c_total_ff - pb.c_total_ff), 6)
        dr = round(abs(pa.r_eff_ohm - pb.r_eff_ohm), 6)
        dk = round(abs(pa.k_clk_ff - pb.k_clk_ff), 6)
        vlayers = sorted(set(pa.via_counts_by_layer.keys()) | set(pb.via_counts_by_layer.keys()))
        vdiff = {v: pa.via_counts_by_layer.get(v, 0) - pb.via_counts_by_layer.get(v, 0) for v in vlayers}
        passed = (
            (dc <= cap_tol_ff + 1e-9)
            and (dr <= res_tol_ohm + 1e-9)
            and (dk <= coup_tol_ff + 1e-9)
            and all(d == 0 for d in vdiff.values())
        )
        pair_records.append(
            PairMatchingRecord(
                net_a=na,
                net_b=nb,
                c_total_a_ff=pa.c_total_ff,
                c_total_b_ff=pb.c_total_ff,
                delta_c_ff=dc,
                r_eff_a_ohm=pa.r_eff_ohm,
                r_eff_b_ohm=pb.r_eff_ohm,
                delta_r_ohm=dr,
                k_clk_a_ff=pa.k_clk_ff,
                k_clk_b_ff=pb.k_clk_ff,
                delta_k_clk_ff=dk,
                via_diff_by_layer=vdiff,
                cap_tol_ff=cap_tol_ff,
                coup_tol_ff=coup_tol_ff,
                res_tol_ohm=res_tol_ohm,
                passed=passed,
            )
        )

    all_matched = all(pm.passed for pm in pair_records)
    return ElectricalMatchingReport(
        all_pairs_matched=all_matched,
        cap_tol_ff=cap_tol_ff,
        coup_tol_ff=coup_tol_ff,
        res_tol_ohm=res_tol_ohm,
        net_parasitics=net_dict,
        pair_matching=pair_records,
    )
