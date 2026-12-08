"""Local OR-Tools CP-SAT Pin Access Planner for Dense Multi-Finger M1 Escape.

Jointly assigns non-conflicting `VIA1` coordinates and metal enclosure orientations across
tightly pitched M1 device fingers in a single small CP-SAT window before 3D A* routing,
eliminating early-net pin-blocking deadlocks without global SAT variable blowup.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ortools.sat.python import cp_model

from .db import Box, HierDB, PairTransform, RoutedVia
from .drc import DrcEngine
from .grid_graph import Grid3D, TargetComponent, extract_pin_target_components
from .symmetry import SymmetryAxis
from .via_selector import candidate_via_geometries


@dataclass(frozen=True)
class _PinAccessCandidate:
    comp_key: Tuple[int, int]  # (pin_idx, comp_id)
    net_name: str
    ix: int
    iy: int
    iz_m1: int
    iz_m2: int
    via: RoutedVia
    containment: int


@dataclass
class PinAccessPlan:
    """CP-SAT pin-escape assignment across dense M1 device fingers."""

    assigned_via_by_comp: Dict[Tuple[int, int], RoutedVia] = field(default_factory=dict)
    preferred_nodes_by_comp: Dict[Tuple[int, int], Tuple[Tuple[int, int, int], ...]] = field(default_factory=dict)
    preferred_via_by_coord: Dict[Tuple[str, int, int], RoutedVia] = field(default_factory=dict)
    num_components: int = 0
    num_assigned: int = 0
    solve_time_sec: float = 0.0


def _pick_representative_m1_nodes(
    comp: TargetComponent,
    iz_m1: int,
    max_pts: int = 5,
) -> List[Tuple[int, int]]:
    m1_pts = sorted({(ix, iy) for ix, iy, iz in comp.access_nodes if iz == iz_m1})
    if len(m1_pts) <= max_pts:
        return m1_pts
    # Pick center + extremes + evenly spaced samples
    idxs = sorted({0, len(m1_pts) // 2, len(m1_pts) - 1})
    step = max(1, (len(m1_pts) - 1) // (max_pts - 1))
    for k in range(0, len(m1_pts), step):
        if k not in idxs:
            idxs.append(k)
        if len(idxs) >= max_pts:
            break
    return [m1_pts[i] for i in sorted(idxs)[:max_pts]]


def solve_cpsat_pin_access(
    db: HierDB,
    grid: Grid3D,
    drc: DrcEngine,
    axis: Optional[SymmetryAxis] = None,
    pin_access_mode: str = "all_shapes",
    max_time_sec: float = 1.5,
    pair_transforms: Sequence[PairTransform] = (),
) -> PinAccessPlan:
    """Jointly solve conflict-free M1->M2 `VIA1` pin-escape assignments via local CP-SAT."""
    t0 = time.perf_counter()
    if (
        db.rules.rule_mode != "pdk-accurate"
        or "VIA1" not in db.rules.via_rules
        or "M1" not in grid.layer_to_iz
        or "M2" not in grid.layer_to_iz
    ):
        return PinAccessPlan(solve_time_sec=0.0)

    vrule = db.rules.via_rules["VIA1"]
    iz_m1 = grid.layer_to_iz["M1"]
    iz_m2 = grid.layer_to_iz["M2"]
    low_gds = db.rules.layer_map[vrule.lower_metal]
    up_gds = db.rules.layer_map[vrule.upper_metal]

    # Collect M1 device components belonging to multi-component nets
    target_comps: List[TargetComponent] = []
    for net_name in sorted(db.nets.keys()):
        net_comps: List[TargetComponent] = []
        for p in db.net_pins(net_name):
            net_comps.extend(extract_pin_target_components(p, grid, pin_access_mode=pin_access_mode))
        if len(net_comps) < 2:
            continue
        for c in net_comps:
            pin = db.pins[c.pin_idx]
            if pin.is_io or pin.is_guard_ring:
                continue
            if any(sh.layer_name == "M1" for sh in c.shapes):
                target_comps.append(c)

    if not target_comps:
        return PinAccessPlan(solve_time_sec=round(time.perf_counter() - t0, 4))

    cands_by_comp: Dict[Tuple[int, int], List[_PinAccessCandidate]] = {}
    comp_centers: Dict[Tuple[int, int], Tuple[int, int]] = {}
    comp_nets: Dict[Tuple[int, int], str] = {}

    for comp in target_comps:
        ckey = (comp.pin_idx, comp.comp_id)
        comp_centers[ckey] = comp.shapes[0].box.center
        comp_nets[ckey] = comp.net_name
        pts = _pick_representative_m1_nodes(comp, iz_m1, max_pts=5)
        comp_cands: List[_PinAccessCandidate] = []
        for ix, iy in pts:
            cx, cy = grid.xs[ix], grid.ys[iy]
            geom_list = candidate_via_geometries(vrule, db.rules, cx, cy)
            per_pt: List[Tuple[int, RoutedVia]] = []
            for cut_box, lpad, upad in geom_list:
                ok_cut, _, _ = drc.check_via_cut(comp.net_name, vrule, cut_box, allow_soft_routed_conflicts=False)
                if not ok_cut:
                    continue
                ok_low, _, _ = drc.check_metal_box(comp.net_name, vrule.lower_metal, lpad, allow_soft_routed_conflicts=False)
                if not ok_low:
                    continue
                ok_up, _, _ = drc.check_metal_box(comp.net_name, vrule.upper_metal, upad, allow_soft_routed_conflicts=False)
                if not ok_up:
                    continue
                contain = drc.metal_containment_score(comp.net_name, vrule.lower_metal, lpad)
                rvia = RoutedVia(
                    net_name=comp.net_name,
                    via_name="VIA1",
                    gds_layer=vrule.gds_layer,
                    datatype=vrule.datatype,
                    x=cx,
                    y=cy,
                    cut_box=cut_box,
                    lower_metal=vrule.lower_metal,
                    lower_gds_layer=low_gds,
                    lower_pad=lpad,
                    upper_metal=vrule.upper_metal,
                    upper_gds_layer=up_gds,
                    upper_pad=upad,
                )
                per_pt.append((contain, rvia))
            per_pt.sort(key=lambda item: (-item[0], item[1].lower_pad.area + item[1].upper_pad.area))
            for contain, rvia in per_pt[:2]:
                comp_cands.append(
                    _PinAccessCandidate(
                        comp_key=ckey,
                        net_name=comp.net_name,
                        ix=ix,
                        iy=iy,
                        iz_m1=iz_m1,
                        iz_m2=iz_m2,
                        via=rvia,
                        containment=contain,
                    )
                )
        if comp_cands:
            cands_by_comp[ckey] = comp_cands[:8]

    if not cands_by_comp:
        return PinAccessPlan(
            num_components=len(target_comps),
            solve_time_sec=round(time.perf_counter() - t0, 4),
        )

    model = cp_model.CpModel()
    b_vars: Dict[Tuple[Tuple[int, int], int], cp_model.BoolVar] = {}
    flat_cands: List[Tuple[_PinAccessCandidate, cp_model.BoolVar]] = []

    for ckey, clist in cands_by_comp.items():
        c_bools: List[cp_model.BoolVar] = []
        for k, cand in enumerate(clist):
            bv = model.NewBoolVar(f"pa_{ckey[0]}_{ckey[1]}_{k}")
            b_vars[(ckey, k)] = bv
            c_bools.append(bv)
            flat_cands.append((cand, bv))
        model.AddAtMostOne(c_bools)

    # Pairwise inter-net VIA1 / M1 / M2 conflict mutual exclusion
    halo = max(vrule.cut_spacing, 350)
    n_flat = len(flat_cands)
    for i in range(n_flat):
        ci, bi = flat_cands[i]
        vi = ci.via
        box_i = Box(
            min(vi.lower_pad.xmin, vi.upper_pad.xmin),
            min(vi.lower_pad.ymin, vi.upper_pad.ymin),
            max(vi.lower_pad.xmax, vi.upper_pad.xmax),
            max(vi.lower_pad.ymax, vi.upper_pad.ymax),
        ).expanded(halo)
        for j in range(i + 1, n_flat):
            cj, bj = flat_cands[j]
            if ci.net_name == cj.net_name:
                continue
            vj = cj.via
            box_j = Box(
                min(vj.lower_pad.xmin, vj.upper_pad.xmin),
                min(vj.lower_pad.ymin, vj.upper_pad.ymin),
                max(vj.lower_pad.xmax, vj.upper_pad.xmax),
                max(vj.lower_pad.ymax, vj.upper_pad.ymax),
            )
            if not box_i.intersects(box_j, proper=False):
                continue

            conflict = False
            if vi.cut_box.euclidean_distance(vj.cut_box) < float(vrule.cut_spacing) - 1e-6:
                conflict = True
            if not conflict:
                _, sp_m1 = drc.required_metal_spacing("M1", vi.lower_pad, vj.lower_pad)
                if vi.lower_pad.intersects(vj.lower_pad, proper=False) or vi.lower_pad.euclidean_distance(vj.lower_pad) < float(sp_m1) - 1e-6:
                    conflict = True
            if not conflict:
                _, sp_m2 = drc.required_metal_spacing("M2", vi.upper_pad, vj.upper_pad)
                if vi.upper_pad.intersects(vj.upper_pad, proper=False) or vi.upper_pad.euclidean_distance(vj.upper_pad) < float(sp_m2) - 1e-6:
                    conflict = True

            if conflict:
                model.AddBoolOr([bi.Not(), bj.Not()])

    # Optional symmetry preference between transformed pin components (`axis` or `pair_transforms`)
    mirror_bonus_vars: List[cp_model.BoolVar] = []
    active_xforms: List[PairTransform] = list(pair_transforms)
    if axis is not None:
        active_xforms.append(axis.to_transform())

    if active_xforms:
        sym_net_map: Dict[str, str] = {}
        for na, nb in db.symmetric_net_pairs:
            na_r = db.resolve_net_name(na)
            nb_r = db.resolve_net_name(nb)
            sym_net_map[na_r] = nb_r
            sym_net_map[nb_r] = na_r

        comp_keys = sorted(cands_by_comp.keys())
        for i in range(len(comp_keys)):
            k1 = comp_keys[i]
            n1 = comp_nets[k1]
            cx1, cy1 = comp_centers[k1]
            for j in range(i + 1, len(comp_keys)):
                k2 = comp_keys[j]
                n2 = comp_nets[k2]
                if not (n1 == n2 or sym_net_map.get(n1) == n2):
                    continue
                cx2, cy2 = comp_centers[k2]
                matched_xf: Optional[PairTransform] = None
                for xf in active_xforms:
                    rx1, ry1 = xf.apply_point(cx1, cy1)
                    if abs(rx1 - cx2) <= 25 and abs(ry1 - cy2) <= 25:
                        matched_xf = xf
                        break
                    ix1, iy1 = xf.inverse_point(cx1, cy1)
                    if abs(ix1 - cx2) <= 25 and abs(iy1 - cy2) <= 25:
                        matched_xf = xf.inverted()
                        break
                if matched_xf is not None:
                    for idx1, c1 in enumerate(cands_by_comp[k1]):
                        mx, my = matched_xf.apply_point(c1.via.x, c1.via.y)
                        for idx2, c2 in enumerate(cands_by_comp[k2]):
                            if c2.via.x == mx and c2.via.y == my:
                                mb = model.NewBoolVar(f"sym_pa_{k1[0]}_{k1[1]}_{idx1}_{k2[0]}_{k2[1]}_{idx2}")
                                b1 = b_vars[(k1, idx1)]
                                b2 = b_vars[(k2, idx2)]
                                model.Add(mb <= b1)
                                model.Add(mb <= b2)
                                mirror_bonus_vars.append(mb)
                                break

    obj_terms = [
        (10000 + max(0, cand.containment // 20)) * bv
        for cand, bv in flat_cands
    ]
    for mb in mirror_bonus_vars:
        obj_terms.append(2500 * mb)
    model.Maximize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.2, float(max_time_sec))
    solver.parameters.num_search_workers = 2
    status = solver.Solve(model)

    assigned_via_by_comp: Dict[Tuple[int, int], RoutedVia] = {}
    preferred_nodes_by_comp: Dict[Tuple[int, int], Tuple[Tuple[int, int, int], ...]] = {}
    preferred_via_by_coord: Dict[Tuple[str, int, int], RoutedVia] = {}

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for ckey, clist in cands_by_comp.items():
            for k, cand in enumerate(clist):
                if solver.Value(b_vars[(ckey, k)]) == 1:
                    assigned_via_by_comp[ckey] = cand.via
                    preferred_nodes_by_comp[ckey] = (
                        (cand.ix, cand.iy, cand.iz_m1),
                        (cand.ix, cand.iy, cand.iz_m2),
                    )
                    preferred_via_by_coord[(cand.net_name, cand.via.x, cand.via.y)] = cand.via
                    break

    return PinAccessPlan(
        assigned_via_by_comp=assigned_via_by_comp,
        preferred_nodes_by_comp=preferred_nodes_by_comp,
        preferred_via_by_coord=preferred_via_by_coord,
        num_components=len(target_comps),
        num_assigned=len(assigned_via_by_comp),
        solve_time_sec=round(time.perf_counter() - t0, 4),
    )
