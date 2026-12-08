"""High-precision matched routing operators for v2 (`electrical-coupled` mode):

1. Four-column staggered cross-coupled pair full-terminal router (anti-D-G-short, equal per-layer vias).
2. Sensitive differential pair + VSS shield corridor co-routing.
3. Generalized `PairTransform T_ij` lockstep (mirror, central, and pure translation).
4. RCSP residual-branch capacitance/coupling matching helpers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Set, Tuple

from .db import Box, HierDB, PairTransform, RoutedVia, RoutedWire
from .ds_helpers import make_segment_box
from .grid_graph import TargetComponent, extract_pin_target_components
from .symmetry import SymmetricNetSpec
from .via_selector import coalesce_wires, deduplicate_vias

if TYPE_CHECKING:
    from .astar_router import DetailedRouter


def build_drain_forbidden_m1_zones(db: HierDB) -> Dict[str, List[Box]]:
    """Identify M1 zones between MOSFET Drain (`D`) and Gate (`G`) bridges where `D` must NOT extend on M1.

    In N65 PCells (`F1`), `D` M1 lies directly below/beside the `G` M1 bridge (`140 nm` gap),
    while `S` M1 flanks `G` at `55 nm`. Extending `D` on M1 toward `G` risks `D-G` shorts;
    instead `D` must escape from its open edge or in-place via `VIA1` onto `M2/M3`.
    """
    zones: Dict[str, List[Box]] = {}
    for inst in db.instances.values():
        d_boxes: List[Box] = []
        g_boxes: List[Box] = []
        d_nets: Set[str] = set()
        g_nets: Set[str] = set()
        for pin_idx in inst.pin_indices:
            pin = db.pins.get(pin_idx)
            if pin is None or pin.is_io or pin.is_guard_ring:
                continue
            if pin.port_name == "D":
                d_nets.add(pin.net_name)
                d_boxes.extend(sh.box for sh in pin.shapes if sh.layer_name == "M1")
            elif pin.port_name == "G":
                g_nets.add(pin.net_name)
                g_boxes.extend(sh.box for sh in pin.shapes if sh.layer_name == "M1")

        # Only forbid D->G extension when D and G belong to distinct electrical nets
        if not d_boxes or not g_boxes or (d_nets & g_nets):
            continue

        for db_box in d_boxes:
            for gb_box in g_boxes:
                # Build tight blocking band covering G's M1 and the gap between D and G
                corridor = Box(
                    min(db_box.xmin, gb_box.xmin),
                    min(db_box.ymax, gb_box.ymax),
                    max(db_box.xmax, gb_box.xmax),
                    max(db_box.ymin, gb_box.ymin),
                )
                g_guard = gb_box.expanded(85)
                for dn in d_nets:
                    zones.setdefault(dn, []).append(g_guard)
                    if corridor.area > 0:
                        zones[dn].append(corridor)
    return zones


def is_cross_coupled_pair(db: HierDB, spec: SymmetricNetSpec, transform: Optional[PairTransform]) -> bool:
    """Detect cross-coupled differential pairs (e.g. `voutp`/`voutn`) whose pins span both symmetry sides."""
    if spec.is_self_symmetric or transform is None:
        return False
    pins_a = [p for p in db.net_pins(spec.net_a) if not p.is_io and not p.is_guard_ring and p.shapes]
    pins_b = [p for p in db.net_pins(spec.net_b) if not p.is_io and not p.is_guard_ring and p.shapes]
    if len(pins_a) < 2 or len(pins_b) < 2:
        return False

    if transform.kind == "vertical_mirror":
        ax = transform.axis_x_2 / 2.0
        has_left = any(p.center[0] < ax - 50.0 for p in pins_a)
        has_right = any(p.center[0] > ax + 50.0 for p in pins_a)
        return has_left and has_right
    if transform.kind == "horizontal_mirror":
        ay = transform.axis_y_2 / 2.0
        has_bot = any(p.center[1] < ay - 50.0 for p in pins_a)
        has_top = any(p.center[1] > ay + 50.0 for p in pins_a)
        return has_bot and has_top
    if transform.kind in ("central", "translation"):
        # Cross-coupled if `net_a` connects to both sides of paired devices (`D` on one side, `G` on partner)
        ports_a = {p.port_name for p in pins_a}
        return ("D" in ports_a and "G" in ports_a) and len(spec.matched_pin_pairs) >= 2
    return False


def _via_layer_counts(vias: Sequence[RoutedVia]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for v in vias:
        counts[v.via_name] = counts.get(v.via_name, 0) + 1
    return counts


def _equalize_pair_via_counts(
    router: "DetailedRouter",
    na: str,
    nb: str,
    wires_a: List[RoutedWire],
    vias_a: List[RoutedVia],
    wires_b: List[RoutedWire],
    vias_b: List[RoutedVia],
    transform: PairTransform,
    allow_soft_conflicts: bool,
) -> None:
    """Ensure symmetric nets `na` and `nb` have equal per-layer via counts when structurally feasible."""
    ca = _via_layer_counts(vias_a)
    cb = _via_layer_counts(vias_b)
    all_vlayers = sorted(set(ca.keys()) | set(cb.keys()))
    for vname in all_vlayers:
        diff = ca.get(vname, 0) - cb.get(vname, 0)
        if diff == 0:
            continue
        # Try mirroring excess vias from the larger side onto the smaller side on existing metal overlap
        src_vias, dst_vias, dst_wires, dst_net, fwd = (
            (vias_a, vias_b, wires_b, nb, True) if diff > 0 else (vias_b, vias_a, wires_a, na, False)
        )
        need = abs(diff)
        existing_dst_xy = {(v.x, v.y) for v in dst_vias if v.via_name == vname}
        vrule = router.rules.via_rules.get(vname)
        if vrule is None:
            continue

        for sv in src_vias:
            if need <= 0:
                break
            if sv.via_name != vname:
                continue
            tx, ty = transform.apply_point(sv.x, sv.y) if fwd else transform.inverse_point(sv.x, sv.y)
            if (tx, ty) in existing_dst_xy:
                continue
            # Check that dst_net actually has metal on both lower and upper layers at (tx, ty)
            has_low = any(w.layer_name == vrule.lower_metal and w.box.contains_point(tx, ty) for w in dst_wires)
            has_up = any(w.layer_name == vrule.upper_metal and w.box.contains_point(tx, ty) for w in dst_wires)
            if not (has_low and has_up):
                continue
            cand_via, _conf = router._select_via_for_node(
                net_name=dst_net,
                via_name=vname,
                cx=tx,
                cy=ty,
                allow_soft_conflicts=allow_soft_conflicts,
            )
            if cand_via is not None:
                dst_vias.append(cand_via)
                router._commit_net_via(dst_net, cand_via)
                existing_dst_xy.add((tx, ty))
                need -= 1


def _collect_shield_corridors(
    router: "DetailedRouter",
    wires_a: Sequence[RoutedWire],
    wires_b: Sequence[RoutedWire],
    transform: PairTransform,
) -> List[Tuple[str, Box]]:
    """Propose symmetric 5nm-grid-aligned VSS shield rail candidates flanking forced-shield trunks."""
    proposals: List[Tuple[str, Box]] = []
    gnd_net = router.config.gnd_net
    w_shield = router.rules.snap_up(router.rules.min_width_nm.get("M2", 100))

    def _snap_box_mfg(b: Box) -> Box:
        return Box(
            router.rules.snap(b.xmin),
            router.rules.snap(b.ymin),
            router.rules.snap(b.xmax),
            router.rules.snap(b.ymax),
        )

    # Focus on longer M2/M3 trunk segments (>= 600 nm)
    seen: Set[Tuple[str, Box]] = set()
    for w in list(wires_a) + list(wires_b):
        if w.layer_name not in ("M2", "M3"):
            continue
        length = max(w.box.width, w.box.height)
        if length < 600:
            continue
        sp = router.rules.metal_spacing(w.layer_name, router.config.min_spacing)
        offset = (min(w.box.width, w.box.height) + w_shield) // 2 + sp + 40
        horiz = w.box.width >= w.box.height
        for sign in (-1, 1):
            if horiz:
                target_cy = w.box.center[1] + sign * offset
                iy_near = router.grid.nearest_iy(target_cy)
                grid_cy = router.grid.ys[iy_near]
                cy = grid_cy if abs(grid_cy - target_cy) <= 80 else target_cy
                cy = router.rules.snap(cy)
                x0 = router.rules.snap(w.box.xmin + 50)
                x1 = router.rules.snap(w.box.xmax - 50)
                if x1 <= x0:
                    continue
                sbox = _snap_box_mfg(make_segment_box(x0, cy, x1, cy, w_shield))
            else:
                target_cx = w.box.center[0] + sign * offset
                ix_near = router.grid.nearest_ix(target_cx)
                grid_cx = router.grid.xs[ix_near]
                cx = grid_cx if abs(grid_cx - target_cx) <= 80 else target_cx
                cx = router.rules.snap(cx)
                y0 = router.rules.snap(w.box.ymin + 50)
                y1 = router.rules.snap(w.box.ymax - 50)
                if y1 <= y0:
                    continue
                sbox = _snap_box_mfg(make_segment_box(cx, y0, cx, y1, w_shield))
            ok, _, _ = router.drc.check_metal_box(gnd_net, w.layer_name, sbox, allow_soft_routed_conflicts=False)
            if ok and (w.layer_name, sbox) not in seen:
                seen.add((w.layer_name, sbox))
                proposals.append((w.layer_name, sbox))
                # Also propose mirrored/transformed shield so both differential branches stay symmetrically shielded
                tbox = _snap_box_mfg(transform.apply_box(sbox))
                ok_t, _, _ = router.drc.check_metal_box(gnd_net, w.layer_name, tbox, allow_soft_routed_conflicts=False)
                if ok_t and (w.layer_name, tbox) not in seen:
                    seen.add((w.layer_name, tbox))
                    proposals.append((w.layer_name, tbox))
        if len(proposals) >= 12:
            break
    return proposals


def route_cross_coupled_four_column(
    router: "DetailedRouter",
    spec: SymmetricNetSpec,
    transform: PairTransform,
    *,
    allow_soft_conflicts: bool = False,
    present_penalty_factor: float = 1.5,
) -> Optional[Tuple[bool, Set[str], Optional[str]]]:
    """Operator 1: Four-column staggered cross-coupled router (prevents same-column short & D-G short)."""
    if transform.kind != "vertical_mirror":
        return None
    if "M2" not in router.grid.layer_to_iz or "M3" not in router.grid.layer_to_iz:
        return None
    if "VIA2" not in router.rules.via_rules:
        return None

    na, nb = spec.net_a, spec.net_b
    w_a = router.db.net_width_by_name.get(na) or router._prepare_net_sizing(router.db.nets[na])
    w_b = router.db.net_width_by_name.get(nb) or router._prepare_net_sizing(router.db.nets[nb])
    shared_w = max(w_a, w_b)
    router.db.net_width_by_name[na] = shared_w
    router.db.net_width_by_name[nb] = shared_w

    axis_x = transform.axis_x_2 / 2.0
    iz_m2 = router.grid.layer_to_iz["M2"]
    iz_m3 = router.grid.layer_to_iz["M3"]
    w_m2 = router._layer_wire_width(na, iz_m2, shared_w)
    w_m3 = router._layer_wire_width(na, iz_m3, shared_w)
    sp_m2 = router.rules.metal_spacing("M2", router.config.min_spacing)
    sp_m3 = router.rules.metal_spacing("M3", router.config.min_spacing)
    gds_m2 = router.rules.layer_map["M2"]
    gds_m3 = router.rules.layer_map["M3"]
    dt_m2 = router.rules.metal_datatype("M2")
    dt_m3 = router.rules.metal_datatype("M3")

    # Collect matched component pairs and partition into side 0 (left of axis) & side 1 (right of axis)
    paired_comps: List[Tuple[TargetComponent, TargetComponent]] = []
    used_comp_keys_a: Set[Tuple[int, int]] = set()
    used_comp_keys_b: Set[Tuple[int, int]] = set()
    for pa_idx, pb_idx in spec.matched_pin_pairs:
        ca_list = extract_pin_target_components(router.db.pins[pa_idx], router.grid, pin_access_mode=router.pin_access_mode)
        cb_list = extract_pin_target_components(router.db.pins[pb_idx], router.grid, pin_access_mode=router.pin_access_mode)
        used_b = set()
        for ca in ca_list:
            rx, ry = transform.apply_point(*ca.shapes[0].box.center)
            best_j = None
            best_d = 10**9
            for j, cb in enumerate(cb_list):
                if j in used_b:
                    continue
                bx, by = cb.shapes[0].box.center
                d = abs(rx - bx) + abs(ry - by)
                if d < best_d:
                    best_d = d
                    best_j = j
            if best_j is not None:
                used_b.add(best_j)
                cb = cb_list[best_j]
                paired_comps.append((ca, cb))
                used_comp_keys_a.add((ca.pin_idx, ca.comp_id))
                used_comp_keys_b.add((cb.pin_idx, cb.comp_id))

    side0_pairs: List[Tuple[TargetComponent, TargetComponent]] = []
    side1_pairs: List[Tuple[TargetComponent, TargetComponent]] = []
    for ca, cb in paired_comps:
        if ca.shapes[0].box.center[0] <= axis_x:
            side0_pairs.append((ca, cb))
        else:
            side1_pairs.append((ca, cb))

    if not side0_pairs or not side1_pairs:
        return None

    # Gather all Ys of involved pins to find clean cross-over bridge rows & spine spans
    all_ys: List[int] = []
    all_xs: List[int] = []
    for ca, cb in paired_comps:
        for c in (ca, cb):
            all_xs.append(c.shapes[0].box.center[0])
            all_ys.append(c.shapes[0].box.center[1])
    y_min_p, y_max_p = min(all_ys), max(all_ys)
    y_mid_p = (y_min_p + y_max_p) // 2

    # Candidate 4 symmetric columns: (ix_l_out, ix_l_in, ix_r_in, ix_r_out)
    # `na` uses (x_l_out, x_r_in), `nb` uses (x_r_out, x_l_in) -> exact `transform` mirror symmetry!
    prl_m3_max = max((t[2] for t in router.rules.prl_multi_rules_nm.get("M3", ())), default=sp_m3)
    min_col_gap = w_m3 + max(sp_m3, prl_m3_max, 260) + 40  # >= 400 nm so long M3 spines clear 260nm PRL spacing
    left_ixs = [
        ix for ix, x in enumerate(router.grid.xs)
        if x < axis_x - min_col_gap // 2 and x >= min(all_xs) - 1000
    ]
    # Prefer columns near middle of left cluster
    left_center_x = sum(ca.shapes[0].box.center[0] for ca, _ in side0_pairs) // len(side0_pairs)
    left_ixs.sort(key=lambda ix: abs(router.grid.xs[ix] - left_center_x))

    col_tuples: List[Tuple[int, int, int, int]] = []
    # Prefer inner columns near the symmetry axis (shortening the non-overlapping cross-axis M2 bridge)
    # while keeping outer columns near `left_center_x` and strictly separated by >= `min_col_gap`.
    inner_cands = sorted(left_ixs, key=lambda ix: -router.grid.xs[ix])[:12]
    max_x_in = max((router.grid.xs[ix] for ix in inner_cands), default=int(axis_x))
    outer_cands = [ix for ix in left_ixs if max_x_in - router.grid.xs[ix] >= min_col_gap][:14]
    for ix_in in inner_cands:
        x_in = router.grid.xs[ix_in]
        rx_in, _ = transform.apply_point(x_in, 0)
        ix_r_in = router.grid.x_to_ix.get(rx_in)
        if ix_r_in is None or (rx_in - x_in) < min_col_gap:
            continue
        for ix_out in outer_cands:
            x_out = router.grid.xs[ix_out]
            if x_in - x_out < min_col_gap:
                continue
            rx_out, _ = transform.apply_point(x_out, 0)
            ix_r_out = router.grid.x_to_ix.get(rx_out)
            if ix_r_out is None:
                continue
            col_tuples.append((ix_out, ix_in, ix_r_in, ix_r_out))
    col_tuples.sort(
        key=lambda t: (
            abs(router.grid.xs[t[0]] - left_center_x) + (router.grid.xs[t[2]] - router.grid.xs[t[0]]) // 2
        )
    )
    col_tuples = col_tuples[:12]

    if not col_tuples:
        return None

    # Candidate bridge row pairs `(iy_a, iy_b)` with separation >= w_m2 + sp_m2 + 180 (Miller & shield friendly),
    # prioritizing rows away from pin M2 landing rows to avoid M1 detour & M1+M3 same-column overlap
    min_row_gap = w_m2 + sp_m2 + 180
    x_span_lo = min(all_xs)
    x_span_hi = max(all_xs)
    raw_iy = sorted(
        [iy for iy, y in enumerate(router.grid.ys) if y_min_p - 600 <= y <= y_max_p + 600],
        key=lambda iy: (
            0 if all(abs(router.grid.ys[iy] - py) >= 200 for py in all_ys) else 1,
            abs(router.grid.ys[iy] - y_mid_p),
        ),
    )
    cand_iy = [
        iy for iy in raw_iy
        if not router._is_in_sensitive_keepout(x_span_lo, router.grid.ys[iy], x_span_hi, router.grid.ys[iy], iz_m2, net_name=na, partner_net=nb)
    ]
    if len(cand_iy) < 4:
        cand_iy = raw_iy
    row_pairs: List[Tuple[int, int]] = []
    for i, iy1 in enumerate(cand_iy[:16]):
        for iy2 in cand_iy[i + 1 : 18]:
            if abs(router.grid.ys[iy1] - router.grid.ys[iy2]) >= min_row_gap:
                row_pairs.append((iy1, iy2))
                row_pairs.append((iy2, iy1))
        if len(row_pairs) >= 16:
            break

    if not row_pairs:
        return None

    # Save baseline DRC state for clean rollback
    router._clear_unit((0, na, spec))
    best_solution: Optional[
        Tuple[
            Tuple[int, int, int],
            List[RoutedWire],
            List[RoutedVia],
            List[RoutedWire],
            List[RoutedVia],
            Set[str],
            int,
            int,
            int,
            int,
            int,
            int,
        ]
    ] = None
    candidates_found = 0

    for ix_lo, ix_li, ix_ri, ix_ro in col_tuples[:6]:
        x_lo, x_li = router.grid.xs[ix_lo], router.grid.xs[ix_li]
        x_ri, x_ro = router.grid.xs[ix_ri], router.grid.xs[ix_ro]

        for iy_a, iy_b in row_pairs[:8]:
            y_a, y_b = router.grid.ys[iy_a], router.grid.ys[iy_b]

            # Build symmetric horizontal M2 bridges + VIA2 junctions onto M3 columns
            br_a_m2 = make_segment_box(x_lo, y_a, x_ri, y_a, w_m2)
            br_b_m2 = make_segment_box(x_li, y_b, x_ro, y_b, w_m2)

            if router._is_in_sensitive_keepout(x_lo, y_a, x_ri, y_a, iz_m2, net_name=na, partner_net=nb):
                continue
            if router._is_in_sensitive_keepout(x_li, y_b, x_ro, y_b, iz_m2, net_name=nb, partner_net=na):
                continue

            ok_ba, c_ba, _ = router.drc.check_metal_box(na, "M2", br_a_m2, allow_soft_routed_conflicts=allow_soft_conflicts)
            ok_bb, c_bb, _ = router.drc.check_metal_box(nb, "M2", br_b_m2, allow_soft_routed_conflicts=allow_soft_conflicts)
            if not (ok_ba and ok_bb):
                continue
            _, req_sp_m2 = router.drc.required_metal_spacing("M2", br_a_m2, br_b_m2)
            if br_a_m2.intersects(br_b_m2, proper=False) or br_a_m2.euclidean_distance(br_b_m2) < float(req_sp_m2) - 1e-6:
                continue

            # Tentatively commit bridges and check 4 VIA2 junctions
            router._commit_net_wire(na, RoutedWire(na, "M2", gds_m2, dt_m2, br_a_m2))
            router._commit_net_wire(nb, RoutedWire(nb, "M2", gds_m2, dt_m2, br_b_m2))

            va0, cv_a0 = router._select_via_for_node(net_name=na, via_name="VIA2", cx=x_lo, cy=y_a, allow_soft_conflicts=allow_soft_conflicts)
            va1, cv_a1 = router._select_via_for_node(net_name=na, via_name="VIA2", cx=x_ri, cy=y_a, allow_soft_conflicts=allow_soft_conflicts)
            vb0, cv_b0 = router._select_via_for_node(net_name=nb, via_name="VIA2", cx=x_ro, cy=y_b, allow_soft_conflicts=allow_soft_conflicts)
            vb1, cv_b1 = router._select_via_for_node(net_name=nb, via_name="VIA2", cx=x_li, cy=y_b, allow_soft_conflicts=allow_soft_conflicts)

            if None in (va0, va1, vb0, vb1):
                router._clear_unit((0, na, spec))
                continue

            assert va0 is not None and va1 is not None and vb0 is not None and vb1 is not None
            router._commit_net_via(na, va0)
            router._commit_net_via(na, va1)
            router._commit_net_via(nb, vb0)
            router._commit_net_via(nb, vb1)

            wires_a: List[RoutedWire] = [RoutedWire(na, "M2", gds_m2, dt_m2, br_a_m2)]
            wires_b: List[RoutedWire] = [RoutedWire(nb, "M2", gds_m2, dt_m2, br_b_m2)]
            vias_a: List[RoutedVia] = [va0, va1]
            vias_b: List[RoutedVia] = [vb0, vb1]
            conflicts: Set[str] = set(c_ba | c_bb | cv_a0 | cv_a1 | cv_b0 | cv_b1)

            # Define target spine nodes on M3 along the 4 staggered columns
            col_ys = [iy for iy in range(router.grid.ny) if y_min_p - 600 <= router.grid.ys[iy] <= y_max_p + 600]
            spine_a_0 = {(ix_lo, iy, iz_m3) for iy in col_ys}
            spine_a_1 = {(ix_ri, iy, iz_m3) for iy in col_ys}

            # Route side 0 (`na` -> `x_lo`, `nb` -> `x_ro`) and side 1 (`na` -> `x_ri`, `nb` -> `x_li`) in lockstep
            a_spine_0_ys: List[int] = [y_a]
            b_spine_0_ys: List[int] = [y_b]
            a_spine_1_ys: List[int] = [y_a]
            b_spine_1_ys: List[int] = [y_b]
            connected_a: Set[Tuple[int, int, int]] = {(ix_lo, iy_a, iz_m3), (ix_ri, iy_a, iz_m3)}
            connected_b: Set[Tuple[int, int, int]] = {(ix_ro, iy_b, iz_m3), (ix_li, iy_b, iz_m3)}
            all_ok = True

            for group_pairs, target_spine_a, s_ys_a0, s_ys_b0 in (
                (side0_pairs, spine_a_0, a_spine_0_ys, b_spine_0_ys),
                (side1_pairs, spine_a_1, a_spine_1_ys, b_spine_1_ys),
            ):
                for ca, cb in group_pairs:
                    src_a = router._augmented_access_nodes(ca)
                    moves_a, conf_s, _ = router._search_two_subset_astar(
                        net_name=na,
                        source_nodes=src_a,
                        target_nodes=target_spine_a,
                        base_width_nm=shared_w,
                        allow_soft_conflicts=allow_soft_conflicts,
                        present_penalty_factor=present_penalty_factor,
                        mirror_net_name=nb,
                        pair_transform=transform,
                        max_expansions=35000,
                    )
                    if moves_a is None:
                        all_ok = False
                        break
                    moves_b: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []
                    for u, v in moves_a:
                        tu = router.grid.transform_node(*u, transform)
                        tv = router.grid.transform_node(*v, transform)
                        if tu is None or tv is None:
                            all_ok = False
                            break
                        moves_b.append((tu, tv))
                    if not all_ok:
                        break

                    wa, va, ta = router._materialize_and_commit_moves(
                        na, moves_a, shared_w, allow_soft_conflicts=allow_soft_conflicts
                    )
                    wb, vb, tb = router._materialize_and_commit_moves(
                        nb, moves_b, shared_w, allow_soft_conflicts=allow_soft_conflicts
                    )
                    wires_a.extend(wa)
                    vias_a.extend(va)
                    wires_b.extend(wb)
                    vias_b.extend(vb)
                    conflicts |= conf_s
                    connected_a |= src_a | ta
                    connected_b |= router._augmented_access_nodes(cb) | tb

                    # Record M3 tap Y-coordinate on the respective column
                    if moves_a:
                        end_a = moves_a[-1][1]
                        end_b = moves_b[-1][1]
                        s_ys_a0.append(router.grid.ys[end_a[1]])
                        s_ys_b0.append(router.grid.ys[end_b[1]])
                    else:
                        # Overlapping directly with spine node
                        hit = src_a & target_spine_a
                        if hit:
                            hy = router.grid.ys[next(iter(hit))[1]]
                            s_ys_a0.append(hy)
                            s_ys_b0.append(hy)
                if not all_ok:
                    break

            if not all_ok:
                router._clear_unit((0, na, spec))
                continue

            # Materialize the 4 M3 vertical spines (sharing identical symmetric Y-extent so L & C match!)
            y0_s0 = min(min(a_spine_0_ys), min(b_spine_0_ys))
            y1_s0 = max(max(a_spine_0_ys), max(b_spine_0_ys))
            y0_s1 = min(min(a_spine_1_ys), min(b_spine_1_ys))
            y1_s1 = max(max(a_spine_1_ys), max(b_spine_1_ys))

            spine_boxes = [
                (na, make_segment_box(x_lo, y0_s0, x_lo, y1_s0, w_m3)),
                (nb, make_segment_box(x_ro, y0_s0, x_ro, y1_s0, w_m3)),
                (na, make_segment_box(x_ri, y0_s1, x_ri, y1_s1, w_m3)),
                (nb, make_segment_box(x_li, y0_s1, x_li, y1_s1, w_m3)),
            ]
            spines_ok = True
            for snet, sbox in spine_boxes:
                ok_sp, c_sp, _ = router.drc.check_metal_box(snet, "M3", sbox, allow_soft_routed_conflicts=allow_soft_conflicts)
                if not ok_sp:
                    spines_ok = False
                    break
                conflicts |= c_sp
            if spines_ok:
                # Enforce mutual M3 spacing (including 260nm PRL) between na and nb spines
                for snet_a, box_a in spine_boxes:
                    if snet_a != na:
                        continue
                    for snet_b, box_b in spine_boxes:
                        if snet_b != nb:
                            continue
                        _, req_sp_s = router.drc.required_metal_spacing("M3", box_a, box_b)
                        if box_a.intersects(box_b, proper=False) or box_a.euclidean_distance(box_b) < float(req_sp_s) - 1e-6:
                            spines_ok = False
                            break
                    if not spines_ok:
                        break
            if not spines_ok:
                router._clear_unit((0, na, spec))
                continue

            for snet, sbox in spine_boxes:
                rw = RoutedWire(snet, "M3", gds_m3, dt_m3, sbox)
                router._commit_net_wire(snet, rw)
                if snet == na:
                    wires_a.append(rw)
                else:
                    wires_b.append(rw)

            # Add spine nodes into connected sets for any unmatched/IO pins
            for iy in col_ys:
                yv = router.grid.ys[iy]
                if y0_s0 <= yv <= y1_s0:
                    connected_a.add((ix_lo, iy, iz_m3))
                    connected_b.add((ix_ro, iy, iz_m3))
                if y0_s1 <= yv <= y1_s1:
                    connected_a.add((ix_ri, iy, iz_m3))
                    connected_b.add((ix_li, iy, iz_m3))

            # Connect any remaining unmatched / IO / multi-finger pins on na & nb via RCSP-aware A*
            rem_a: List[TargetComponent] = []
            for p in router.db.net_pins(na):
                for c in extract_pin_target_components(p, router.grid, pin_access_mode=router.pin_access_mode):
                    if (c.pin_idx, c.comp_id) not in used_comp_keys_a:
                        rem_a.append(c)
            rem_b: List[TargetComponent] = []
            for p in router.db.net_pins(nb):
                for c in extract_pin_target_components(p, router.grid, pin_access_mode=router.pin_access_mode):
                    if (c.pin_idx, c.comp_id) not in used_comp_keys_b:
                        rem_b.append(c)

            rem_ok = True
            for rem_list, rnet, r_conn, rw_list, rv_list in (
                (rem_a, na, connected_a, wires_a, vias_a),
                (rem_b, nb, connected_b, wires_b, vias_b),
            ):
                for comp in rem_list:
                    src_u = router._augmented_access_nodes(comp)
                    if src_u & r_conn:
                        r_conn |= src_u
                        continue
                    m_u, c_u, _ = router._search_two_subset_astar(
                        net_name=rnet,
                        source_nodes=src_u,
                        target_nodes=r_conn,
                        base_width_nm=shared_w,
                        allow_soft_conflicts=allow_soft_conflicts,
                        present_penalty_factor=present_penalty_factor,
                    )
                    if m_u is None:
                        rem_ok = False
                        break
                    wu, vu, tu = router._materialize_and_commit_moves(
                        rnet, m_u, shared_w, allow_soft_conflicts=allow_soft_conflicts
                    )
                    rw_list.extend(wu)
                    rv_list.extend(vu)
                    r_conn |= src_u | tu
                    conflicts |= c_u
                if not rem_ok:
                    break

            if not rem_ok:
                router._clear_unit((0, na, spec))
                continue

            # Coalesce, deduplicate, and enforce equal per-layer via counts across na and nb
            wires_a = coalesce_wires(wires_a)
            wires_b = coalesce_wires(wires_b)
            vias_a = deduplicate_vias(vias_a, router.rules)
            vias_b = deduplicate_vias(vias_b, router.rules)
            _equalize_pair_via_counts(
                router, na, nb, wires_a, vias_a, wires_b, vias_b, transform, allow_soft_conflicts
            )
            wires_a = coalesce_wires(wires_a)
            wires_b = coalesce_wires(wires_b)
            vias_a = deduplicate_vias(vias_a, router.rules)
            vias_b = deduplicate_vias(vias_b, router.rules)

            # Score candidate to avoid M1+M3 same-column overlaps and minimize M1/total wirelength
            m1_m3_ovl = 0
            m1_wl = 0
            tot_wl = 0
            for wlist in (wires_a, wires_b):
                m1_boxes = [w.box for w in wlist if w.layer_name == "M1"]
                m3_boxes = [w.box for w in wlist if w.layer_name == "M3"]
                for w in wlist:
                    tot_wl += max(w.box.width, w.box.height)
                    if w.layer_name == "M1":
                        m1_wl += max(w.box.width, w.box.height)
                for b1 in m1_boxes:
                    for b3 in m3_boxes:
                        if b1.intersects(b3, proper=True):
                            ox = min(b1.xmax, b3.xmax) - max(b1.xmin, b3.xmin)
                            oy = min(b1.ymax, b3.ymax) - max(b1.ymin, b3.ymin)
                            m1_m3_ovl += max(ox, oy)
            score = (m1_m3_ovl, m1_wl, tot_wl)
            if best_solution is None or score < best_solution[0]:
                best_solution = (
                    score,
                    wires_a,
                    vias_a,
                    wires_b,
                    vias_b,
                    set(conflicts),
                    y_a,
                    y_b,
                    x_lo,
                    x_li,
                    x_ri,
                    x_ro,
                )
            candidates_found += 1
            router._clear_unit((0, na, spec))
            if score[0] == 0 and m1_wl <= 500:
                break
            if candidates_found >= 4:
                break
        if best_solution is not None and ((best_solution[0][0] == 0 and best_solution[0][1] <= 500) or candidates_found >= 4):
            break

    if best_solution is not None:
        _, wires_a, vias_a, wires_b, vias_b, conflicts, y_a, y_b, x_lo, x_li, x_ri, x_ro = best_solution
        router._restore_drc_for_pair(na, nb, wires_a, vias_a, wires_b, vias_b)
        router.db.routed_wires[na] = wires_a
        router.db.routed_vias[na] = vias_a
        router.db.routed_wires[nb] = wires_b
        router.db.routed_vias[nb] = vias_b
        router._resync_drc_net(na)
        router._resync_drc_net(nb)
        router._resync_parasitic_net(na)
        router._resync_parasitic_net(nb)

        if na in router.db.forced_shield_nets or nb in router.db.forced_shield_nets:
            y_mid_br_raw = (y_a + y_b) // 2
            iy_mid = router.grid.nearest_iy(y_mid_br_raw)
            y_mid_br = (
                router.grid.ys[iy_mid]
                if abs(router.grid.ys[iy_mid] - y_mid_br_raw) <= 80
                else router.rules.snap(y_mid_br_raw)
            )
            w_sh = router.rules.snap_up(router.rules.min_width_nm.get("M2", 100))
            sx0 = router.rules.snap(min(x_lo, x_li) + 100)
            sx1 = router.rules.snap(max(x_ri, x_ro) - 100)
            if sx1 > sx0:
                mid_raw = make_segment_box(sx0, y_mid_br, sx1, y_mid_br, w_sh)
                mid_shield = Box(
                    router.rules.snap(mid_raw.xmin),
                    router.rules.snap(mid_raw.ymin),
                    router.rules.snap(mid_raw.xmax),
                    router.rules.snap(mid_raw.ymax),
                )
                ok_ms, _, _ = router.drc.check_metal_box(
                    router.config.gnd_net, "M2", mid_shield, allow_soft_routed_conflicts=False
                )
                if ok_ms:
                    router.shield_corridors.append(("M2", mid_shield))
            router.shield_corridors.extend(
                _collect_shield_corridors(router, router.db.routed_wires[na], router.db.routed_wires[nb], transform)
            )
        return (True, conflicts, None)

    router._clear_unit((0, na, spec))
    return None


def route_transform_matched_pair(
    router: "DetailedRouter",
    spec: SymmetricNetSpec,
    transform: PairTransform,
    *,
    allow_soft_conflicts: bool = False,
    present_penalty_factor: float = 1.5,
) -> Tuple[bool, Set[str], Optional[str]]:
    """Operator 2/3/4: Generalized `PairTransform` lockstep + RCSP residual matching + VSS shield guidance."""
    na, nb = spec.net_a, spec.net_b
    w_a = router.db.net_width_by_name.get(na) or router._prepare_net_sizing(router.db.nets[na])
    w_b = router.db.net_width_by_name.get(nb) or router._prepare_net_sizing(router.db.nets[nb])
    shared_w = max(w_a, w_b)
    router.db.net_width_by_name[na] = shared_w
    router.db.net_width_by_name[nb] = shared_w

    # Build matched component pairs between net_a and net_b under `PairTransform`
    paired_comps: List[Tuple[TargetComponent, TargetComponent]] = []
    for pa_idx, pb_idx in spec.matched_pin_pairs:
        ca_list = extract_pin_target_components(
            router.db.pins[pa_idx], router.grid, pin_access_mode=router.pin_access_mode
        )
        cb_list = extract_pin_target_components(
            router.db.pins[pb_idx], router.grid, pin_access_mode=router.pin_access_mode
        )
        used_b = set()
        for ca in ca_list:
            rx, ry = transform.apply_point(*ca.shapes[0].box.center)
            best_j = None
            best_d = 10**9
            for j, cb in enumerate(cb_list):
                if j in used_b:
                    continue
                bx, by = cb.shapes[0].box.center
                d = abs(rx - bx) + abs(ry - by)
                if d < best_d:
                    best_d = d
                    best_j = j
            if best_j is not None:
                used_b.add(best_j)
                paired_comps.append((ca, cb_list[best_j]))

    if len(paired_comps) <= 1 and not spec.unmatched_pins_a and not spec.unmatched_pins_b:
        ok_a, conf_a, err_a = router._route_single_net(
            na, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor
        )
        ok_b, conf_b, err_b = router._route_single_net(
            nb, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor
        )
        return (ok_a and ok_b, conf_a | conf_b, err_a or err_b)

    if len(paired_comps) <= 1:
        ok_a, conf_a, err_a = router._route_single_net(
            na, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor
        )
        ok_b, conf_b, err_b = router._route_single_net(
            nb, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor
        )
        return (ok_a and ok_b, conf_a | conf_b, err_a or err_b)

    # Partition by axis only when mirror-symmetric; for pure translation all pairs form a single lockstep cluster
    side_groups: List[List[Tuple[TargetComponent, TargetComponent]]] = []
    if transform.kind == "vertical_mirror":
        ax = transform.axis_x_2 / 2.0
        g0 = [(ca, cb) for ca, cb in paired_comps if ca.shapes[0].box.center[0] <= ax]
        g1 = [(ca, cb) for ca, cb in paired_comps if ca.shapes[0].box.center[0] > ax]
        side_groups = [g for g in (g0, g1) if g]
    elif transform.kind == "horizontal_mirror":
        ay = transform.axis_y_2 / 2.0
        g0 = [(ca, cb) for ca, cb in paired_comps if ca.shapes[0].box.center[1] <= ay]
        g1 = [(ca, cb) for ca, cb in paired_comps if ca.shapes[0].box.center[1] > ay]
        side_groups = [g for g in (g0, g1) if g]
    else:
        # Pure translation or central symmetry: keep all matched pairs in one lockstep group
        side_groups = [paired_comps]

    clusters_a: List[Set[Tuple[int, int, int]]] = []
    clusters_b: List[Set[Tuple[int, int, int]]] = []
    wires_a: List[RoutedWire] = []
    vias_a: List[RoutedVia] = []
    wires_b: List[RoutedWire] = []
    vias_b: List[RoutedVia] = []
    conflicts: Set[str] = set()

    for side_group in side_groups:
        cur_a: Set[Tuple[int, int, int]] = set(router._augmented_access_nodes(side_group[0][0]))
        cur_b: Set[Tuple[int, int, int]] = set(router._augmented_access_nodes(side_group[0][1]))
        for ca, cb in side_group[1:]:
            src_a = router._augmented_access_nodes(ca)
            src_b = router._augmented_access_nodes(cb)
            moves_a, conf_step, _err = router._search_two_subset_astar(
                net_name=na,
                source_nodes=src_a,
                target_nodes=cur_a,
                base_width_nm=shared_w,
                allow_soft_conflicts=allow_soft_conflicts,
                present_penalty_factor=present_penalty_factor,
                mirror_net_name=nb,
                pair_transform=transform,
            )
            if moves_a is not None:
                moves_b: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []
                valid = True
                for u, v in moves_a:
                    tu = router.grid.transform_node(*u, transform)
                    tv = router.grid.transform_node(*v, transform)
                    if tu is None or tv is None:
                        valid = False
                        break
                    moves_b.append((tu, tv))
                if valid:
                    wa, va, ta = router._materialize_and_commit_moves(
                        na, moves_a, shared_w, allow_soft_conflicts=allow_soft_conflicts
                    )
                    wb, vb, tb = router._materialize_and_commit_moves(
                        nb, moves_b, shared_w, allow_soft_conflicts=allow_soft_conflicts
                    )
                    wires_a.extend(wa)
                    vias_a.extend(va)
                    wires_b.extend(wb)
                    vias_b.extend(vb)
                    cur_a |= src_a | ta
                    cur_b |= src_b | tb
                    conflicts |= conf_step
                    continue

            # Independent fallback for this pair step with RCSP capacitance matching
            ma_ind, conf_ia, err_ia = router._search_two_subset_astar(
                net_name=na,
                source_nodes=src_a,
                target_nodes=cur_a,
                base_width_nm=shared_w,
                allow_soft_conflicts=allow_soft_conflicts,
                present_penalty_factor=present_penalty_factor,
            )
            if ma_ind is None:
                router._clear_unit((0, na, spec))
                return (False, conflicts, err_ia)
            wa, va, ta = router._materialize_and_commit_moves(
                na, ma_ind, shared_w, allow_soft_conflicts=allow_soft_conflicts
            )
            wires_a.extend(wa)
            vias_a.extend(va)
            cur_a |= src_a | ta
            conflicts |= conf_ia
            router._resync_parasitic_net(na)

            rc_target_ind: Optional[float] = None
            if router.parasitic_field is not None and router.match_mode == "electrical-coupled":
                pa_now = router.parasitic_field.extract_net_parasitics(na).c_total_ff
                pb_now = router.parasitic_field.extract_net_parasitics(nb).c_total_ff
                if pa_now > pb_now:
                    rc_target_ind = pa_now - pb_now

            mb_ind, conf_ib, err_ib = router._search_two_subset_astar(
                net_name=nb,
                source_nodes=src_b,
                target_nodes=cur_b,
                base_width_nm=shared_w,
                allow_soft_conflicts=allow_soft_conflicts,
                present_penalty_factor=present_penalty_factor,
                rc_target_cap_ff=rc_target_ind,
            )
            if mb_ind is None:
                router._clear_unit((0, na, spec))
                return (False, conflicts, err_ib)
            wb, vb, tb = router._materialize_and_commit_moves(
                nb, mb_ind, shared_w, allow_soft_conflicts=allow_soft_conflicts
            )
            wires_b.extend(wb)
            vias_b.extend(vb)
            cur_b |= src_b | tb
            conflicts |= conf_ib

        clusters_a.append(cur_a)
        clusters_b.append(cur_b)

    connected_a = set(clusters_a[0])
    connected_b = set(clusters_b[0])

    # Cross-cluster bridge if split across mirror axis
    if len(clusters_a) == 2 and router.sym_plan.axis is not None:
        bridge_res = router._bridge_cross_axis_symmetric(
            na=na,
            nb=nb,
            axis=router.sym_plan.axis,
            cluster_a0=clusters_a[0],
            cluster_b0=clusters_b[0],
            cluster_a1=clusters_a[1],
            cluster_b1=clusters_b[1],
            shared_w=shared_w,
            allow_soft_conflicts=allow_soft_conflicts,
            present_penalty_factor=present_penalty_factor,
            base_wires_a=wires_a,
            base_vias_a=vias_a,
            base_wires_b=wires_b,
            base_vias_b=vias_b,
        )
        if bridge_res is not None:
            br_wa, br_va, br_wb, br_vb, br_ta, br_tb, br_conf = bridge_res
            wires_a.extend(br_wa)
            vias_a.extend(br_va)
            wires_b.extend(br_wb)
            vias_b.extend(br_vb)
            connected_a |= clusters_a[1] | br_ta
            connected_b |= clusters_b[1] | br_tb
            conflicts |= br_conf
        else:
            for rnet, r_src, r_tgt, rw_l, rv_l in (
                (na, clusters_a[1], connected_a, wires_a, vias_a),
                (nb, clusters_b[1], connected_b, wires_b, vias_b),
            ):
                m_c, c_c, err_c = router._search_two_subset_astar(
                    net_name=rnet,
                    source_nodes=r_src,
                    target_nodes=r_tgt,
                    base_width_nm=shared_w,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                    max_expansions=45000,
                )
                if m_c is None:
                    router._clear_unit((0, na, spec))
                    return (False, conflicts, err_c)
                w_c, v_c, t_c = router._materialize_and_commit_moves(
                    rnet, m_c, shared_w, allow_soft_conflicts=allow_soft_conflicts
                )
                rw_l.extend(w_c)
                rv_l.extend(v_c)
                r_tgt |= r_src | t_c
                conflicts |= c_c

    # Operator 4 (RCSP): Route any unmatched asymmetric pins using partner's capacitance as RCSP target
    for extra_pin_idx in spec.unmatched_pins_a:
        for comp in extract_pin_target_components(
            router.db.pins[extra_pin_idx], router.grid, pin_access_mode=router.pin_access_mode
        ):
            src_u = router._augmented_access_nodes(comp)
            if src_u & connected_a:
                connected_a |= src_u
                continue
            rc_target = None
            if router.parasitic_field is not None and router.match_mode == "electrical-coupled":
                pa_now = router.parasitic_field.extract_net_parasitics(na).c_total_ff
                pb_now = router.parasitic_field.extract_net_parasitics(nb).c_total_ff
                if pb_now > pa_now:
                    rc_target = pb_now - pa_now
            moves_u, conf_u, err_u = router._search_two_subset_astar(
                net_name=na,
                source_nodes=src_u,
                target_nodes=connected_a,
                base_width_nm=shared_w,
                allow_soft_conflicts=allow_soft_conflicts,
                present_penalty_factor=present_penalty_factor,
                rc_target_cap_ff=rc_target,
            )
            if moves_u is None:
                router._clear_unit((0, na, spec))
                return (False, conflicts, err_u)
            wa, va, ta = router._materialize_and_commit_moves(
                na, moves_u, shared_w, allow_soft_conflicts=allow_soft_conflicts
            )
            wires_a.extend(wa)
            vias_a.extend(va)
            connected_a |= src_u | ta
            conflicts |= conf_u

    for extra_pin_idx in spec.unmatched_pins_b:
        for comp in extract_pin_target_components(
            router.db.pins[extra_pin_idx], router.grid, pin_access_mode=router.pin_access_mode
        ):
            src_u = router._augmented_access_nodes(comp)
            if src_u & connected_b:
                connected_b |= src_u
                continue
            rc_target = None
            if router.parasitic_field is not None and router.match_mode == "electrical-coupled":
                pa_now = router.parasitic_field.extract_net_parasitics(na).c_total_ff
                pb_now = router.parasitic_field.extract_net_parasitics(nb).c_total_ff
                if pa_now > pb_now:
                    rc_target = pa_now - pb_now
            moves_u, conf_u, err_u = router._search_two_subset_astar(
                net_name=nb,
                source_nodes=src_u,
                target_nodes=connected_b,
                base_width_nm=shared_w,
                allow_soft_conflicts=allow_soft_conflicts,
                present_penalty_factor=present_penalty_factor,
                rc_target_cap_ff=rc_target,
            )
            if moves_u is None:
                router._clear_unit((0, na, spec))
                return (False, conflicts, err_u)
            wb, vb, tb = router._materialize_and_commit_moves(
                nb, moves_u, shared_w, allow_soft_conflicts=allow_soft_conflicts
            )
            wires_b.extend(wb)
            vias_b.extend(vb)
            connected_b |= src_u | tb
            conflicts |= conf_u

    wires_a = coalesce_wires(wires_a)
    wires_b = coalesce_wires(wires_b)
    vias_a = deduplicate_vias(vias_a, router.rules)
    vias_b = deduplicate_vias(vias_b, router.rules)
    _equalize_pair_via_counts(
        router, na, nb, wires_a, vias_a, wires_b, vias_b, transform, allow_soft_conflicts
    )

    router.db.routed_wires[na] = coalesce_wires(wires_a)
    router.db.routed_vias[na] = deduplicate_vias(vias_a, router.rules)
    router.db.routed_wires[nb] = coalesce_wires(wires_b)
    router.db.routed_vias[nb] = deduplicate_vias(vias_b, router.rules)
    router._resync_drc_net(na)
    router._resync_drc_net(nb)
    router._resync_parasitic_net(na)
    router._resync_parasitic_net(nb)

    if router.match_mode == "electrical-coupled" and (
        na in router.db.forced_shield_nets or nb in router.db.forced_shield_nets
    ):
        router.shield_corridors.extend(
            _collect_shield_corridors(router, router.db.routed_wires[na], router.db.routed_wires[nb], transform)
        )
    return (True, conflicts, None)
