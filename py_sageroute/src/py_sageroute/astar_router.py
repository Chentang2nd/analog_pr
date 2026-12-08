"""Multi-constraint 3D A* detailed router with Self-Guided Symmetry (SAGERoute Alg. 2)
and negotiated-congestion rip-up & reroute."""

from __future__ import annotations

import bisect
import heapq
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .db import Box, DesignRules, HierDB, Net, PairTransform, Pin, RoutedVia, RoutedWire, RouterConfig
from .drc import DrcEngine
from .ds_helpers import make_segment_box
from .grid_graph import Grid3D, TargetComponent, build_grid_3d, extract_pin_target_components
from .matched_router import (
    build_drain_forbidden_m1_zones,
    is_cross_coupled_pair,
    route_cross_coupled_four_column,
    route_transform_matched_pair,
)
from .parasitic_model import GridParasiticField
from .pin_access import PinAccessPlan, solve_cpsat_pin_access
from .steiner import SteinerTree, build_current_weighted_steiner_tree
from .symmetry import SymmetricNetSpec, SymmetryAxis, SymmetryPlan, build_symmetry_plan
from .via_selector import coalesce_wires, deduplicate_vias, select_best_via
from .wire_sizing import WireSizingResult, solve_lp_wire_sizing

# Direction codes for exact planar bend detection
DIR_NONE = 0
DIR_POS_X = 1
DIR_NEG_X = 2
DIR_POS_Y = 3
DIR_NEG_Y = 4
DIR_UP_Z = 5
DIR_DOWN_Z = 6


def _is_planar_bend(prev_dir: int, new_dir: int) -> bool:
    if prev_dir in (DIR_POS_X, DIR_NEG_X) and new_dir in (DIR_POS_Y, DIR_NEG_Y):
        return True
    if prev_dir in (DIR_POS_Y, DIR_NEG_Y) and new_dir in (DIR_POS_X, DIR_NEG_X):
        return True
    return False


@dataclass
class NetRouteRecord:
    """Per-net routing outcome and metrics."""

    net_name: str
    routed: bool
    num_logical_pins: int
    num_target_components: int
    connected_components: int
    wire_count: int = 0
    via_count: int = 0
    wirelength_nm: int = 0
    sized_width_nm: int = 0
    symmetric_partner: Optional[str] = None
    symmetry_ratio: float = 0.0
    failure_reason: Optional[str] = None
    weight_c: float = 1.0
    weight_r: float = 1.0
    is_aggressor: bool = False


@dataclass
class RoutingRunSummary:
    """Complete summary of a full-circuit routing run."""

    rule_mode: str
    iterations_used: int
    multi_pin_nets_total: int
    multi_pin_nets_routed: int
    single_pin_ports_labeled: int
    total_wires: int
    total_vias: int
    total_wirelength_nm: int
    net_records: Dict[str, NetRouteRecord] = field(default_factory=dict)


class DetailedRouter:
    """SAGERoute 1.0/2.0 3D detailed router over `HierDB`."""

    def __init__(
        self,
        db: HierDB,
        *,
        pin_access_mode: str = "all_shapes",
        steiner_k: int = 2,
        match_mode: str = "electrical-coupled",
    ) -> None:
        self.db = db
        self.rules: DesignRules = db.rules
        self.config: RouterConfig = db.config
        self.pin_access_mode = pin_access_mode
        self.steiner_k = steiner_k
        self.match_mode = match_mode

        self.sym_plan: SymmetryPlan = build_symmetry_plan(db)
        # Build OARSMT Steiner trees & LP wire sizing first so Steiner points augment Grid3D
        self.steiner_trees: Dict[str, SteinerTree] = {}
        self.wire_sizing: Dict[str, WireSizingResult] = {}
        extra_steiner_pts: List[Tuple[int, int]] = []
        for net in db.nets.values():
            self._prepare_net_sizing(net)
            if net.name in self.steiner_trees:
                extra_steiner_pts.extend(self.steiner_trees[net.name].steiner_points())

        self.grid: Grid3D = build_grid_3d(
            db,
            axis=self.sym_plan.axis,
            extra_points=extra_steiner_pts,
            pair_transforms=self.sym_plan.pair_transforms,
        )
        self.drc = DrcEngine(self.rules, self.config)
        self.drc.load_static_db(db)
        self.pin_access_plan: PinAccessPlan = solve_cpsat_pin_access(
            db,
            self.grid,
            self.drc,
            axis=self.sym_plan.axis,
            pin_access_mode=self.pin_access_mode,
            pair_transforms=self.sym_plan.pair_transforms,
        )
        self._static_pin_shape_roots: Dict[Tuple[str, Box], int] = self._compute_static_shape_roots()

        # Unified 2.5D parasitic field & D-G anti-short protection (active in `electrical-coupled` mode)
        self.parasitic_field: Optional[GridParasiticField] = (
            GridParasiticField(db) if self.match_mode == "electrical-coupled" else None
        )
        self._drain_forbidden_m1_zones: Dict[str, List[Box]] = build_drain_forbidden_m1_zones(db)
        self.shield_corridors: List[Tuple[str, Box]] = []

        # Negotiated congestion & coupling-overflow history maps on 3D grid nodes `(ix, iy, iz)`
        self.history_map: Dict[Tuple[int, int, int], float] = {}
        self.coup_hist: Dict[Tuple[int, int, int], float] = {}

    def _commit_net_wire(self, net_name: str, rw: RoutedWire) -> None:
        self.drc.commit_wire(net_name, rw.layer_name, rw.box)
        if self.parasitic_field is not None:
            self.parasitic_field.commit_wire(net_name, rw.layer_name, rw.box)

    def _commit_net_via(self, net_name: str, rvia: RoutedVia) -> None:
        self.drc.commit_via(
            net_name,
            rvia.via_name,
            rvia.cut_box,
            rvia.lower_metal,
            rvia.lower_pad,
            rvia.upper_metal,
            rvia.upper_pad,
        )
        if self.parasitic_field is not None:
            self.parasitic_field.commit_via(
                net_name,
                rvia.via_name,
                rvia.cut_box,
                rvia.lower_metal,
                rvia.lower_pad,
                rvia.upper_metal,
                rvia.upper_pad,
            )

    def _resync_parasitic_net(self, net_name: str) -> None:
        if self.parasitic_field is None:
            return
        self.parasitic_field.clear_net(net_name)
        for rw in self.db.routed_wires.get(net_name, ()):
            self.parasitic_field.commit_wire(net_name, rw.layer_name, rw.box)
        for rv in self.db.routed_vias.get(net_name, ()):
            self.parasitic_field.commit_via(
                net_name,
                rv.via_name,
                rv.cut_box,
                rv.lower_metal,
                rv.lower_pad,
                rv.upper_metal,
                rv.upper_pad,
            )

    def _resync_drc_net(self, net_name: str) -> None:
        """Resync DrcEngine with coalesced wires and deduplicated vias so PRL checks see true run lengths."""
        self.drc.clear_net(net_name)
        for rw in self.db.routed_wires.get(net_name, ()):
            self.drc.commit_wire(net_name, rw.layer_name, rw.box)
        for rv in self.db.routed_vias.get(net_name, ()):
            self.drc.commit_via(
                net_name,
                rv.via_name,
                rv.cut_box,
                rv.lower_metal,
                rv.lower_pad,
                rv.upper_metal,
                rv.upper_pad,
            )

    def _layer_wire_width(self, net_name: str, iz: int, base_width_nm: int) -> int:
        lname = self.grid.layers[iz]
        min_w = self.rules.min_width_nm.get(lname, 100)
        if self.rules.rule_mode == "panda-compat":
            return max(base_width_nm, self.config.wire_width)
        # In pdk-accurate mode, M1 local pin-escape tracks stay compact (90 nm) so 175-nm MOSFET fingers never short,
        # and M2 power/ground pin-escape branches cap at 140 nm so 265-nm-pitch fingers clear adjacent VIA1 pads (70+55+100=225<=265).
        if lname == "M1":
            return min_w
        if lname == "M2" and net_name in self.db.widen_nets:
            return max(min_w, min(base_width_nm, 140))
        return max(min_w, base_width_nm)

    def _is_in_sensitive_keepout(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        iz: int,
        net_name: str = "",
        partner_net: Optional[str] = None,
    ) -> bool:
        if not self.db.sensitive_boxes:
            return False
        # Sensitive keepout restricts unrelated third-party/aggressor routing over active differential pairs (M2/M3)
        # while allowing nets connected to pins inside that sensitive box (and their symmetric partner).
        lname = self.grid.layers[iz]
        if lname not in ("M2", "M3"):
            return False
        seg = Box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        for idx, sb in enumerate(self.db.sensitive_boxes):
            if sb.intersects(seg, proper=True):
                if idx < len(self.db.sensitive_box_allowed_nets):
                    allowed = self.db.sensitive_box_allowed_nets[idx]
                    if net_name in allowed or (partner_net is not None and partner_net in allowed):
                        continue
                return True
        return False

    def _is_drain_dg_forbidden(self, net_name: str, lname: str, seg_box: Box) -> bool:
        if lname != "M1":
            return False
        zones = self._drain_forbidden_m1_zones.get(net_name)
        if not zones:
            return False
        return any(z.intersects(seg_box, proper=True) for z in zones)

    def _heuristic(
        self,
        ix: int,
        iy: int,
        iz: int,
        target_bboxes: Sequence[Tuple[int, int, int, int, int]],
        net_name: Optional[str] = None,
    ) -> float:
        """Strictly admissible net-weighted 3D Manhattan + minimum via heuristic."""
        x = self.grid.xs[ix]
        y = self.grid.ys[iy]
        best = float("inf")
        has_plan = self.pin_access_plan.num_assigned > 0
        if self.parasitic_field is not None:
            ch = self.parasitic_field.min_planar_cost_per_nm(net_name)
            cvia = self.parasitic_field.min_via_cost(has_cpsat_plan=has_plan, net_name=net_name)
        else:
            ch = min(self.config.cost_h, self.config.cost_v)
            min_via_step = max(100.0, self.config.cost_via - 120.0) if has_plan else self.config.cost_via
            cvia = min(self.config.cost_via * 0.8, min_via_step)
        for tx0, ty0, tx1, ty1, tiz in target_bboxes:
            dx = 0 if tx0 <= x <= tx1 else min(abs(x - tx0), abs(x - tx1))
            dy = 0 if ty0 <= y <= ty1 else min(abs(y - ty0), abs(y - ty1))
            dz = abs(iz - tiz)
            val = ch * (dx + dy) + cvia * dz
            if val < best:
                best = val
        return best if best < float("inf") else 0.0

    def _target_node_bboxes(
        self, target_nodes: Set[Tuple[int, int, int]]
    ) -> List[Tuple[int, int, int, int, int]]:
        """Partition target nodes per layer into complete bounding boxes covering 100% of targets."""
        by_z: Dict[int, List[Tuple[int, int]]] = {}
        for ix, iy, iz in target_nodes:
            by_z.setdefault(iz, []).append((self.grid.xs[ix], self.grid.ys[iy]))
        out: List[Tuple[int, int, int, int, int]] = []
        for iz, pts in by_z.items():
            if len(pts) <= 6:
                for px, py in pts:
                    out.append((px, py, px, py, iz))
            else:
                # 2x2 spatial bucket partition guarantees every target point lies inside at least one box
                xmin = min(p[0] for p in pts)
                xmax = max(p[0] for p in pts)
                ymin = min(p[1] for p in pts)
                ymax = max(p[1] for p in pts)
                mx = (xmin + xmax) // 2
                my = (ymin + ymax) // 2
                buckets: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
                for px, py in pts:
                    buckets.setdefault((0 if px <= mx else 1, 0 if py <= my else 1), []).append((px, py))
                for bpts in buckets.values():
                    out.append((
                        min(p[0] for p in bpts),
                        min(p[1] for p in bpts),
                        max(p[0] for p in bpts),
                        max(p[1] for p in bpts),
                        iz,
                    ))
        return out

    def _reconstruct_moves(
        self,
        end_state: Tuple[int, ...],
        came_from: Dict[Tuple[int, ...], Tuple[int, ...]],
    ) -> List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]:
        moves: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []
        cur = end_state
        while cur in came_from:
            prev = came_from[cur]
            if cur[0] >= 0 and prev[0] >= 0:
                u = (prev[0], prev[1], prev[2])
                v = (cur[0], cur[1], cur[2])
                if u != v:
                    moves.append((u, v))
            cur = prev
        moves.reverse()
        return moves

    def _search_two_subset_astar(
        self,
        *,
        net_name: str,
        source_nodes: Set[Tuple[int, int, int]],
        target_nodes: Set[Tuple[int, int, int]],
        base_width_nm: int,
        allow_soft_conflicts: bool = False,
        present_penalty_factor: float = 1.5,
        mirror_net_name: Optional[str] = None,
        mirror_axis: Optional[SymmetryAxis] = None,
        pair_transform: Optional[PairTransform] = None,
        max_expansions: int = 180000,
        rc_target_cap_ff: Optional[float] = None,
        rc_cap_tol_ff: float = 0.08,
        rc_penalty_mu: float = 300.0,
        rc_bucket_ff: float = 0.08,
    ) -> Tuple[Optional[List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]], Set[str], Optional[str]]:
        """Run 3D direction-aware (+ optional RCSP capacitance-bucketed) A* from `source_nodes` to `target_nodes`.

        When `mirror_net_name` and (`pair_transform` or `mirror_axis`) are supplied,
        simultaneously verifies transformed DRC legality for `mirror_net_name` AND checks
        mutual spacing between `net_name` and `mirror_net_name`.
        """
        if not source_nodes or not target_nodes:
            return (None, set(), "empty_terminals")

        overlap = source_nodes & target_nodes
        if overlap:
            return ([], set(), None)

        eff_xform = pair_transform if pair_transform is not None else (mirror_axis.to_transform() if mirror_axis is not None else None)
        use_rcsp = (rc_target_cap_ff is not None) and (self.parasitic_field is not None)

        target_bboxes = self._target_node_bboxes(target_nodes)
        # Heap entries: (f, g, c_accum_ff, ix, iy, iz, prev_dir, c_bucket)
        pq: List[Tuple[float, float, float, int, int, int, int, int]] = []
        g_best: Dict[Tuple[int, ...], float] = {}
        came_from: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
        edge_conflicts_cache: Dict[Tuple[int, int, int, int, int, int], Tuple[bool, Set[str], float, float]] = {}

        for six, siy, siz in source_nodes:
            st: Tuple[int, ...] = (six, siy, siz, DIR_NONE, 0) if use_rcsp else (six, siy, siz, DIR_NONE)
            h0 = self._heuristic(six, siy, siz, target_bboxes, net_name=net_name)
            if h0 <= self.config.cost_max:
                g_best[st] = 0.0
                heapq.heappush(pq, (h0, 0.0, 0.0, six, siy, siz, DIR_NONE, 0))

        max_exceeded_cost: Optional[float] = None
        expansions = 0
        best_rc_goal: Optional[Tuple[float, Tuple[int, ...]]] = None
        effective_max_exp = min(max_expansions, 30000) if use_rcsp else max_expansions

        nx, ny, nz = self.grid.nx, self.grid.ny, self.grid.nz
        xs, ys, layers = self.grid.xs, self.grid.ys, self.grid.layers

        while pq and expansions < effective_max_exp:
            f_cur, g_cur, c_cur, ix, iy, iz, prev_dir, cb_cur = heapq.heappop(pq)
            if ix == -1:
                # Virtual RCSP goal sentinel popped: guaranteed global minimum including terminal cap hinge
                moves = self._reconstruct_moves((-1, -1, -1, -1, cb_cur), came_from)
                all_conf: Set[str] = set()
                for (ux, uy, uz), (vx, vy, vz) in moves:
                    ek = (ux, uy, uz, vx, vy, vz)
                    if ek in edge_conflicts_cache:
                        all_conf |= edge_conflicts_cache[ek][1]
                return (moves, all_conf, None)

            st = (ix, iy, iz, prev_dir, cb_cur) if use_rcsp else (ix, iy, iz, prev_dir)
            if g_cur > g_best.get(st, float("inf")) + 1e-6:
                continue

            if (ix, iy, iz) in target_nodes:
                if not use_rcsp:
                    moves = self._reconstruct_moves(st, came_from)
                    all_conf = set()
                    for (ux, uy, uz), (vx, vy, vz) in moves:
                        ek = (ux, uy, uz, vx, vy, vz)
                        if ek in edge_conflicts_cache:
                            all_conf |= edge_conflicts_cache[ek][1]
                    return (moves, all_conf, None)
                assert rc_target_cap_ff is not None
                excess = max(0.0, abs(c_cur - rc_target_cap_ff) - rc_cap_tol_ff)
                goal_cost = g_cur + rc_penalty_mu * excess
                goal_key = (-1, -1, -1, -1, cb_cur)
                if best_rc_goal is None or goal_cost < best_rc_goal[0]:
                    best_rc_goal = (goal_cost, goal_key)
                if goal_cost + 1e-6 < g_best.get(goal_key, float("inf")):
                    g_best[goal_key] = goal_cost
                    came_from[goal_key] = st
                    heapq.heappush(pq, (goal_cost, goal_cost, c_cur, -1, -1, -1, -1, cb_cur))
                if expansions >= 12000 and best_rc_goal is not None:
                    break
                continue

            expansions += 1
            x0, y0 = xs[ix], ys[iy]
            lname = layers[iz]
            w_nm = self._layer_wire_width(net_name, iz, base_width_nm)
            pref = self.grid.preferred_dir.get(iz, "H")

            neighbors: List[Tuple[int, int, int, int]] = []
            if ix + 1 < nx:
                neighbors.append((ix + 1, iy, iz, DIR_POS_X))
            if ix - 1 >= 0:
                neighbors.append((ix - 1, iy, iz, DIR_NEG_X))
            if iy + 1 < ny:
                neighbors.append((ix, iy + 1, iz, DIR_POS_Y))
            if iy - 1 >= 0:
                neighbors.append((ix, iy - 1, iz, DIR_NEG_Y))
            if iz + 1 < nz:
                neighbors.append((ix, iy, iz + 1, DIR_UP_Z))
            if iz - 1 >= 0:
                neighbors.append((ix, iy, iz - 1, DIR_DOWN_Z))

            for nix, niy, niz, ndir in neighbors:
                ek = (ix, iy, iz, nix, niy, niz)
                cached = edge_conflicts_cache.get(ek)
                if cached is None:
                    if niz == iz:
                        x1, y1 = xs[nix], ys[niy]
                        if self._is_in_sensitive_keepout(x0, y0, x1, y1, iz, net_name=net_name, partner_net=mirror_net_name):
                            edge_conflicts_cache[ek] = (False, set(), 0.0, 0.0)
                            continue
                        seg_box = make_segment_box(x0, y0, x1, y1, w_nm)
                        if self._is_drain_dg_forbidden(net_name, lname, seg_box):
                            edge_conflicts_cache[ek] = (False, set(), 0.0, 0.0)
                            continue
                        ok_a, conf_a, _ = self.drc.check_metal_box(
                            net_name, lname, seg_box, allow_soft_routed_conflicts=allow_soft_conflicts
                        )
                        if not ok_a:
                            edge_conflicts_cache[ek] = (False, set(), 0.0, 0.0)
                            continue

                        conf_total = set(conf_a)
                        if mirror_net_name is not None and eff_xform is not None:
                            seg_b = eff_xform.apply_box(seg_box)
                            if self._is_drain_dg_forbidden(mirror_net_name, lname, seg_b):
                                edge_conflicts_cache[ek] = (False, set(), 0.0, 0.0)
                                continue
                            if mirror_net_name != net_name:
                                _, req_sp = self.drc.required_metal_spacing(lname, seg_box, seg_b)
                                if seg_box.intersects(seg_b, proper=False) or seg_box.euclidean_distance(seg_b) < float(req_sp) - 1e-6:
                                    edge_conflicts_cache[ek] = (False, set(), 0.0, 0.0)
                                    continue
                            ok_b, conf_b, _ = self.drc.check_metal_box(
                                mirror_net_name, lname, seg_b, allow_soft_routed_conflicts=allow_soft_conflicts
                            )
                            if not ok_b:
                                edge_conflicts_cache[ek] = (False, set(), 0.0, 0.0)
                                continue
                            conf_total |= conf_b

                        dist = abs(x1 - x0) + abs(y1 - y0)
                        dir_cost = self.config.cost_h if ndir in (DIR_POS_X, DIR_NEG_X) else self.config.cost_v
                        layer_mult = 1.0
                        if self.rules.rule_mode == "pdk-accurate":
                            if lname == "M1":
                                layer_mult = 3.5
                            elif (pref == "H" and ndir in (DIR_POS_Y, DIR_NEG_Y)) or (
                                pref == "V" and ndir in (DIR_POS_X, DIR_NEG_X)
                            ):
                                layer_mult = 1.15
                        if self.parasitic_field is not None:
                            bd = self.parasitic_field.evaluate_planar_step(
                                net_name=net_name,
                                layer_name=lname,
                                seg_box=seg_box,
                                length_nm=dist,
                                width_nm=w_nm,
                                dir_cost=dir_cost,
                                layer_mult=layer_mult,
                            )
                            step_cost = bd.total_cost
                            step_cap = bd.c_gnd_ff + bd.c_couple_ff
                        else:
                            step_cost = dir_cost * dist * layer_mult
                            step_cap = 0.0
                    else:
                        low_z = min(iz, niz)
                        via_name = f"VIA{low_z + 1}"
                        if via_name not in self.rules.via_rules:
                            edge_conflicts_cache[ek] = (False, set(), 0.0, 0.0)
                            continue
                        vrule_cur = self.rules.via_rules[via_name]
                        too_close_ancestor_via = False
                        anc = st
                        for _ in range(8):
                            prev_anc = came_from.get(anc)
                            if prev_anc is None or prev_anc[0] < 0:
                                break
                            if prev_anc[2] != anc[2] and min(prev_anc[2], anc[2]) == low_z:
                                ax_p, ay_p = xs[prev_anc[0]], ys[prev_anc[1]]
                                gap_x = max(0, abs(x0 - ax_p) - vrule_cur.cut_w)
                                gap_y = max(0, abs(y0 - ay_p) - vrule_cur.cut_h)
                                if (gap_x * gap_x + gap_y * gap_y) < (vrule_cur.cut_spacing * vrule_cur.cut_spacing):
                                    too_close_ancestor_via = True
                                    break
                            anc = prev_anc
                        if too_close_ancestor_via:
                            continue

                        via_a, conf_a = self._select_via_for_node(
                            net_name=net_name,
                            via_name=via_name,
                            cx=x0,
                            cy=y0,
                            allow_soft_conflicts=allow_soft_conflicts,
                        )
                        if via_a is None:
                            edge_conflicts_cache[ek] = (False, set(), 0.0, 0.0)
                            continue

                        conf_total = set(conf_a)
                        if mirror_net_name is not None and eff_xform is not None:
                            mx, my = eff_xform.apply_point(x0, y0)
                            via_b, conf_b = self._select_via_for_node(
                                net_name=mirror_net_name,
                                via_name=via_name,
                                cx=mx,
                                cy=my,
                                allow_soft_conflicts=allow_soft_conflicts,
                            )
                            if via_b is None:
                                edge_conflicts_cache[ek] = (False, set(), 0.0, 0.0)
                                continue
                            vrule = self.rules.via_rules[via_name]
                            if via_a.cut_box != via_b.cut_box and via_a.cut_box.euclidean_distance(via_b.cut_box) < float(vrule.cut_spacing) - 1e-6:
                                edge_conflicts_cache[ek] = (False, set(), 0.0, 0.0)
                                continue
                            if mirror_net_name != net_name:
                                _, sp_low = self.drc.required_metal_spacing(via_a.lower_metal, via_a.lower_pad, via_b.lower_pad)
                                if via_a.lower_pad.euclidean_distance(via_b.lower_pad) < float(sp_low) - 1e-6:
                                    edge_conflicts_cache[ek] = (False, set(), 0.0, 0.0)
                                    continue
                                _, sp_up = self.drc.required_metal_spacing(via_a.upper_metal, via_a.upper_pad, via_b.upper_pad)
                                if via_a.upper_pad.euclidean_distance(via_b.upper_pad) < float(sp_up) - 1e-6:
                                    edge_conflicts_cache[ek] = (False, set(), 0.0, 0.0)
                                    continue
                            conf_total |= conf_b

                        base_via_cost = self.config.cost_via
                        if via_name == "VIA1" and self.pin_access_plan.num_assigned > 0:
                            planned = self.pin_access_plan.preferred_via_by_coord.get((net_name, x0, y0))
                            if planned is not None:
                                base_via_cost = max(100.0, base_via_cost - 120.0)
                            else:
                                for (_pk, pv) in self.pin_access_plan.assigned_via_by_comp.items():
                                    if pv.net_name != net_name and pv.upper_pad.intersects(via_a.upper_pad, proper=False):
                                        base_via_cost += 160.0
                                        break
                        if self.parasitic_field is not None:
                            bd_v = self.parasitic_field.evaluate_via_step(via_name, base_via_cost, net_name=net_name)
                            step_cost = bd_v.total_cost
                            step_cap = bd_v.c_gnd_ff
                        else:
                            step_cost = base_via_cost
                            step_cap = 0.0

                    hist_pen = self.history_map.get((nix, niy, niz), 0.0) * self.config.history_cost
                    coup_pen = self.coup_hist.get((nix, niy, niz), 0.0) * (self.config.history_cost * 0.5)
                    soft_pen = (
                        len(conf_total) * (self.config.cost_obs + present_penalty_factor * self.config.history_cost)
                        if conf_total
                        else 0.0
                    )
                    cached = (True, conf_total, step_cost + hist_pen + coup_pen + soft_pen, step_cap)
                    edge_conflicts_cache[ek] = cached

                legal, _conf_set, base_edge_cost, step_cap = cached
                if not legal:
                    continue

                # Check coalesced collinear run PRL spacing when extending straight along prev_dir
                if niz == iz and ndir == prev_dir and self.rules.rule_mode == "pdk-accurate":
                    sx_run, sy_run = xs[nix], ys[niy]
                    ex_run, ey_run = x0, y0
                    anc = st
                    for _ in range(16):
                        prev_anc = came_from.get(anc)
                        if prev_anc is None or prev_anc[0] < 0 or prev_anc[2] != iz:
                            break
                        if anc[3] != ndir:
                            break
                        ex_run, ey_run = xs[prev_anc[0]], ys[prev_anc[1]]
                        anc = prev_anc
                    w_run = self._layer_wire_width(net_name, iz, base_width_nm)
                    run_box = make_segment_box(ex_run, ey_run, sx_run, sy_run, w_run)
                    ok_run, conf_run, _ = self.drc.check_metal_box(
                        net_name, lname, run_box, allow_soft_routed_conflicts=allow_soft_conflicts
                    )
                    if not ok_run:
                        continue
                    if mirror_net_name is not None and eff_xform is not None:
                        run_b = eff_xform.apply_box(run_box)
                        if mirror_net_name != net_name:
                            _, req_sp_run = self.drc.required_metal_spacing(lname, run_box, run_b)
                            if run_box.intersects(run_b, proper=False) or run_box.euclidean_distance(run_b) < float(req_sp_run) - 1e-6:
                                continue
                        ok_run_b, conf_run_b, _ = self.drc.check_metal_box(
                            mirror_net_name, lname, run_b, allow_soft_routed_conflicts=allow_soft_conflicts
                        )
                        if not ok_run_b:
                            continue
                        conf_run |= conf_run_b
                    extra_conf = conf_run - _conf_set
                    if extra_conf:
                        base_edge_cost += len(extra_conf) * (
                            self.config.cost_obs + present_penalty_factor * self.config.history_cost
                        )

                bend_pen = self.config.cost_bend if _is_planar_bend(prev_dir, ndir) else 0.0
                ng = g_cur + base_edge_cost + bend_pen
                nh = self._heuristic(nix, niy, niz, target_bboxes, net_name=net_name)
                nf = ng + nh
                if nf > self.config.cost_max:
                    if max_exceeded_cost is None or nf < max_exceeded_cost:
                        max_exceeded_cost = nf
                    continue

                nc = c_cur + step_cap
                ncb = min(16, int(round(nc / rc_bucket_ff))) if use_rcsp else 0
                nst: Tuple[int, ...] = (nix, niy, niz, ndir, ncb) if use_rcsp else (nix, niy, niz, ndir)
                if ng + 1e-6 < g_best.get(nst, float("inf")):
                    g_best[nst] = ng
                    came_from[nst] = st
                    heapq.heappush(pq, (nf, ng, nc, nix, niy, niz, ndir, ncb))

        if best_rc_goal is not None:
            moves = self._reconstruct_moves(best_rc_goal[1], came_from)
            all_conf = set()
            for (ux, uy, uz), (vx, vy, vz) in moves:
                ek = (ux, uy, uz, vx, vy, vz)
                if ek in edge_conflicts_cache:
                    all_conf |= edge_conflicts_cache[ek][1]
            return (moves, all_conf, None)
        if max_exceeded_cost is not None:
            return (None, set(), f"Cost Too much!!! {int(round(max_exceeded_cost))}")
        return (None, set(), "no_drc_legal_path")

    def _select_via_for_node(
        self,
        *,
        net_name: str,
        via_name: str,
        cx: int,
        cy: int,
        allow_soft_conflicts: bool,
    ) -> Tuple[Optional[RoutedVia], Set[str]]:
        """Prefer pre-solved CP-SAT `VIA1` geometry when DRC-clean, else fall back to `select_best_via`."""
        if via_name == "VIA1":
            planned = self.pin_access_plan.preferred_via_by_coord.get((net_name, cx, cy))
            if planned is not None:
                vrule = self.rules.via_rules.get(via_name)
                if vrule is not None:
                    ok_c, cc, _ = self.drc.check_via_cut(
                        net_name, vrule, planned.cut_box, allow_soft_routed_conflicts=allow_soft_conflicts
                    )
                    ok_l, cl, _ = self.drc.check_metal_box(
                        net_name, planned.lower_metal, planned.lower_pad, allow_soft_routed_conflicts=allow_soft_conflicts
                    )
                    ok_u, cu, _ = self.drc.check_metal_box(
                        net_name, planned.upper_metal, planned.upper_pad, allow_soft_routed_conflicts=allow_soft_conflicts
                    )
                    if ok_c and ok_l and ok_u:
                        return planned, (cc | cl | cu)
        return select_best_via(
            net_name=net_name,
            via_name=via_name,
            cx=cx,
            cy=cy,
            rules=self.rules,
            drc=self.drc,
            allow_soft_routed_conflicts=allow_soft_conflicts,
        )

    def _materialize_and_commit_moves(
        self,
        net_name: str,
        moves: Sequence[Tuple[Tuple[int, int, int], Tuple[int, int, int]]],
        base_width_nm: int,
        allow_soft_conflicts: bool = False,
    ) -> Tuple[List[RoutedWire], List[RoutedVia], Set[Tuple[int, int, int]]]:
        """Convert grid moves into physical `RoutedWire` and `RoutedVia` primitives and commit to DRC."""
        wires: List[RoutedWire] = []
        vias: List[RoutedVia] = []
        tree_nodes: Set[Tuple[int, int, int]] = set()

        for (ux, uy, uz), (vx, vy, vz) in moves:
            tree_nodes.add((ux, uy, uz))
            tree_nodes.add((vx, vy, vz))
            x0, y0 = self.grid.xs[ux], self.grid.ys[uy]
            x1, y1 = self.grid.xs[vx], self.grid.ys[vy]
            if uz == vz:
                lname = self.grid.layers[uz]
                glayer = self.rules.layer_map[lname]
                dt = self.rules.metal_datatype(lname)
                w_nm = self._layer_wire_width(net_name, uz, base_width_nm)
                sbox = make_segment_box(x0, y0, x1, y1, w_nm)
                rw = RoutedWire(
                    net_name=net_name,
                    layer_name=lname,
                    gds_layer=glayer,
                    datatype=dt,
                    box=sbox,
                )
                wires.append(rw)
                self._commit_net_wire(net_name, rw)
            else:
                low_z = min(uz, vz)
                via_name = f"VIA{low_z + 1}"
                rvia, _ = self._select_via_for_node(
                    net_name=net_name,
                    via_name=via_name,
                    cx=x0,
                    cy=y0,
                    allow_soft_conflicts=allow_soft_conflicts,
                )
                if rvia is not None:
                    vias.append(rvia)
                    self._commit_net_via(net_name, rvia)
        return (wires, vias, tree_nodes)

    def _prepare_net_sizing(self, net: Net) -> int:
        pins = self.db.net_pins(net.name)
        stree = build_current_weighted_steiner_tree(
            net.name,
            pins,
            rules=self.rules,
            k=self.steiner_k,
            obstacles=self.db.sensitive_boxes,
        )
        self.steiner_trees[net.name] = stree
        ws = solve_lp_wire_sizing(
            net,
            stree,
            self.rules,
            self.config,
            elec=self.db.elec,
            reference_layer="M2",
        )
        self.wire_sizing[net.name] = ws
        w_nm = ws.default_width_nm
        if net.name in self.db.widen_nets:
            w_nm = max(w_nm, self.config.power_wire_width)
        self.db.net_width_by_name[net.name] = w_nm
        return w_nm

    def _branch_width_for_pin(self, net_name: str, pin_idx: int, fallback_w: int) -> int:
        ws = self.wire_sizing.get(net_name)
        stree = self.steiner_trees.get(net_name)
        if ws is None or stree is None or not ws.edge_widths_nm:
            return fallback_w
        paths = stree.root_to_pin_paths()
        epath = paths.get(pin_idx)
        if not epath:
            return fallback_w
        w_branch = ws.edge_widths_nm.get(epath[-1], fallback_w)
        if net_name in self.db.widen_nets:
            w_branch = max(w_branch, self.config.power_wire_width)
        return w_branch

    def _compute_static_shape_roots(self) -> Dict[Tuple[str, Box], int]:
        """Extract 3D static physical connectivity roots over `base_polygons + post_place_polygons`."""
        shapes: List[Tuple[str, Box]] = []
        by_layer: Dict[str, List[int]] = {}
        seen_layer_box: Set[Tuple[str, Box]] = set()
        valid_layers = set(self.rules.routing_metals) | set(self.rules.routing_vias)

        for poly in self.db.base_polygons + self.db.post_place_polygons:
            lname = self.rules.gds_to_layer.get(poly.layer)
            if lname in valid_layers:
                b = Box(*poly.bbox)
                if (lname, b) not in seen_layer_box:
                    seen_layer_box.add((lname, b))
                    idx = len(shapes)
                    shapes.append((lname, b))
                    by_layer.setdefault(lname, []).append(idx)

        for pin in self.db.pins.values():
            for sh in pin.shapes:
                if sh.layer_name in valid_layers and (sh.layer_name, sh.box) not in seen_layer_box:
                    seen_layer_box.add((sh.layer_name, sh.box))
                    idx = len(shapes)
                    shapes.append((sh.layer_name, sh.box))
                    by_layer.setdefault(sh.layer_name, []).append(idx)

        if not shapes:
            return {}

        parent = list(range(len(shapes)))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[ra] = rb

        bucket_nm = 1000
        metal_grids: Dict[str, Dict[Tuple[int, int], List[int]]] = {}
        for mname in self.rules.routing_metals:
            mg: Dict[Tuple[int, int], List[int]] = {}
            for sidx in by_layer.get(mname, []):
                b = shapes[sidx][1]
                for cx in range(b.xmin // bucket_nm, b.xmax // bucket_nm + 1):
                    for cy in range(b.ymin // bucket_nm, b.ymax // bucket_nm + 1):
                        for oidx in mg.get((cx, cy), ()):
                            if shapes[oidx][1].intersects(b, proper=False):
                                _union(sidx, oidx)
                        mg.setdefault((cx, cy), []).append(sidx)
            metal_grids[mname] = mg

        for vname, vrule in self.rules.via_rules.items():
            low_grid = metal_grids.get(vrule.lower_metal, {})
            up_grid = metal_grids.get(vrule.upper_metal, {})
            for vidx in by_layer.get(vname, []):
                vbox = shapes[vidx][1]
                for tgrid in (low_grid, up_grid):
                    for cx in range(vbox.xmin // bucket_nm, vbox.xmax // bucket_nm + 1):
                        for cy in range(vbox.ymin // bucket_nm, vbox.ymax // bucket_nm + 1):
                            for midx in tgrid.get((cx, cy), ()):
                                if shapes[midx][1].intersects(vbox, proper=False):
                                    _union(vidx, midx)

        out: Dict[Tuple[str, Box], int] = {}
        for idx, key in enumerate(shapes):
            out[key] = _find(idx)
        return out

    def _merge_static_components(self, comps: Sequence[TargetComponent]) -> List[TargetComponent]:
        """Coalesce `TargetComponent`s already physically connected via static 3D metal/via shapes."""
        if len(comps) <= 1 or not self._static_pin_shape_roots:
            return list(comps)

        groups: Dict[int, List[TargetComponent]] = {}
        unmapped: List[TargetComponent] = []
        for idx, c in enumerate(comps):
            roots: Set[int] = set()
            for sh in c.shapes:
                r = self._static_pin_shape_roots.get((sh.layer_name, sh.box))
                if r is None:
                    # Fallback to intersecting check if pin shape differs slightly from polygon box
                    for (kl, kb), kr in self._static_pin_shape_roots.items():
                        if kl == sh.layer_name and (kb.contains_box(sh.box) or kb.intersects(sh.box, proper=True)):
                            r = kr
                            break
                if r is not None:
                    roots.add(r)
            if len(roots) == 1:
                groups.setdefault(next(iter(roots)), []).append(c)
            elif len(roots) > 1:
                groups.setdefault(min(roots), []).append(c)
            else:
                unmapped.append(c)

        merged: List[TargetComponent] = list(unmapped)
        for _root_id, glist in groups.items():
            if len(glist) == 1:
                merged.append(glist[0])
                continue
            # Prefer non-IO / non-guard-ring representative first, else smallest pin_idx
            glist_sorted = sorted(
                glist,
                key=lambda item: (
                    2 if self.db.pins[item.pin_idx].is_io else (1 if self.db.pins[item.pin_idx].is_guard_ring else 0),
                    item.pin_idx,
                    item.comp_id,
                ),
            )
            rep = glist_sorted[0]
            all_shapes: List[PinShape] = []
            all_nodes: Set[Tuple[int, int, int]] = set()
            seen_sh: Set[Tuple[str, Box]] = set()
            for c in glist_sorted:
                for sh in c.shapes:
                    if (sh.layer_name, sh.box) not in seen_sh:
                        seen_sh.add((sh.layer_name, sh.box))
                        all_shapes.append(sh)
                all_nodes |= set(self._augmented_access_nodes(c))
            merged.append(
                TargetComponent(
                    comp_id=rep.comp_id,
                    pin_idx=rep.pin_idx,
                    net_name=rep.net_name,
                    shapes=tuple(all_shapes),
                    access_nodes=tuple(sorted(all_nodes)),
                )
            )
        return merged

    def _augmented_access_nodes(self, comp: TargetComponent) -> Set[Tuple[int, int, int]]:
        nodes = set(comp.access_nodes)
        pref = self.pin_access_plan.preferred_nodes_by_comp.get((comp.pin_idx, comp.comp_id))
        if pref:
            nodes.add(pref[0])
        return nodes

    def _route_single_net(
        self,
        net_name: str,
        *,
        allow_soft_conflicts: bool = False,
        present_penalty_factor: float = 1.5,
    ) -> Tuple[bool, Set[str], Optional[str]]:
        """Route all target components of a single net into one connected tree."""
        net = self.db.nets[net_name]
        pins = self.db.net_pins(net_name)
        base_w = self.db.net_width_by_name.get(net_name) or self._prepare_net_sizing(net)

        raw_comps: List[TargetComponent] = []
        for p in pins:
            raw_comps.extend(extract_pin_target_components(p, self.grid, pin_access_mode=self.pin_access_mode))

        comps = self._merge_static_components(raw_comps)
        if len(comps) <= 1:
            self.db.routed_wires[net_name] = []
            self.db.routed_vias[net_name] = []
            return (True, set(), None)

        # Sort components so tight interior device pins connect together first, then Guard Rings / IO Stripes
        def _comp_order_key(c: TargetComponent) -> Tuple[int, int, int]:
            p = self.db.pins[c.pin_idx]
            tier = 2 if p.is_io else (1 if p.is_guard_ring else 0)
            cx, cy = c.shapes[0].box.center
            return (tier, cx, cy)

        comps.sort(key=_comp_order_key)
        connected_nodes: Set[Tuple[int, int, int]] = self._augmented_access_nodes(comps[0])
        remaining = list(comps[1:])

        net_wires: List[RoutedWire] = list(self.db.routed_wires.get(net_name, []))
        net_vias: List[RoutedVia] = list(self.db.routed_vias.get(net_name, []))
        total_conflicts: Set[str] = set()
        fail_reason: Optional[str] = None
        connected_count = 1
        stree = self.steiner_trees.get(net_name)
        steiner_pts = stree.steiner_points() if stree is not None else []

        while remaining:
            # OARSMT-guided component selection: prefer nearest component along Steiner topology
            sample_connected = list(connected_nodes)[:: max(1, len(connected_nodes) // 24)]
            best_idx = 0
            best_score = 10**12
            for idx, cand in enumerate(remaining):
                if not cand.access_nodes:
                    continue
                sx, sy, _ = cand.access_nodes[0]
                cx0, cy0 = self.grid.xs[sx], self.grid.ys[sy]
                min_conn_d = min(
                    abs(cx0 - self.grid.xs[tx]) + abs(cy0 - self.grid.ys[ty])
                    for tx, ty, _ in sample_connected
                )
                steiner_bonus = 0
                if steiner_pts:
                    min_st = min(abs(cx0 - spx) + abs(cy0 - spy) for spx, spy in steiner_pts)
                    steiner_bonus = min_st // 8
                score = min_conn_d + steiner_bonus
                if score < best_score:
                    best_score = score
                    best_idx = idx

            nxt = remaining.pop(best_idx)
            seg_w = self._branch_width_for_pin(net_name, nxt.pin_idx, base_w)
            nxt_nodes = self._augmented_access_nodes(nxt)
            moves, conf, err = self._search_two_subset_astar(
                net_name=net_name,
                source_nodes=nxt_nodes,
                target_nodes=connected_nodes,
                base_width_nm=seg_w,
                allow_soft_conflicts=allow_soft_conflicts,
                present_penalty_factor=present_penalty_factor,
            )
            if moves is None:
                fail_reason = err or "unroutable_component"
                break

            w_new, v_new, t_nodes = self._materialize_and_commit_moves(
                net_name, moves, seg_w, allow_soft_conflicts=allow_soft_conflicts
            )
            net_wires.extend(w_new)
            net_vias.extend(v_new)
            connected_nodes |= nxt_nodes | t_nodes
            total_conflicts |= conf
            connected_count += 1
            for node_xyz in t_nodes:
                if conf:
                    self.history_map[node_xyz] = self.history_map.get(node_xyz, 0.0) + 1.0

        if connected_count != len(comps):
            # Never leave dangling partial wires/vias for an incomplete net
            self.drc.clear_net(net_name)
            if self.parasitic_field is not None:
                self.parasitic_field.clear_net(net_name)
            self.db.routed_wires[net_name] = []
            self.db.routed_vias[net_name] = []
            return (False, total_conflicts, fail_reason)

        # Operator 2 (VSS Shield Tap): connect DRC-clean symmetric shield corridors onto VSS tree
        if (
            self.match_mode == "electrical-coupled"
            and net_name == self.config.gnd_net
            and self.shield_corridors
            and not allow_soft_conflicts
        ):
            for slayer, sbox in self.shield_corridors:
                iz_sh = self.grid.layer_to_iz.get(slayer)
                if iz_sh is None:
                    continue
                ok_sh, _, _ = self.drc.check_metal_box(net_name, slayer, sbox, allow_soft_routed_conflicts=False)
                if not ok_sh:
                    continue
                ix_s = self.grid.nearest_ix(sbox.center[0])
                iy_s = self.grid.nearest_iy(sbox.center[1])
                if not sbox.contains_point(self.grid.xs[ix_s], self.grid.ys[iy_s]):
                    continue
                sh_rw = RoutedWire(
                    net_name=net_name,
                    layer_name=slayer,
                    gds_layer=self.rules.layer_map[slayer],
                    datatype=self.rules.metal_datatype(slayer),
                    box=sbox,
                )
                self._commit_net_wire(net_name, sh_rw)
                m_sh, _, _ = self._search_two_subset_astar(
                    net_name=net_name,
                    source_nodes={(ix_s, iy_s, iz_sh)},
                    target_nodes=connected_nodes,
                    base_width_nm=self.rules.min_width_nm.get(slayer, 100),
                    allow_soft_conflicts=False,
                    max_expansions=12000,
                )
                if m_sh is not None:
                    w_sh, v_sh, t_sh = self._materialize_and_commit_moves(
                        net_name, m_sh, self.rules.min_width_nm.get(slayer, 100), allow_soft_conflicts=False
                    )
                    net_wires.append(sh_rw)
                    net_wires.extend(w_sh)
                    net_vias.extend(v_sh)
                    connected_nodes |= {(ix_s, iy_s, iz_sh)} | t_sh
                else:
                    # Rollback tentative shield wire if unreachable
                    self.drc.clear_net(net_name)
                    if self.parasitic_field is not None:
                        self.parasitic_field.clear_net(net_name)
                    for rw in net_wires:
                        self._commit_net_wire(net_name, rw)
                    for rv in net_vias:
                        self._commit_net_via(net_name, rv)

        self.db.routed_wires[net_name] = coalesce_wires(net_wires)
        self.db.routed_vias[net_name] = deduplicate_vias(net_vias, self.rules)
        self._resync_drc_net(net_name)
        self._resync_parasitic_net(net_name)
        return (True, total_conflicts, None)

    def _restore_drc_for_pair(
        self,
        na: str,
        nb: str,
        wires_a: Sequence[RoutedWire],
        vias_a: Sequence[RoutedVia],
        wires_b: Sequence[RoutedWire],
        vias_b: Sequence[RoutedVia],
    ) -> None:
        self.drc.clear_net(na)
        self.drc.clear_net(nb)
        if self.parasitic_field is not None:
            self.parasitic_field.clear_net(na)
            self.parasitic_field.clear_net(nb)
        for rw in wires_a:
            self._commit_net_wire(na, rw)
        for rv in vias_a:
            self._commit_net_via(na, rv)
        for rw in wires_b:
            self._commit_net_wire(nb, rw)
        for rv in vias_b:
            self._commit_net_via(nb, rv)

    def _bridge_cross_axis_symmetric(
        self,
        *,
        na: str,
        nb: str,
        axis: SymmetryAxis,
        cluster_a0: Set[Tuple[int, int, int]],
        cluster_b0: Set[Tuple[int, int, int]],
        cluster_a1: Set[Tuple[int, int, int]],
        cluster_b1: Set[Tuple[int, int, int]],
        shared_w: int,
        allow_soft_conflicts: bool,
        present_penalty_factor: float,
        base_wires_a: List[RoutedWire],
        base_vias_a: List[RoutedVia],
        base_wires_b: List[RoutedWire],
        base_vias_b: List[RoutedVia],
    ) -> Optional[
        Tuple[
            List[RoutedWire],
            List[RoutedVia],
            List[RoutedWire],
            List[RoutedVia],
            Set[Tuple[int, int, int]],
            Set[Tuple[int, int, int]],
            Set[str],
        ]
    ]:
        """Insert a dual-layer DRC-clean symmetric cross-over bridge across `axis_x` and lockstep-connect both arms."""
        if axis.mode != "vertical_mirror":
            return None
        axis_ix = self.grid.x_to_ix.get(axis.axis_x)
        if axis_ix is None or "M2" not in self.grid.layer_to_iz or "M3" not in self.grid.layer_to_iz:
            return None
        if "VIA2" not in self.rules.via_rules:
            return None

        iz_m2 = self.grid.layer_to_iz["M2"]
        iz_m3 = self.grid.layer_to_iz["M3"]
        w_m2 = self._layer_wire_width(na, iz_m2, shared_w)
        w_m3 = self._layer_wire_width(na, iz_m3, shared_w)
        gds_m2 = self.rules.layer_map["M2"]
        gds_m3 = self.rules.layer_map["M3"]

        # Pick inner mirror column pair `(ix_L, ix_R)` and outer pair `(ix_L_out, ix_R_out)` around `axis_ix` by physical nm distance
        col_pairs: List[Tuple[int, int, int, int]] = []
        for ix_l in range(axis_ix - 1, -1, -1):
            ix_r = self.grid.mirror_ix.get(ix_l)
            if ix_r is None:
                continue
            span_in = self.grid.xs[ix_r] - self.grid.xs[ix_l]
            if span_in < 360:
                continue
            if span_in > 1400:
                break
            for ix_lo in range(ix_l - 1, -1, -1):
                ix_ro = self.grid.mirror_ix.get(ix_lo)
                if ix_ro is None:
                    continue
                gap_out = self.grid.xs[ix_l] - self.grid.xs[ix_lo]
                if gap_out < 240:
                    continue
                if gap_out > 900:
                    break
                col_pairs.append((ix_l, ix_r, ix_lo, ix_ro))
                break
            if len(col_pairs) >= 4:
                break
        if not col_pairs:
            return None

        # Determine whether `cluster_a0` is on the left or right of `axis_x`
        avg_ax0 = sum(self.grid.xs[n[0]] for n in cluster_a0) / max(1, len(cluster_a0))
        a0_is_left = avg_ax0 <= axis.axis_x

        all_ys = [self.grid.ys[n[1]] for n in (cluster_a0 | cluster_a1)]
        target_y = sum(all_ys) // max(1, len(all_ys))
        cand_y_indices = sorted(range(self.grid.ny), key=lambda iy: abs(self.grid.ys[iy] - target_y))

        row_pairs: List[Tuple[int, int]] = []
        for iy1 in cand_y_indices[:14]:
            for iy2 in cand_y_indices[:14]:
                if abs(self.grid.ys[iy2] - self.grid.ys[iy1]) >= 380:
                    row_pairs.append((iy1, iy2))
            if len(row_pairs) >= 12:
                break

        for ix_l, ix_r, ix_lo, ix_ro in col_pairs[:3]:
            xl, xr = self.grid.xs[ix_l], self.grid.xs[ix_r]
            xlo, xro = self.grid.xs[ix_lo], self.grid.xs[ix_ro]
            for iy1, iy2 in row_pairs[:8]:
                y1, y2 = self.grid.ys[iy1], self.grid.ys[iy2]

                # Symmetric equal-via crossover bridge:
                # `net_a`: M2 horizontal `[ax_in..ax_out] @ y1` -> VIA2(ax_out, y1) -> M3 vertical `[y1..y2] @ ax_out` -> VIA2(ax_out, y2)
                # `net_b`: VIA2(bx_in, y1) -> M3 vertical `[y1..y2] @ bx_in` -> VIA2(bx_in, y2) -> M2 horizontal `[bx_in..bx_out] @ y2`
                # Both arms have EXACTLY 1 M2 horizontal of |ax_out-ax_in|, 1 M3 vertical of |y2-y1|, and 2 VIA2s!
                ax_in, bx_in = (xl, xr) if a0_is_left else (xr, xl)
                ax_out, bx_out = (xro, xlo) if a0_is_left else (xlo, xro)
                ix_a0, ix_b0 = (ix_l, ix_r) if a0_is_left else (ix_r, ix_l)
                ix_a1, ix_b1 = (ix_ro, ix_lo) if a0_is_left else (ix_lo, ix_ro)

                seg_a1 = make_segment_box(ax_in, y1, ax_out, y1, w_m2)
                seg_a2 = make_segment_box(ax_out, y1, ax_out, y2, w_m3)
                seg_b1 = make_segment_box(bx_in, y1, bx_in, y2, w_m3)
                seg_b2 = make_segment_box(bx_in, y2, bx_out, y2, w_m2)

                if self._is_in_sensitive_keepout(ax_in, y1, ax_out, y1, iz_m2, net_name=na, partner_net=nb):
                    continue
                if self._is_in_sensitive_keepout(ax_out, y1, ax_out, y2, iz_m3, net_name=na, partner_net=nb):
                    continue
                if self._is_in_sensitive_keepout(bx_in, y1, bx_in, y2, iz_m3, net_name=nb, partner_net=na):
                    continue
                if self._is_in_sensitive_keepout(bx_in, y2, bx_out, y2, iz_m2, net_name=nb, partner_net=na):
                    continue

                ok1, c1, _ = self.drc.check_metal_box(na, "M2", seg_a1, allow_soft_routed_conflicts=allow_soft_conflicts)
                ok2, c2, _ = self.drc.check_metal_box(na, "M3", seg_a2, allow_soft_routed_conflicts=allow_soft_conflicts)
                ok3, c3, _ = self.drc.check_metal_box(nb, "M3", seg_b1, allow_soft_routed_conflicts=allow_soft_conflicts)
                ok4, c4, _ = self.drc.check_metal_box(nb, "M2", seg_b2, allow_soft_routed_conflicts=allow_soft_conflicts)
                if not (ok1 and ok2 and ok3 and ok4):
                    continue
                _, req_sp_m2 = self.drc.required_metal_spacing("M2", seg_a1, seg_b2)
                if seg_a1.intersects(seg_b2, proper=False) or seg_a1.euclidean_distance(seg_b2) < float(req_sp_m2) - 1e-6:
                    continue
                _, req_sp_m3 = self.drc.required_metal_spacing("M3", seg_a2, seg_b1)
                if seg_a2.intersects(seg_b1, proper=False) or seg_a2.euclidean_distance(seg_b1) < float(req_sp_m3) - 1e-6:
                    continue

                via_a0, cva0 = self._select_via_for_node(
                    net_name=na, via_name="VIA2", cx=ax_out, cy=y1, allow_soft_conflicts=allow_soft_conflicts
                )
                via_a1, cva1 = self._select_via_for_node(
                    net_name=na, via_name="VIA2", cx=ax_out, cy=y2, allow_soft_conflicts=allow_soft_conflicts
                )
                via_b0, cvb0 = self._select_via_for_node(
                    net_name=nb, via_name="VIA2", cx=bx_in, cy=y1, allow_soft_conflicts=allow_soft_conflicts
                )
                via_b1, cvb1 = self._select_via_for_node(
                    net_name=nb, via_name="VIA2", cx=bx_in, cy=y2, allow_soft_conflicts=allow_soft_conflicts
                )
                if None in (via_a0, via_a1, via_b0, via_b1):
                    continue
                assert via_a0 is not None and via_a1 is not None and via_b0 is not None and via_b1 is not None
                # Ensure `na` VIA2 pads clear `nb` wires & vice versa, plus mutually across VIA2 cut spacing
                v2_rule = self.rules.via_rules["VIA2"]
                mutual_ok = True
                for va in (via_a0, via_a1):
                    for vb in (via_b0, via_b1):
                        if va.cut_box.euclidean_distance(vb.cut_box) < float(v2_rule.cut_spacing) - 1e-6:
                            mutual_ok = False
                            break
                        _, sp_l = self.drc.required_metal_spacing("M2", va.lower_pad, vb.lower_pad)
                        _, sp_u = self.drc.required_metal_spacing("M3", va.upper_pad, vb.upper_pad)
                        if va.lower_pad.euclidean_distance(vb.lower_pad) < float(sp_l) - 1e-6 or va.upper_pad.euclidean_distance(vb.upper_pad) < float(sp_u) - 1e-6:
                            mutual_ok = False
                            break
                    if not mutual_ok:
                        break
                    for bseg_lay, bseg in (("M2", seg_b2), ("M3", seg_b1)):
                        pad = va.lower_pad if bseg_lay == "M2" else va.upper_pad
                        _, r_sp = self.drc.required_metal_spacing(bseg_lay, pad, bseg)
                        if pad.euclidean_distance(bseg) < float(r_sp) - 1e-6:
                            mutual_ok = False
                            break
                    if not mutual_ok:
                        break
                if mutual_ok:
                    for vb in (via_b0, via_b1):
                        for aseg_lay, aseg in (("M2", seg_a1), ("M3", seg_a2)):
                            pad = vb.lower_pad if aseg_lay == "M2" else vb.upper_pad
                            _, r_sp = self.drc.required_metal_spacing(aseg_lay, pad, aseg)
                            if pad.euclidean_distance(aseg) < float(r_sp) - 1e-6:
                                mutual_ok = False
                                break
                        if not mutual_ok:
                            break
                if not mutual_ok:
                    continue

                # Tentatively commit the symmetric equal-via cross-over bridge to DRC
                self._commit_net_wire(na, RoutedWire(na, "M2", gds_m2, self.rules.metal_datatype("M2"), seg_a1))
                self._commit_net_wire(na, RoutedWire(na, "M3", gds_m3, self.rules.metal_datatype("M3"), seg_a2))
                self._commit_net_via(na, via_a0)
                self._commit_net_via(na, via_a1)
                self._commit_net_wire(nb, RoutedWire(nb, "M3", gds_m3, self.rules.metal_datatype("M3"), seg_b1))
                self._commit_net_wire(nb, RoutedWire(nb, "M2", gds_m2, self.rules.metal_datatype("M2"), seg_b2))
                self._commit_net_via(nb, via_b0)
                self._commit_net_via(nb, via_b1)

                # Connect both arms in mirror lockstep to their exact mirrored bridgehead anchors on M2
                ma_0, ca_0, _ = self._search_two_subset_astar(
                    net_name=na,
                    source_nodes=cluster_a0,
                    target_nodes={(ix_a0, iy1, iz_m2)},
                    base_width_nm=shared_w,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                    mirror_net_name=nb,
                    mirror_axis=axis,
                    max_expansions=45000,
                )
                if ma_0 is not None:
                    mb_0 = []
                    valid_0 = True
                    for u, v in ma_0:
                        mu, mv = self.grid.reflect_node(*u), self.grid.reflect_node(*v)
                        if mu is None or mv is None:
                            valid_0 = False
                            break
                        mb_0.append((mu, mv))
                    if valid_0:
                        wa0, va0, ta0 = self._materialize_and_commit_moves(
                            na, ma_0, shared_w, allow_soft_conflicts=allow_soft_conflicts
                        )
                        wb0, vb0, tb0 = self._materialize_and_commit_moves(
                            nb, mb_0, shared_w, allow_soft_conflicts=allow_soft_conflicts
                        )

                        ma_1, ca_1, _ = self._search_two_subset_astar(
                            net_name=na,
                            source_nodes=cluster_a1,
                            target_nodes={(ix_a1, iy2, iz_m2)},
                            base_width_nm=shared_w,
                            allow_soft_conflicts=allow_soft_conflicts,
                            present_penalty_factor=present_penalty_factor,
                            mirror_net_name=nb,
                            mirror_axis=axis,
                            max_expansions=45000,
                        )
                        if ma_1 is not None:
                            mb_1 = []
                            valid_1 = True
                            for u, v in ma_1:
                                mu, mv = self.grid.reflect_node(*u), self.grid.reflect_node(*v)
                                if mu is None or mv is None:
                                    valid_1 = False
                                    break
                                mb_1.append((mu, mv))
                            if valid_1:
                                wa1, va1, ta1 = self._materialize_and_commit_moves(
                                    na, ma_1, shared_w, allow_soft_conflicts=allow_soft_conflicts
                                )
                                wb1, vb1, tb1 = self._materialize_and_commit_moves(
                                    nb, mb_1, shared_w, allow_soft_conflicts=allow_soft_conflicts
                                )
                                dt_m3 = self.rules.metal_datatype("M3")
                                dt_m2 = self.rules.metal_datatype("M2")
                                br_wa = [
                                    RoutedWire(na, "M2", gds_m2, dt_m2, seg_a1),
                                    RoutedWire(na, "M3", gds_m3, dt_m3, seg_a2),
                                    *wa0,
                                    *wa1,
                                ]
                                br_va = [via_a0, via_a1, *va0, *va1]
                                br_wb = [
                                    RoutedWire(nb, "M3", gds_m3, dt_m3, seg_b1),
                                    RoutedWire(nb, "M2", gds_m2, dt_m2, seg_b2),
                                    *wb0,
                                    *wb1,
                                ]
                                br_vb = [via_b0, via_b1, *vb0, *vb1]
                                all_ta = ta0 | ta1 | {(ix_a0, iy1, iz_m2), (ix_a1, iy2, iz_m2)}
                                all_tb = tb0 | tb1 | {(ix_b0, iy1, iz_m2), (ix_b1, iy2, iz_m2)}
                                all_conf = c1 | c2 | c3 | c4 | cva0 | cva1 | cvb0 | cvb1 | ca_0 | ca_1
                                return (br_wa, br_va, br_wb, br_vb, all_ta, all_tb, all_conf)

                # Rollback failed bridge attempt cleanly
                self._restore_drc_for_pair(na, nb, base_wires_a, base_vias_a, base_wires_b, base_vias_b)
        return None

    def _route_self_symmetric_net(
        self,
        spec: SymmetricNetSpec,
        *,
        allow_soft_conflicts: bool = False,
        present_penalty_factor: float = 1.5,
    ) -> Tuple[bool, Set[str], Optional[str]]:
        """Route a self-symmetric net under generalized `PairTransform` (vertical/horizontal mirror, central, translation)."""
        na = spec.net_a
        xf: Optional[PairTransform] = spec.transform
        if xf is None and self.sym_plan.axis is not None:
            xf = self.sym_plan.axis.to_transform()
        if xf is None or xf.kind not in ("vertical_mirror", "horizontal_mirror", "central", "translation"):
            return self._route_single_net(
                na,
                allow_soft_conflicts=allow_soft_conflicts,
                present_penalty_factor=present_penalty_factor,
            )

        axis_ix: Optional[int] = None
        axis_iy: Optional[int] = None
        if xf.kind == "vertical_mirror":
            if xf.axis_x_2 % 2 != 0:
                return self._route_single_net(na, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor)
            axis_ix = self.grid.x_to_ix.get(xf.axis_x_2 // 2)
            if axis_ix is None:
                return self._route_single_net(na, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor)
        elif xf.kind == "horizontal_mirror":
            if xf.axis_y_2 % 2 != 0:
                return self._route_single_net(na, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor)
            axis_iy = self.grid.y_to_iy.get(xf.axis_y_2 // 2)
            if axis_iy is None:
                return self._route_single_net(na, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor)
        elif xf.kind == "central":
            if xf.axis_x_2 % 2 != 0 or xf.axis_y_2 % 2 != 0:
                return self._route_single_net(na, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor)
            axis_ix = self.grid.x_to_ix.get(xf.axis_x_2 // 2)
            axis_iy = self.grid.y_to_iy.get(xf.axis_y_2 // 2)
            if axis_ix is None or axis_iy is None:
                return self._route_single_net(na, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor)

        base_w = self.db.net_width_by_name.get(na) or self._prepare_net_sizing(self.db.nets[na])
        pins = self.db.net_pins(na)
        all_comps: List[TargetComponent] = []
        for p in pins:
            all_comps.extend(extract_pin_target_components(p, self.grid, pin_access_mode=self.pin_access_mode))

        if len(all_comps) <= 1:
            self.db.routed_wires[na] = []
            self.db.routed_vias[na] = []
            return (True, set(), None)

        # Deduplicate symmetric/translated component pairs
        paired_comps: List[Tuple[TargetComponent, TargetComponent]] = []
        seen_pair_keys: Set[frozenset[Tuple[int, int]]] = set()
        paired_comp_keys: Set[Tuple[int, int]] = set()
        for pa_idx, pb_idx in spec.matched_pin_pairs:
            if pa_idx == pb_idx:
                continue
            ca_list = extract_pin_target_components(self.db.pins[pa_idx], self.grid, pin_access_mode=self.pin_access_mode)
            cb_list = extract_pin_target_components(self.db.pins[pb_idx], self.grid, pin_access_mode=self.pin_access_mode)
            used_b = set()
            for ca in ca_list:
                rx, ry = xf.apply_point(*ca.shapes[0].box.center)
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
                    cb = cb_list[best_j]
                    used_b.add(best_j)
                    ka = (ca.pin_idx, ca.comp_id)
                    kb = (cb.pin_idx, cb.comp_id)
                    if ka == kb:
                        continue
                    pk = frozenset((ka, kb))
                    if pk in seen_pair_keys:
                        continue
                    seen_pair_keys.add(pk)
                    if xf.kind == "vertical_mirror" and ca.shapes[0].box.center[0] > cb.shapes[0].box.center[0]:
                        ca, cb = cb, ca
                        ka, kb = kb, ka
                    elif xf.kind == "horizontal_mirror" and ca.shapes[0].box.center[1] > cb.shapes[0].box.center[1]:
                        ca, cb = cb, ca
                        ka, kb = kb, ka
                    elif xf.kind == "central" and ca.shapes[0].box.center > cb.shapes[0].box.center:
                        ca, cb = cb, ca
                        ka, kb = kb, ka
                    paired_comps.append((ca, cb))
                    paired_comp_keys.add(ka)
                    paired_comp_keys.add(kb)

        if not paired_comps:
            return self._route_single_net(
                na,
                allow_soft_conflicts=allow_soft_conflicts,
                present_penalty_factor=present_penalty_factor,
            )

        wires: List[RoutedWire] = []
        vias: List[RoutedVia] = []
        conflicts: Set[str] = set()

        if xf.kind == "translation":
            # Route translated branches in lockstep so both clusters share identical relative offset geometry,
            # then balance-connect both translated branches to a shared convergence trunk.
            tree_a: Set[Tuple[int, int, int]] = set(self._augmented_access_nodes(paired_comps[0][0]))
            tree_b: Set[Tuple[int, int, int]] = set(self._augmented_access_nodes(paired_comps[0][1]))
            for ca, cb in paired_comps[1:]:
                src_a = self._augmented_access_nodes(ca)
                src_b = self._augmented_access_nodes(cb)
                if src_a & tree_a and src_b & tree_b:
                    tree_a |= src_a
                    tree_b |= src_b
                    continue
                moves_a, conf_s, _ = self._search_two_subset_astar(
                    net_name=na,
                    source_nodes=src_a,
                    target_nodes=tree_a,
                    base_width_nm=base_w,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                    mirror_net_name=na,
                    pair_transform=xf,
                    max_expansions=60000,
                )
                if moves_a is None:
                    self._clear_unit((1, na, None))
                    return self._route_single_net(na, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor)
                moves_b: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []
                trans_ok = True
                for u, v in moves_a:
                    tu = self.grid.transform_node(*u, xf)
                    tv = self.grid.transform_node(*v, xf)
                    if tu is None or tv is None:
                        trans_ok = False
                        break
                    moves_b.append((tu, tv))
                if not trans_ok:
                    self._clear_unit((1, na, None))
                    return self._route_single_net(na, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor)
                wa, va, ta = self._materialize_and_commit_moves(na, moves_a, base_w, allow_soft_conflicts=allow_soft_conflicts)
                wb, vb, tb = self._materialize_and_commit_moves(na, moves_b, base_w, allow_soft_conflicts=allow_soft_conflicts)
                wires.extend(wa)
                vias.extend(va)
                wires.extend(wb)
                vias.extend(vb)
                conflicts |= conf_s
                tree_a |= src_a | ta
                tree_b |= src_b | tb

            ax_avg = sum(self.grid.xs[n[0]] for n in tree_a) // max(1, len(tree_a))
            ay_avg = sum(self.grid.ys[n[1]] for n in tree_a) // max(1, len(tree_a))
            bx_avg = sum(self.grid.xs[n[0]] for n in tree_b) // max(1, len(tree_b))
            by_avg = sum(self.grid.ys[n[1]] for n in tree_b) // max(1, len(tree_b))
            if abs(xf.dx) >= abs(xf.dy):
                mid_ix = self.grid.nearest_ix((ax_avg + bx_avg) // 2)
                trunk_targets = {(mid_ix, iy, iz) for iy in range(self.grid.ny) for iz in range(1, min(4, self.grid.nz))}
                def _on_trunk(n: Tuple[int, int, int]) -> bool:
                    return n[0] == mid_ix
            else:
                mid_iy = self.grid.nearest_iy((ay_avg + by_avg) // 2)
                trunk_targets = {(ix, mid_iy, iz) for ix in range(self.grid.nx) for iz in range(1, min(4, self.grid.nz))}
                def _on_trunk(n: Tuple[int, int, int]) -> bool:
                    return n[1] == mid_iy

            connected_nodes: Set[Tuple[int, int, int]] = set(tree_a)
            cap_before_a = (
                self.parasitic_field.extract_net_parasitics(na).c_total_ff
                if self.parasitic_field is not None
                else 0.0
            )
            if not (tree_a & trunk_targets):
                m_ta, c_ta, _ = self._search_two_subset_astar(
                    net_name=na,
                    source_nodes=tree_a,
                    target_nodes=trunk_targets,
                    base_width_nm=base_w,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                    max_expansions=45000,
                )
                if m_ta is None:
                    self._clear_unit((1, na, None))
                    return self._route_single_net(na, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor)
                wta, vta, tta = self._materialize_and_commit_moves(na, m_ta, base_w, allow_soft_conflicts=allow_soft_conflicts)
                wires.extend(wta)
                vias.extend(vta)
                connected_nodes |= tta
                conflicts |= c_ta

            cap_after_a = (
                self.parasitic_field.extract_net_parasitics(na).c_total_ff
                if self.parasitic_field is not None
                else 0.0
            )
            rc_tap = max(0.0, cap_after_a - cap_before_a) if (self.parasitic_field is not None and self.match_mode == "electrical-coupled" and cap_after_a > cap_before_a) else None

            trunk_conn = {n for n in connected_nodes if _on_trunk(n)} or connected_nodes
            if not (tree_b & connected_nodes):
                m_tb, c_tb, _ = self._search_two_subset_astar(
                    net_name=na,
                    source_nodes=tree_b,
                    target_nodes=trunk_conn,
                    base_width_nm=base_w,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                    max_expansions=45000,
                    rc_target_cap_ff=rc_tap,
                )
                if m_tb is None and trunk_conn is not connected_nodes:
                    m_tb, c_tb, _ = self._search_two_subset_astar(
                        net_name=na,
                        source_nodes=tree_b,
                        target_nodes=connected_nodes,
                        base_width_nm=base_w,
                        allow_soft_conflicts=allow_soft_conflicts,
                        present_penalty_factor=present_penalty_factor,
                        max_expansions=45000,
                    )
                if m_tb is None:
                    self._clear_unit((1, na, None))
                    return self._route_single_net(na, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor)
                wtb, vtb, ttb = self._materialize_and_commit_moves(na, m_tb, base_w, allow_soft_conflicts=allow_soft_conflicts)
                wires.extend(wtb)
                vias.extend(vtb)
                connected_nodes |= tree_b | ttb
                conflicts |= c_tb
            else:
                connected_nodes |= tree_b

            remaining_comps = [c for c in all_comps if (c.pin_idx, c.comp_id) not in paired_comp_keys]
            for comp in remaining_comps:
                src_u = self._augmented_access_nodes(comp)
                if src_u & connected_nodes:
                    connected_nodes |= src_u
                    continue
                tgt = {n for n in connected_nodes if _on_trunk(n)} or connected_nodes
                m_u, c_u, _ = self._search_two_subset_astar(
                    net_name=na,
                    source_nodes=src_u,
                    target_nodes=tgt,
                    base_width_nm=base_w,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                    max_expansions=40000,
                )
                if m_u is None and tgt is not connected_nodes:
                    m_u, c_u, _ = self._search_two_subset_astar(
                        net_name=na,
                        source_nodes=src_u,
                        target_nodes=connected_nodes,
                        base_width_nm=base_w,
                        allow_soft_conflicts=allow_soft_conflicts,
                        present_penalty_factor=present_penalty_factor,
                        max_expansions=40000,
                    )
                if m_u is None:
                    self._clear_unit((1, na, None))
                    return self._route_single_net(na, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor)
                wu, vu, tu = self._materialize_and_commit_moves(na, m_u, base_w, allow_soft_conflicts=allow_soft_conflicts)
                wires.extend(wu)
                vias.extend(vu)
                connected_nodes |= src_u | tu
                conflicts |= c_u

            for node_xyz in connected_nodes:
                if conflicts:
                    self.history_map[node_xyz] = self.history_map.get(node_xyz, 0.0) + 0.5
            self.db.routed_wires[na] = coalesce_wires(wires)
            self.db.routed_vias[na] = deduplicate_vias(vias, self.rules)
            self._resync_drc_net(na)
            self._resync_parasitic_net(na)
            return (True, conflicts, None)

        # Generalized mirror / central spine targets across M2..M4 (M2..M5 for central point hub)
        if xf.kind == "vertical_mirror":
            assert axis_ix is not None
            spine_targets: Set[Tuple[int, int, int]] = {
                (axis_ix, iy, iz)
                for iy in range(self.grid.ny)
                for iz in range(1, min(4, self.grid.nz))
            }
            def _is_on_spine(n: Tuple[int, int, int]) -> bool:
                return n[0] == axis_ix
        elif xf.kind == "horizontal_mirror":
            assert axis_iy is not None
            spine_targets = {
                (ix, axis_iy, iz)
                for ix in range(self.grid.nx)
                for iz in range(1, min(4, self.grid.nz))
            }
            def _is_on_spine(n: Tuple[int, int, int]) -> bool:
                return n[1] == axis_iy
        else:
            assert axis_ix is not None and axis_iy is not None
            spine_targets = {
                (axis_ix, axis_iy, iz)
                for iz in range(1, min(5, self.grid.nz))
            }
            def _is_on_spine(n: Tuple[int, int, int]) -> bool:
                return n[0] == axis_ix and n[1] == axis_iy

        clusters: List[Set[Tuple[int, int, int]]] = []

        # 1. Symmetric-route each pair `(ca, cb)` in lockstep into the generalized spine/center
        for ca, cb in paired_comps:
            src_a = self._augmented_access_nodes(ca)
            src_b = self._augmented_access_nodes(cb)
            moves_a, conf_s, _ = self._search_two_subset_astar(
                net_name=na,
                source_nodes=src_a,
                target_nodes=spine_targets,
                base_width_nm=base_w,
                allow_soft_conflicts=allow_soft_conflicts,
                present_penalty_factor=present_penalty_factor,
                mirror_net_name=na,
                pair_transform=xf,
                max_expansions=60000,
            )
            if moves_a is None:
                self._clear_unit((1, na, None))
                return self._route_single_net(
                    na,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                )

            moves_b = []
            mirror_ok = True
            for u, v in moves_a:
                mu, mv = self.grid.transform_node(*u, xf), self.grid.transform_node(*v, xf)
                if mu is None or mv is None:
                    mirror_ok = False
                    break
                moves_b.append((mu, mv))
            if not mirror_ok:
                self._clear_unit((1, na, None))
                return self._route_single_net(
                    na,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                )

            wa, va, ta = self._materialize_and_commit_moves(
                na, moves_a, base_w, allow_soft_conflicts=allow_soft_conflicts
            )
            wb, vb, tb = self._materialize_and_commit_moves(
                na, moves_b, base_w, allow_soft_conflicts=allow_soft_conflicts
            )
            wires.extend(wa)
            vias.extend(va)
            wires.extend(wb)
            vias.extend(vb)
            conflicts |= conf_s
            clusters.append(src_a | src_b | ta | tb)

        # 2. Stitch multiple symmetric clusters along the generalized symmetry spine/center (`mirror_net_name=na`)
        connected_nodes = set(clusters[0])
        for cl in clusters[1:]:
            if cl & connected_nodes:
                connected_nodes |= cl
                continue
            cl_spine = {n for n in cl if _is_on_spine(n)} or cl
            conn_spine = {n for n in connected_nodes if _is_on_spine(n)} or connected_nodes
            m_st, c_st, _ = self._search_two_subset_astar(
                net_name=na,
                source_nodes=cl_spine,
                target_nodes=conn_spine,
                base_width_nm=base_w,
                allow_soft_conflicts=allow_soft_conflicts,
                present_penalty_factor=present_penalty_factor,
                mirror_net_name=na,
                pair_transform=xf,
                max_expansions=50000,
            )
            if m_st is None:
                m_st, c_st, _ = self._search_two_subset_astar(
                    net_name=na,
                    source_nodes=cl,
                    target_nodes=connected_nodes,
                    base_width_nm=base_w,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                    max_expansions=50000,
                )
                if m_st is None:
                    self._clear_unit((1, na, None))
                    return self._route_single_net(
                        na,
                        allow_soft_conflicts=allow_soft_conflicts,
                        present_penalty_factor=present_penalty_factor,
                    )
                ws, vs, ts = self._materialize_and_commit_moves(
                    na, m_st, base_w, allow_soft_conflicts=allow_soft_conflicts
                )
                wires.extend(ws)
                vias.extend(vs)
                connected_nodes |= cl | ts
                conflicts |= c_st
            else:
                m_st_b = []
                valid_st = True
                for u, v in m_st:
                    mu, mv = self.grid.transform_node(*u, xf), self.grid.transform_node(*v, xf)
                    if mu is None or mv is None:
                        valid_st = False
                        break
                    m_st_b.append((mu, mv))
                ws1, vs1, ts1 = self._materialize_and_commit_moves(
                    na, m_st, base_w, allow_soft_conflicts=allow_soft_conflicts
                )
                wires.extend(ws1)
                vias.extend(vs1)
                connected_nodes |= cl | ts1
                if valid_st and m_st_b != m_st:
                    ws2, vs2, ts2 = self._materialize_and_commit_moves(
                        na, m_st_b, base_w, allow_soft_conflicts=allow_soft_conflicts
                    )
                    wires.extend(ws2)
                    vias.extend(vs2)
                    connected_nodes |= ts2
                conflicts |= c_st

        # 3. Connect remaining unmatched/spine/IO components into the symmetric trunk (spine-first tap)
        remaining_comps = [c for c in all_comps if (c.pin_idx, c.comp_id) not in paired_comp_keys]
        for comp in remaining_comps:
            src_u = self._augmented_access_nodes(comp)
            if src_u & connected_nodes:
                connected_nodes |= src_u
                continue

            pin = self.db.pins[comp.pin_idx]
            axis_conn = {n for n in connected_nodes if _is_on_spine(n)}
            routed_via_local_spine = False

            if not pin.is_io and axis_conn and comp.shapes:
                cx_comp, cy_comp = comp.shapes[0].box.center
                if xf.kind == "vertical_mirror":
                    local_spine = {n for n in spine_targets if abs(self.grid.ys[n[1]] - cy_comp) <= 1000}
                elif xf.kind == "horizontal_mirror":
                    local_spine = {n for n in spine_targets if abs(self.grid.xs[n[0]] - cx_comp) <= 1000}
                else:
                    local_spine = set(spine_targets)
                if local_spine:
                    m_tap, c_tap, _ = self._search_two_subset_astar(
                        net_name=na,
                        source_nodes=src_u,
                        target_nodes=local_spine,
                        base_width_nm=base_w,
                        allow_soft_conflicts=allow_soft_conflicts,
                        present_penalty_factor=present_penalty_factor,
                        max_expansions=14000,
                    )
                    if m_tap is not None:
                        wtap, vtap, ttap = self._materialize_and_commit_moves(
                            na, m_tap, base_w, allow_soft_conflicts=allow_soft_conflicts
                        )
                        tap_spine = {n for n in (src_u | ttap) if _is_on_spine(n)}
                        if tap_spine & axis_conn:
                            wires.extend(wtap)
                            vias.extend(vtap)
                            connected_nodes |= src_u | ttap
                            conflicts |= c_tap
                            routed_via_local_spine = True
                        elif tap_spine:
                            m_spine, c_sp, _ = self._search_two_subset_astar(
                                net_name=na,
                                source_nodes=tap_spine,
                                target_nodes=axis_conn,
                                base_width_nm=base_w,
                                allow_soft_conflicts=allow_soft_conflicts,
                                present_penalty_factor=present_penalty_factor,
                                mirror_net_name=na,
                                pair_transform=xf,
                                max_expansions=40000,
                            )
                            if m_spine is not None:
                                m_spine_b = []
                                valid_sp = True
                                for u, v in m_spine:
                                    mu, mv = self.grid.transform_node(*u, xf), self.grid.transform_node(*v, xf)
                                    if mu is None or mv is None:
                                        valid_sp = False
                                        break
                                    m_spine_b.append((mu, mv))
                                wsp1, vsp1, tsp1 = self._materialize_and_commit_moves(
                                    na, m_spine, base_w, allow_soft_conflicts=allow_soft_conflicts
                                )
                                wires.extend(wtap)
                                vias.extend(vtap)
                                wires.extend(wsp1)
                                vias.extend(vsp1)
                                connected_nodes |= src_u | ttap | tsp1
                                if valid_sp and m_spine_b != m_spine:
                                    wsp2, vsp2, tsp2 = self._materialize_and_commit_moves(
                                        na, m_spine_b, base_w, allow_soft_conflicts=allow_soft_conflicts
                                    )
                                    wires.extend(wsp2)
                                    vias.extend(vsp2)
                                    connected_nodes |= tsp2
                                conflicts |= c_tap | c_sp
                                routed_via_local_spine = True
                        if not routed_via_local_spine:
                            # Rollback local tap commit before standard direct fallback
                            self.drc.clear_net(na)
                            if self.parasitic_field is not None:
                                self.parasitic_field.clear_net(na)
                            for rw in wires:
                                self._commit_net_wire(na, rw)
                            for rv in vias:
                                self._commit_net_via(na, rv)

            if routed_via_local_spine:
                continue

            tgt = axis_conn if axis_conn else connected_nodes
            m_u, c_u, _ = self._search_two_subset_astar(
                net_name=na,
                source_nodes=src_u,
                target_nodes=tgt,
                base_width_nm=base_w,
                allow_soft_conflicts=allow_soft_conflicts,
                present_penalty_factor=present_penalty_factor,
                max_expansions=40000,
            )
            if m_u is None and tgt is not connected_nodes:
                m_u, c_u, _ = self._search_two_subset_astar(
                    net_name=na,
                    source_nodes=src_u,
                    target_nodes=connected_nodes,
                    base_width_nm=base_w,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                    max_expansions=40000,
                )
            if m_u is None:
                self._clear_unit((1, na, None))
                return self._route_single_net(
                    na,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                )
            wu, vu, tu = self._materialize_and_commit_moves(
                na, m_u, base_w, allow_soft_conflicts=allow_soft_conflicts
            )
            wires.extend(wu)
            vias.extend(vu)
            connected_nodes |= src_u | tu
            conflicts |= c_u

        for node_xyz in connected_nodes:
            if conflicts:
                self.history_map[node_xyz] = self.history_map.get(node_xyz, 0.0) + 0.5

        self.db.routed_wires[na] = coalesce_wires(wires)
        self.db.routed_vias[na] = deduplicate_vias(vias, self.rules)
        self._resync_drc_net(na)
        self._resync_parasitic_net(na)
        return (True, conflicts, None)

    def _route_symmetric_pair(
        self,
        spec: SymmetricNetSpec,
        *,
        allow_soft_conflicts: bool = False,
        present_penalty_factor: float = 1.5,
    ) -> Tuple[bool, Set[str], Optional[str]]:
        """Route a symmetric net pair `(net_a, net_b)` using v2 matched operators or mirror lockstep."""
        if self.match_mode == "none":
            if spec.is_self_symmetric:
                return self._route_single_net(
                    spec.net_a,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                )
            ok_a, conf_a, err_a = self._route_single_net(
                spec.net_a, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor
            )
            ok_b, conf_b, err_b = self._route_single_net(
                spec.net_b, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor
            )
            return (ok_a and ok_b, conf_a | conf_b, err_a or err_b)

        if spec.is_self_symmetric:
            return self._route_self_symmetric_net(
                spec,
                allow_soft_conflicts=allow_soft_conflicts,
                present_penalty_factor=present_penalty_factor,
            )

        transform = spec.transform
        if transform is None and self.sym_plan.axis is not None:
            transform = self.sym_plan.axis.to_transform()
        if transform is None:
            ok_a, conf_a, err_a = self._route_single_net(
                spec.net_a, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor
            )
            ok_b, conf_b, err_b = self._route_single_net(
                spec.net_b, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor
            )
            return (ok_a and ok_b, conf_a | conf_b, err_a or err_b)

        if self.match_mode == "electrical-coupled" and is_cross_coupled_pair(self.db, spec, transform):
            res_4col = route_cross_coupled_four_column(
                self,
                spec,
                transform,
                allow_soft_conflicts=allow_soft_conflicts,
                present_penalty_factor=present_penalty_factor,
            )
            if res_4col is not None and res_4col[0]:
                return res_4col

        return route_transform_matched_pair(
            self,
            spec,
            transform,
            allow_soft_conflicts=allow_soft_conflicts,
            present_penalty_factor=present_penalty_factor,
        )

    def _compute_symmetry_ratio(self, net_a: str, net_b: str) -> float:
        """Compute exact geometric overlap ratio in `[0.0, 1.0]` under `PairTransform` or `SymmetryAxis`."""
        spec = self.sym_plan.paired_net_lookup.get(net_a)
        xform: Optional[PairTransform] = None
        if spec is not None and spec.transform is not None:
            xform = spec.transform if spec.net_a == net_a else spec.transform.inverted()
        elif self.sym_plan.axis is not None:
            xform = self.sym_plan.axis.to_transform()
        if xform is None:
            return 0.0
        wa = self.db.routed_wires.get(net_a, [])
        wb = self.db.routed_wires.get(net_b, [])
        if not wa and not wb:
            return 1.0
        if not wa or not wb:
            return 0.0

        wb_by_layer: Dict[str, List[Box]] = {}
        for w in wb:
            wb_by_layer.setdefault(w.layer_name, []).append(w.box)

        matched_area = 0
        total_area = 0
        for w in wa:
            w_area = max(1, w.box.area)
            total_area += w_area
            rb = xform.apply_box(w.box)
            ovl = 0
            for b2 in wb_by_layer.get(w.layer_name, ()):
                ox = max(0, min(rb.xmax, b2.xmax) - max(rb.xmin, b2.xmin))
                oy = max(0, min(rb.ymax, b2.ymax) - max(rb.ymin, b2.ymin))
                ovl += ox * oy
            matched_area += min(w_area, ovl)
        return float(matched_area) / float(max(1, total_area))

    def _generate_lvs_labels(self) -> None:
        """Emit GDSII TEXT labels for `lvs_pins` (ports + IO stripes) matching PANDA convention."""
        from .gds_io import GdsText

        labels: List[GdsText] = []
        target_names = self.config.lvs_pins if self.config.lvs_pins else [
            n.name for n in self.db.nets.values() if n.is_external_port
        ]
        for raw_port in target_names:
            net_name = self.db.resolve_net_name(raw_port)
            if net_name not in self.db.nets:
                continue
            pins = self.db.net_pins(net_name)
            # Prefer IO stripe if present, else first device pin shape, else first routed wire
            chosen_pos: Optional[Tuple[int, int]] = None
            chosen_metal_gds: int = self.rules.layer_map.get("M1", 31)

            io_pins = [p for p in pins if p.is_io and p.shapes]
            if io_pins:
                sh = io_pins[0].shapes[0]
                chosen_pos = sh.box.center
                chosen_metal_gds = sh.gds_layer
            elif pins and pins[0].shapes:
                sh = pins[0].shapes[0]
                chosen_pos = sh.box.center
                chosen_metal_gds = sh.gds_layer
            elif self.db.routed_wires.get(net_name):
                rw = self.db.routed_wires[net_name][0]
                chosen_pos = rw.box.center
                chosen_metal_gds = rw.gds_layer

            if chosen_pos is not None:
                tlayer = self.rules.text_layer_for_metal(chosen_metal_gds)
                labels.append(
                    GdsText(
                        layer=tlayer,
                        texttype=0,
                        position=chosen_pos,
                        string=raw_port,
                    )
                )
        self.db.lvs_labels = labels

    def _unit_net_names(self, unit: Tuple[int, str, Optional[SymmetricNetSpec]]) -> Tuple[str, ...]:
        _, nname, spec = unit
        if spec is not None and not spec.is_self_symmetric:
            return (spec.net_a, spec.net_b)
        return (nname,)

    def _clear_unit(self, unit: Tuple[int, str, Optional[SymmetricNetSpec]]) -> None:
        for nn in self._unit_net_names(unit):
            self.drc.clear_net(nn)
            if self.parasitic_field is not None:
                self.parasitic_field.clear_net(nn)
            self.db.routed_wires[nn] = []
            self.db.routed_vias[nn] = []

    def _coupling_mismatch_units(
        self,
        units: Sequence[Tuple[int, str, Optional[SymmetricNetSpec]]],
        net_to_unit_idx: Dict[str, int],
        cap_tol_ff: float = 0.10,
        coup_tol_ff: float = 0.05,
    ) -> Tuple[Set[int], float]:
        """Identify symmetric pairs whose electrical capacitance / aggressor coupling exceeds tolerance."""
        if self.parasitic_field is None or self.match_mode != "electrical-coupled":
            return (set(), 0.0)
        bad_units: Set[int] = set()
        total_score = 0.0
        for u_idx, unit in enumerate(units):
            _, _nname, spec = unit
            if spec is None or spec.is_self_symmetric:
                continue
            pa = self.parasitic_field.extract_net_parasitics(spec.net_a)
            pb = self.parasitic_field.extract_net_parasitics(spec.net_b)
            dc = abs(pa.c_total_ff - pb.c_total_ff)
            dk = abs(pa.k_clk_ff - pb.k_clk_ff)
            all_vlayers = set(pa.via_counts_by_layer.keys()) | set(pb.via_counts_by_layer.keys())
            dv = sum(
                abs(pa.via_counts_by_layer.get(v, 0) - pb.via_counts_by_layer.get(v, 0))
                for v in all_vlayers
            )
            total_score += dc + 2.0 * dk + 0.05 * dv
            if dc > cap_tol_ff + 1e-9 or dk > coup_tol_ff + 1e-9 or dv > 0:
                bad_units.add(u_idx)
                overflow_c = max(0.0, dc - cap_tol_ff) / max(1e-6, cap_tol_ff)
                overflow_k = max(0.0, dk - coup_tol_ff) / max(1e-6, coup_tol_ff)
                overflow_ratio = max(overflow_c, overflow_k, 0.5 if dv > 0 else 0.0)
                inc = min(5.0, max(0.25, overflow_ratio))
                # Penalize all grid points covered by the mismatched net's wires proportionally to overflow
                if dk > coup_tol_ff + 1e-9:
                    worse_net = spec.net_a if pa.k_clk_ff >= pb.k_clk_ff else spec.net_b
                else:
                    worse_net = spec.net_a if pa.c_total_ff >= pb.c_total_ff else spec.net_b
                for rw in self.db.routed_wires.get(worse_net, ()):
                    iz = self.grid.layer_to_iz.get(rw.layer_name)
                    if iz is None:
                        continue
                    ix0 = bisect.bisect_left(self.grid.xs, rw.box.xmin)
                    ix1 = bisect.bisect_right(self.grid.xs, rw.box.xmax) - 1
                    iy0 = bisect.bisect_left(self.grid.ys, rw.box.ymin)
                    iy1 = bisect.bisect_right(self.grid.ys, rw.box.ymax) - 1
                    if ix0 <= ix1 and iy0 <= iy1:
                        for ix in range(ix0, ix1 + 1):
                            for iy in range(iy0, iy1 + 1):
                                self.coup_hist[(ix, iy, iz)] = self.coup_hist.get((ix, iy, iz), 0.0) + inc
                    else:
                        ix = self.grid.nearest_ix(rw.box.center[0])
                        iy = self.grid.nearest_iy(rw.box.center[1])
                        self.coup_hist[(ix, iy, iz)] = self.coup_hist.get((ix, iy, iz), 0.0) + inc
        return (bad_units, total_score)

    def _snapshot_routing_state(self) -> Tuple[Dict[str, List[RoutedWire]], Dict[str, List[RoutedVia]]]:
        return (
            {k: list(v) for k, v in self.db.routed_wires.items()},
            {k: list(v) for k, v in self.db.routed_vias.items()},
        )

    def _restore_routing_state(
        self,
        snap: Tuple[Dict[str, List[RoutedWire]], Dict[str, List[RoutedVia]]],
    ) -> None:
        wires_snap, vias_snap = snap
        for nn in list(self.db.nets.keys()):
            self.drc.clear_net(nn)
            if self.parasitic_field is not None:
                self.parasitic_field.clear_net(nn)
        self.db.routed_wires = {k: list(v) for k, v in wires_snap.items()}
        self.db.routed_vias = {k: list(v) for k, v in vias_snap.items()}
        for nn, wlist in self.db.routed_wires.items():
            for rw in wlist:
                self._commit_net_wire(nn, rw)
        for nn, vlist in self.db.routed_vias.items():
            for rv in vlist:
                self._commit_net_via(nn, rv)

    def _route_unit(
        self,
        unit: Tuple[int, str, Optional[SymmetricNetSpec]],
        *,
        allow_soft_conflicts: bool,
        present_penalty_factor: float = 1.5,
    ) -> Tuple[bool, Set[str], Optional[str]]:
        _, nname, spec = unit
        if spec is not None:
            return self._route_symmetric_pair(
                spec,
                allow_soft_conflicts=allow_soft_conflicts,
                present_penalty_factor=present_penalty_factor,
            )
        return self._route_single_net(
            nname,
            allow_soft_conflicts=allow_soft_conflicts,
            present_penalty_factor=present_penalty_factor,
        )

    def route_all(self) -> RoutingRunSummary:
        """Execute Phase 1 (OARSMT + LP Wire Sizing + Symmetry + CP-SAT Pin Access) and Phase 2 (Atomic PathFinder)."""
        multi_pin_nets: List[str] = []
        single_pin_ports: List[str] = []

        for net_name, net in self.db.nets.items():
            if net_name not in self.steiner_trees or net_name not in self.wire_sizing:
                self._prepare_net_sizing(net)
            comps: List[TargetComponent] = []
            for p in self.db.net_pins(net_name):
                comps.extend(extract_pin_target_components(p, self.grid, pin_access_mode=self.pin_access_mode))
            if len(comps) >= 2:
                multi_pin_nets.append(net_name)
            elif net.is_external_port or net_name in self.config.lvs_pins:
                single_pin_ports.append(net_name)

        # Build ordered atomic routing units:
        # 0. Symmetric differential pairs `(net_a, net_b)`
        # 1. Self-symmetric internal/clock nets (`clk`, `net0`, `net2`)
        # 2. Remaining signal nets
        # 3. Power/Ground IO nets (`VDD`, `VSS`) (or -1 in `panda-compat`)
        units: List[Tuple[int, str, Optional[SymmetricNetSpec]]] = []
        handled = set()
        for spec in self.sym_plan.net_specs:
            if not spec.is_self_symmetric and spec.net_a in multi_pin_nets and spec.net_b in multi_pin_nets:
                if spec.net_a not in handled and spec.net_b not in handled:
                    handled.add(spec.net_a)
                    handled.add(spec.net_b)
                    units.append((0, spec.net_a, spec))
            elif spec.is_self_symmetric and spec.net_a in multi_pin_nets:
                if spec.net_a not in handled:
                    handled.add(spec.net_a)
                    units.append((1, spec.net_a, spec))

        for nname in multi_pin_nets:
            if nname in handled:
                continue
            handled.add(nname)
            if self.rules.rule_mode == "panda-compat":
                tier = -1 if self.db.nets[nname].is_io else 2
            else:
                tier = 3 if self.db.nets[nname].is_io else 2
            units.append((tier, nname, None))

        def _unit_sort_key(item: Tuple[int, str, Optional[SymmetricNetSpec]]) -> Tuple[int, float, float, int, int, str]:
            tier, nname, _spec = item
            unames = self._unit_net_names(item)
            is_io_unit = any(self.db.nets[nn].is_io for nn in unames if nn in self.db.nets)
            io_group = (0 if is_io_unit else 1) if self.rules.rule_mode == "panda-compat" else (1 if is_io_unit else 0)
            max_w = max(
                (max(self.db.nets[nn].weight_c, self.db.nets[nn].weight_r) for nn in unames if nn in self.db.nets),
                default=1.0,
            )
            sum_w = sum(
                (self.db.nets[nn].weight_c + self.db.nets[nn].weight_r for nn in unames if nn in self.db.nets),
                0.0,
            )
            wl = self.steiner_trees[nname].total_wl_nm if nname in self.steiner_trees else 0
            return (io_group, -round(max_w, 6), -round(sum_w, 6), tier, wl, nname)

        units.sort(key=_unit_sort_key)

        net_to_unit_idx: Dict[str, int] = {}
        for u_idx, unit in enumerate(units):
            for nn in self._unit_net_names(unit):
                net_to_unit_idx[nn] = u_idx

        if (
            not self.config.max_iterations_explicit
            and (self.rules.rule_mode == "pdk-accurate" or self.match_mode == "electrical-coupled")
        ):
            max_iters = max(6, self.config.max_iterations)
        else:
            max_iters = max(1, self.config.max_iterations)
        net_status: Dict[str, Tuple[bool, Optional[str]]] = {}

        # Iteration 1: Clean hard-DRC pass
        failed_units: Set[int] = set()
        for u_idx, unit in enumerate(units):
            ok, _conf, err = self._route_unit(unit, allow_soft_conflicts=False)
            for nn in self._unit_net_names(unit):
                net_status[nn] = (ok, err)
            if not ok:
                failed_units.add(u_idx)

        iterations_used = 1
        best_clean_snap: Optional[Tuple[Dict[str, List[RoutedWire]], Dict[str, List[RoutedVia]]]] = None
        best_mismatch_score = float("inf")
        if not failed_units:
            best_clean_snap = self._snapshot_routing_state()
            _, best_mismatch_score = self._coupling_mismatch_units(units, net_to_unit_idx)

        # Atomic unit-preserving PathFinder negotiated-congestion + coupling-overflow rip-up & reroute
        for it in range(2, max_iters + 1):
            coup_bad_units: Set[int] = set()
            if not failed_units:
                coup_bad_units, cur_score = self._coupling_mismatch_units(units, net_to_unit_idx)
                if not coup_bad_units:
                    break
                if it > 3 and cur_score >= best_mismatch_score - 1e-6:
                    # Converged on coupling optimization
                    break

            rip_targets = failed_units if failed_units else coup_bad_units
            iterations_used = it
            present_factor = 1.0 + 0.8 * (it - 1)
            next_failed_units: Set[int] = set()

            for u_idx in sorted(rip_targets):
                unit = units[u_idx]
                self._clear_unit(unit)
                ok_soft, conf_nets, err_soft = self._route_unit(
                    unit,
                    allow_soft_conflicts=True if failed_units else False,
                    present_penalty_factor=present_factor,
                )
                blocker_units = {
                    net_to_unit_idx[bn] for bn in conf_nets if bn in net_to_unit_idx
                } - {u_idx}

                if ok_soft and (blocker_units or conf_nets):
                    # Rip unit and ALL blocking atomic units together, then reroute cleanly while keeping symmetry intact
                    self._clear_unit(unit)
                    for b_idx in blocker_units:
                        self._clear_unit(units[b_idx])

                    ok_clean, _, err_clean = self._route_unit(unit, allow_soft_conflicts=False)
                    for nn in self._unit_net_names(unit):
                        net_status[nn] = (ok_clean, err_clean)
                    if not ok_clean:
                        next_failed_units.add(u_idx)

                    for b_idx in sorted(blocker_units):
                        b_unit = units[b_idx]
                        ok_blk, _, err_blk = self._route_unit(b_unit, allow_soft_conflicts=False)
                        for nn in self._unit_net_names(b_unit):
                            net_status[nn] = (ok_blk, err_blk)
                        if not ok_blk:
                            next_failed_units.add(b_idx)
                else:
                    if not ok_soft:
                        self._clear_unit(unit)
                        next_failed_units.add(u_idx)
                    for nn in self._unit_net_names(unit):
                        net_status[nn] = (ok_soft, err_soft)

            if not next_failed_units:
                _, new_score = self._coupling_mismatch_units(units, net_to_unit_idx)
                if best_clean_snap is None or new_score < best_mismatch_score:
                    best_clean_snap = self._snapshot_routing_state()
                    best_mismatch_score = new_score
                elif not failed_units and new_score > best_mismatch_score + 1e-9:
                    self._restore_routing_state(best_clean_snap)
                    break
            elif best_clean_snap is not None and not failed_units:
                # Never regress from a fully routed DRC-clean solution during optional coupling tuning
                self._restore_routing_state(best_clean_snap)
                for nn in net_status:
                    net_status[nn] = (True, None)
                break

            failed_units = next_failed_units

        self._generate_lvs_labels()

        # Assemble run summary
        records: Dict[str, NetRouteRecord] = {}
        total_wires = 0
        total_vias = 0
        total_wl = 0
        routed_multi = 0

        for nname, net in sorted(self.db.nets.items()):
            pins = self.db.net_pins(nname)
            comps = []
            for p in pins:
                comps.extend(extract_pin_target_components(p, self.grid, pin_access_mode=self.pin_access_mode))

            wires = self.db.routed_wires.get(nname, [])
            vias = self.db.routed_vias.get(nname, [])
            wl = sum(max(w.box.width, w.box.height) for w in wires)
            total_wires += len(wires)
            total_vias += len(vias)
            total_wl += wl

            if len(comps) >= 2:
                ok, err = net_status.get(nname, (False, "not_attempted"))
                if ok:
                    routed_multi += 1
            else:
                ok, err = (True, None)

            sym_partner: Optional[str] = None
            sym_ratio = 0.0
            if nname in self.sym_plan.paired_net_lookup:
                sp = self.sym_plan.paired_net_lookup[nname]
                sym_partner = sp.net_b if sp.net_a == nname else sp.net_a
                sym_ratio = self._compute_symmetry_ratio(nname, sym_partner)

            records[nname] = NetRouteRecord(
                net_name=nname,
                routed=ok,
                num_logical_pins=len(pins),
                num_target_components=len(comps),
                connected_components=len(comps) if ok else 0,
                wire_count=len(wires),
                via_count=len(vias),
                wirelength_nm=wl,
                sized_width_nm=self.db.net_width_by_name.get(nname, 0),
                symmetric_partner=sym_partner,
                symmetry_ratio=sym_ratio,
                failure_reason=None if ok else err,
                weight_c=float(net.weight_c),
                weight_r=float(net.weight_r),
                is_aggressor=bool(net.is_aggressor),
            )

        return RoutingRunSummary(
            rule_mode=self.rules.rule_mode,
            iterations_used=iterations_used,
            multi_pin_nets_total=len(multi_pin_nets),
            multi_pin_nets_routed=routed_multi,
            single_pin_ports_labeled=len(single_pin_ports),
            total_wires=total_wires,
            total_vias=total_vias,
            total_wirelength_nm=total_wl,
            net_records=records,
        )
