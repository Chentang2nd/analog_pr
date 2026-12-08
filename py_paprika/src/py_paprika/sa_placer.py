"""Simulated Annealing Placer (`SAPlace`) over `HB*-Tree` & Symmetry Islands.

Implements all 9 native `Paprika` perturbation actions (`0..8`) documented in `SA_ACTIONS.md`,
including defensive empty-pool guards for `0 (swap_external)` and `1 (move_external)` so all-grouped
circuits never dereference an empty `external_nodes_index_`.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .chain_builder import ChainPlan, ChainRow, ChainSlot, generate_candidate_chain_plans
from .cluster_macro import (
    compute_all_env_signatures,
    compute_bsim4_net_junction_cap_ff,
    compute_pair_env_distance,
    infer_pair_transform,
)
from .db import Box, DummyInstance, PlaceHierDB, mirror_partner_orientation
from .hb_tree import CONTOUR_BOTTOM, CONTOUR_LEFT, CONTOUR_RIGHT, CONTOUR_TOP, HBStarTree, SymmetryIsland
from .post_place import synthesize_nwells

ACTION_NAMES: Dict[int, str] = {
    0: "swap_external",
    1: "move_external",
    2: "swap_island",
    3: "move_island",
    4: "rerote",
    5: "resize",
    6: "swap_hierarchy",
    7: "swap_island_normal",
    8: "move_island_normal",
}


@dataclass
class SAPlacementReport:
    """Telemetry from `SAPlace.run()`."""

    initial_cost: float
    best_cost: float
    initial_hpwl_nm: int
    best_hpwl_nm: int
    best_area_um2: float
    temperature_steps: int
    total_moves: int
    accepted_moves: int
    noop_moves: int
    action_attempts: Dict[str, int] = field(default_factory=dict)
    action_accepts: Dict[str, int] = field(default_factory=dict)


class SAPlacer:
    """Simulated Annealing engine operating on `HBStarTree`."""

    def __init__(
        self,
        db: PlaceHierDB,
        hb_tree: HBStarTree,
        seed: Optional[int] = None,
        actions: Optional[Sequence[int]] = None,
        adaptive: bool = True,
    ) -> None:
        self.db = db
        self.hb_tree = hb_tree
        self.adaptive = bool(adaptive)
        cfg = db.shared_cfg
        self.seed = cfg.sa_seed if seed is None else int(seed)
        self.rng = random.Random(self.seed)
        if actions is not None:
            self.actions = [int(a) for a in actions if int(a) in ACTION_NAMES] or [2, 4, 6, 7]
        else:
            raw_actions = [int(a) for a in cfg.sa_actions if int(a) in ACTION_NAMES]
            if self.adaptive:
                merged = list(dict.fromkeys(raw_actions + [2, 3, 4, 6, 7, 8]))
                if any(len(inst.variants) > 1 for inst in db.instances.values()) and 5 not in merged:
                    merged.append(5)
                if hb_tree.external_nodes_index_:
                    for ea in (0, 1):
                        if ea not in merged:
                            merged.append(ea)
                self.actions = merged
            else:
                self.actions = raw_actions or [2, 4, 6, 7]

        # Reference normalization constants computed on initial packing
        self.hb_tree.pack()
        init_bb = self.db.compute_core_bbox()
        self._norm_area = max(1.0, float(init_bb.area))
        self._norm_hpwl = max(1.0, float(self.compute_hpwl_nm()))
        self._norm_whpwl = max(1.0, float(self.compute_weighted_hpwl_nm()))

    def _compute_port_centers(self) -> Dict[Tuple[str, str], Tuple[int, int]]:
        inst_port_centers: Dict[Tuple[str, str], Tuple[int, int]] = {}
        for iname, inst in self.db.instances.items():
            pboxes = inst.transformed_port_boxes()
            icx, icy = inst.bbox.center
            for plabel, _ in inst.ports_by_index:
                shapes = pboxes.get(plabel, [])
                if shapes:
                    xs = [s[2].center[0] for s in shapes]
                    ys = [s[2].center[1] for s in shapes]
                    inst_port_centers[(iname, plabel)] = (sum(xs) // len(xs), sum(ys) // len(ys))
                else:
                    inst_port_centers[(iname, plabel)] = (icx, icy)
        return inst_port_centers

    def compute_hpwl_nm(self) -> int:
        """Compute exact port-shape-aware Half-Perimeter Wirelength (`HPWL`) across signal nets."""
        inst_port_centers = self._compute_port_centers()
        total_hpwl = 0
        for net in self.db.nets.values():
            if net.is_power or net.is_ground:
                continue
            if len(net.pin_indices) < 2:
                continue
            xs: List[int] = []
            ys: List[int] = []
            for pidx in net.pin_indices:
                pin = self.db.pins[pidx]
                px, py = inst_port_centers[(pin.instance_name, pin.port_name)]
                xs.append(px)
                ys.append(py)
            total_hpwl += (max(xs) - min(xs)) + (max(ys) - min(ys))
        return total_hpwl

    def compute_weighted_hpwl_nm(self) -> float:
        """Compute electrical-sensitivity-weighted port-shape-aware HPWL across signal nets."""
        inst_port_centers = self._compute_port_centers()
        total_whpwl = 0.0
        for net in self.db.nets.values():
            if net.is_power or net.is_ground:
                continue
            if len(net.pin_indices) < 2:
                continue
            w = float(net.weight) if net.weight > 0.0 else 0.0
            if w <= 0.0:
                continue
            xs: List[int] = []
            ys: List[int] = []
            for pidx in net.pin_indices:
                pin = self.db.pins[pidx]
                px, py = inst_port_centers[(pin.instance_name, pin.port_name)]
                xs.append(px)
                ys.append(py)
            total_whpwl += w * float((max(xs) - min(xs)) + (max(ys) - min(ys)))
        return total_whpwl

    def compute_well_violation_nm2(self) -> int:
        """Measure any NMOS OD intersection with the contiguous PMOS NWELL bounding box."""
        nw_od = self.db.rules.nw_od_nm
        pmos_boxes: List[Box] = []
        nmos_od_boxes: List[Box] = []
        for inst in self.db.instances.values():
            if self.db.rules.is_pmos(inst.model_name):
                ods = inst.transformed_od_boxes()
                nws = inst.transformed_nw_boxes()
                for b in ods:
                    pmos_boxes.append(b.expanded(nw_od))
                for b in nws:
                    pmos_boxes.append(b)
            elif self.db.rules.is_nmos(inst.model_name):
                nmos_od_boxes.extend(inst.transformed_od_boxes())

        if not pmos_boxes or not nmos_od_boxes:
            return 0
        merged_nw = Box(
            min(b.xmin for b in pmos_boxes),
            min(b.ymin for b in pmos_boxes),
            max(b.xmax for b in pmos_boxes),
            max(b.ymax for b in pmos_boxes),
        )
        viol = 0
        for nb in nmos_od_boxes:
            viol += merged_nw.overlap_area(nb)
        return viol

    def compute_rail_affinity_penalty(self) -> float:
        """Encourage PMOS devices toward upper VDD stripe and NMOS devices toward lower VSS stripe."""
        bb = self.db.compute_core_bbox()
        span_y = max(1, bb.height)
        pen = 0.0
        count = 0
        for inst in self.db.instances.values():
            _, cy = inst.bbox.center
            rel_y = (cy - bb.ymin) / float(span_y)  # 0 at bottom (VSS), 1 at top (VDD)
            if self.db.rules.is_pmos(inst.model_name):
                pen += (1.0 - rel_y)
                count += 1
            elif self.db.rules.is_nmos(inst.model_name):
                pen += rel_y
                count += 1
        return pen / max(1, count)

    def evaluate_cost(self) -> float:
        """Composite analog floorplan objective: weighted HPWL + Area + AspectRatio + Well + Rail."""
        bb = self.db.compute_core_bbox()
        whpwl = float(self.compute_weighted_hpwl_nm())
        area = float(max(1, bb.area))
        w = max(1.0, float(bb.width))
        h = max(1.0, float(bb.height))
        ratio = max(w / h, h / w)
        aspect_pen = max(0.0, ratio - 1.35) ** 2
        well_viol = float(self.compute_well_violation_nm2()) / max(1.0, self._norm_area * 0.01)
        rail_pen = self.compute_rail_affinity_penalty()

        return (
            0.50 * (whpwl / self._norm_whpwl)
            + 0.30 * (area / self._norm_area)
            + 0.12 * aspect_pen
            + 0.08 * rail_pen
            + 5.0 * well_viol
        )

    # ------------------------------------------------------------------
    # 9 Perturbation Actions (0..8) from native `Paprika::SAPlace`
    # ------------------------------------------------------------------

    def _act_0_swap_external(self) -> bool:
        """Action 0 (`swap_external`): Swap two ungrouped external nodes. Safe no-op if `< 2`."""
        ext_slots = [idx for idx, (kind, _) in enumerate(self.hb_tree.top_nodes) if kind == "external"]
        if len(ext_slots) < 2:
            return False
        a, b = self.rng.sample(ext_slots, 2)
        self.hb_tree.top_nodes[a], self.hb_tree.top_nodes[b] = (
            self.hb_tree.top_nodes[b],
            self.hb_tree.top_nodes[a],
        )
        return True

    def _act_1_move_external(self) -> bool:
        """Action 1 (`move_external`): Delete & reinsert an external B*-Tree node. Safe no-op if empty."""
        ext_slots = [idx for idx, (kind, _) in enumerate(self.hb_tree.top_nodes) if kind == "external"]
        if not ext_slots or len(self.hb_tree.top_nodes) < 2:
            return False
        u = self.rng.choice(ext_slots)
        return self._delete_and_reinsert_top_node(u)

    def _act_2_swap_island(self) -> bool:
        """Action 2 (`swap_island`): Swap two ASF-B*-Tree nodes inside a `SymmetryIsland`."""
        candidates = [isl for isl in self.hb_tree.islands if len(isl.asf_nodes) >= 2]
        if not candidates:
            return False
        isl = self.rng.choice(candidates)
        a, b = self.rng.sample(range(len(isl.asf_nodes)), 2)
        isl.asf_nodes[a], isl.asf_nodes[b] = isl.asf_nodes[b], isl.asf_nodes[a]
        isl.asf_nodes[a].node_id = a
        isl.asf_nodes[b].node_id = b
        return True

    def _act_3_move_island(self) -> bool:
        """Action 3 (`move_island`): Delete and reinsert a node inside an island's `ASF-B*-Tree`."""
        candidates = [isl for isl in self.hb_tree.islands if len(isl.asf_nodes) >= 2]
        if not candidates:
            return False
        isl = self.rng.choice(candidates)
        u = self.rng.randrange(len(isl.asf_nodes))
        return self._delete_and_reinsert_asf_node(isl, u)

    def _act_4_rerote(self) -> bool:
        """Action 4 (`rerote`): Rotate/mirror a device while preserving exact partner symmetry."""
        vertical = self.db.shared_cfg.symisland_is_vertical
        # Prefer upright rotations {0, 180} with occasional {90, 270} exploration
        rot_choices = [0, 180, 90, 270]
        # Collect manipulable units: symmetric pairs, normal nodes, external nodes
        units: List[Tuple[str, Optional[str], bool]] = []
        for isl in self.hb_tree.islands:
            for node in isl.asf_nodes:
                units.append((node.left_inst, None if node.is_self_symmetric else node.right_inst, node.is_self_symmetric))
            for nname in isl.normal_nodes:
                units.append((nname, None, True))
        for ename in self.hb_tree.external_nodes_index_:
            units.append((ename, None, False))

        if not units:
            return False
        left_name, right_name, is_self = self.rng.choice(units)
        li = self.db.instances[left_name]
        if right_name is not None:
            new_rot = self.rng.choice(rot_choices)
            new_mir = self.rng.choice([0, 1])
            if new_rot == li.rotate_time and new_mir == li.mirror_flag:
                new_mir = 1 - new_mir
            li.rotate_time = new_rot
            li.mirror_flag = new_mir
            ri = self.db.instances[right_name]
            r_rot, r_mir = mirror_partner_orientation(new_rot, new_mir, vertical)
            ri.rotate_time = r_rot
            ri.mirror_flag = r_mir
            return True
        if is_self:
            # Spine/normal devices stay upright/flipped (`0` or `180`) for compact axis centering
            new_rot = self.rng.choice([0, 180])
            new_mir = self.rng.choice([0, 1])
            if new_rot == li.rotate_time and new_mir == li.mirror_flag:
                new_rot = 180 - new_rot
            li.rotate_time = new_rot
            li.mirror_flag = new_mir
            return True
        new_rot = self.rng.choice(rot_choices)
        new_mir = self.rng.choice([0, 1])
        li.rotate_time = new_rot
        li.mirror_flag = new_mir
        return True

    def _act_5_resize(self) -> bool:
        """Action 5 (`resize`): Switch PCell aspect-ratio variant (`variant_idx`) if multi-variant."""
        vertical = self.db.shared_cfg.symisland_is_vertical
        multi_units: List[Tuple[str, Optional[str]]] = []
        paired_seen = set()
        for isl in self.hb_tree.islands:
            for node in isl.asf_nodes:
                paired_seen.add(node.left_inst)
                paired_seen.add(node.right_inst)
                li = self.db.instances[node.left_inst]
                if len(li.variants) > 1:
                    multi_units.append((node.left_inst, None if node.is_self_symmetric else node.right_inst))
        for iname, inst in self.db.instances.items():
            if iname not in paired_seen and len(inst.variants) > 1:
                multi_units.append((iname, None))

        if not multi_units:
            return False
        lname, rname = self.rng.choice(multi_units)
        li = self.db.instances[lname]
        other_indices = [k for k in range(len(li.variants)) if k != li.variant_idx]
        if not other_indices:
            return False
        chosen = self.rng.choice(other_indices)
        li.set_variant(chosen, self.db.pins)
        if rname is not None:
            ri = self.db.instances[rname]
            if chosen < len(ri.variants):
                ri.set_variant(chosen, self.db.pins)
            r_rot, r_mir = mirror_partner_orientation(li.rotate_time, li.mirror_flag, vertical)
            ri.rotate_time = r_rot
            ri.mirror_flag = r_mir
        return True

    def _act_6_swap_hierarchy(self) -> bool:
        """Action 6 (`swap_hierarchy`): Swap two hierarchy B*-Tree blocks (or ASF child branches if 1 island)."""
        if len(self.hb_tree.top_nodes) >= 2:
            a, b = self.rng.sample(range(len(self.hb_tree.top_nodes)), 2)
            self.hb_tree.top_nodes[a], self.hb_tree.top_nodes[b] = (
                self.hb_tree.top_nodes[b],
                self.hb_tree.top_nodes[a],
            )
            return True
        # Single-island hierarchy fallback: swap left/right child subtrees of a random ASF node
        candidates = [isl for isl in self.hb_tree.islands if len(isl.asf_nodes) >= 2]
        if not candidates:
            return False
        isl = self.rng.choice(candidates)
        parents_with_children = [
            nid
            for nid in range(len(isl.asf_nodes))
            if isl.left_child.get(nid) is not None or isl.right_child.get(nid) is not None
        ]
        if not parents_with_children:
            return False
        p = self.rng.choice(parents_with_children)
        isl.left_child[p], isl.right_child[p] = isl.right_child.get(p), isl.left_child.get(p)
        return True

    def _act_7_swap_island_normal(self) -> bool:
        """Action 7 (`swap_island_normal`): Swap two `normal` devices across/within contour groups."""
        candidates = [isl for isl in self.hb_tree.islands if len(isl.normal_nodes) >= 2]
        if not candidates:
            return False
        isl = self.rng.choice(candidates)
        locs: List[Tuple[int, int]] = []
        for g in (CONTOUR_TOP, CONTOUR_BOTTOM, CONTOUR_RIGHT, CONTOUR_LEFT):
            for idx in range(len(isl.contour_groups[g])):
                locs.append((g, idx))
        if len(locs) < 2:
            return False
        (g1, i1), (g2, i2) = self.rng.sample(locs, 2)
        v1 = isl.contour_groups[g1][i1]
        v2 = isl.contour_groups[g2][i2]
        isl.contour_groups[g1][i1] = v2
        isl.contour_groups[g2][i2] = v1
        return True

    def _act_8_move_island_normal(self) -> bool:
        """Action 8 (`move_island_normal`): Move a `normal` device to another contour group (`0..3`)."""
        candidates = [isl for isl in self.hb_tree.islands if len(isl.normal_nodes) >= 1]
        if not candidates:
            return False
        isl = self.rng.choice(candidates)
        non_empty_groups = [g for g in (0, 1, 2, 3) if isl.contour_groups[g]]
        if not non_empty_groups:
            return False
        src_g = self.rng.choice(non_empty_groups)
        src_i = self.rng.randrange(len(isl.contour_groups[src_g]))
        nname = isl.contour_groups[src_g].pop(src_i)
        other_groups = [g for g in (0, 1, 2, 3) if g != src_g]
        dst_g = self.rng.choice(other_groups)
        ins_pos = self.rng.randint(0, len(isl.contour_groups[dst_g]))
        isl.contour_groups[dst_g].insert(ins_pos, nname)
        return True

    # ------------------------------------------------------------------
    # B*-Tree Delete & Reinsert Helpers
    # ------------------------------------------------------------------

    def _delete_and_reinsert_asf_node(self, isl: SymmetryIsland, u: int) -> bool:
        if len(isl.asf_nodes) < 2 or isl.root_id is None:
            return False
        # Promote children until `u` is a leaf, then detach `u` and reattach to a random target
        while isl.left_child.get(u) is not None or isl.right_child.get(u) is not None:
            lc = isl.left_child.get(u)
            rc = isl.right_child.get(u)
            child = lc if (lc is not None and (rc is None or self.rng.random() < 0.5)) else rc
            assert child is not None
            self._swap_parent_child_asf(isl, u, child)

        pu = isl.parent.get(u)
        if pu is not None:
            if isl.left_child.get(pu) == u:
                isl.left_child[pu] = None
            elif isl.right_child.get(pu) == u:
                isl.right_child[pu] = None
        isl.parent[u] = None

        others = [nid for nid in range(len(isl.asf_nodes)) if nid != u]
        target = self.rng.choice(others)
        use_left = self.rng.random() < 0.5
        if use_left:
            old_c = isl.left_child.get(target)
            isl.left_child[target] = u
            isl.parent[u] = target
            if old_c is not None:
                isl.left_child[u] = old_c
                isl.parent[old_c] = u
        else:
            old_c = isl.right_child.get(target)
            isl.right_child[target] = u
            isl.parent[u] = target
            if old_c is not None:
                isl.right_child[u] = old_c
                isl.parent[old_c] = u
        return isl.validate_tree()

    @staticmethod
    def _swap_parent_child_asf(isl: SymmetryIsland, p: int, c: int) -> None:
        gp = isl.parent.get(p)
        p_lc = isl.left_child.get(p)
        p_rc = isl.right_child.get(p)
        c_lc = isl.left_child.get(c)
        c_rc = isl.right_child.get(c)

        if gp is None:
            isl.root_id = c
        else:
            if isl.left_child.get(gp) == p:
                isl.left_child[gp] = c
            else:
                isl.right_child[gp] = c
        isl.parent[c] = gp
        isl.parent[p] = c

        if p_lc == c:
            isl.left_child[c] = p
            isl.right_child[c] = p_rc
            if p_rc is not None:
                isl.parent[p_rc] = c
        else:
            isl.right_child[c] = p
            isl.left_child[c] = p_lc
            if p_lc is not None:
                isl.parent[p_lc] = c

        isl.left_child[p] = c_lc
        isl.right_child[p] = c_rc
        if c_lc is not None:
            isl.parent[c_lc] = p
        if c_rc is not None:
            isl.parent[c_rc] = p

    def _delete_and_reinsert_top_node(self, u: int) -> bool:
        if len(self.hb_tree.top_nodes) < 2 or self.hb_tree.top_root is None:
            return False
        # Rebuild top-level permutation cleanly after moving `u`
        order = [idx for idx in range(len(self.hb_tree.top_nodes)) if idx != u]
        ins = self.rng.randint(0, len(order))
        order.insert(ins, u)
        self.hb_tree.top_root = order[0]
        for k, node_idx in enumerate(order):
            self.hb_tree.top_parent[node_idx] = None if k == 0 else order[k - 1]
            self.hb_tree.top_left[node_idx] = (order[k + 1] if (k + 1 < len(order) and k % 2 == 0) else None)
            self.hb_tree.top_right[node_idx] = (order[k + 1] if (k + 1 < len(order) and k % 2 == 1) else None)
        return True

    def apply_action(self, action_id: int) -> bool:
        """Dispatch a single perturbation action `0..8`. Returns `False` on safe no-op."""
        dispatch = {
            0: self._act_0_swap_external,
            1: self._act_1_move_external,
            2: self._act_2_swap_island,
            3: self._act_3_move_island,
            4: self._act_4_rerote,
            5: self._act_5_resize,
            6: self._act_6_swap_hierarchy,
            7: self._act_7_swap_island_normal,
            8: self._act_8_move_island_normal,
        }
        fn = dispatch.get(action_id)
        if fn is None:
            return False
        return fn()

    def run(self) -> SAPlacementReport:
        """Run Simulated Annealing loop using `allconfig.json` cooling schedule."""
        cfg = self.db.shared_cfg
        self.hb_tree.pack()
        init_cost = self.evaluate_cost()
        init_hpwl = self.compute_hpwl_nm()

        cur_cost = init_cost
        best_cost = init_cost
        best_snap = self.hb_tree.snapshot()

        temp = max(1e-6, float(cfg.sa_initial_T))
        min_temp = max(1e-6, float(cfg.sa_min_T))
        # Cooling multiplier: `sa_cooling_rate = 0.3` in PANDA corresponds to `T *= (1 - 0.3) = 0.7`
        cool_rate = float(cfg.sa_cooling_rate)
        decay = (1.0 - cool_rate) if 0.0 < cool_rate <= 0.5 else min(0.95, max(0.5, cool_rate))
        n_units = max(4, len(self.db.instances))
        moves_per_t = max(4, int(cfg.sa_moves_per_T_factor) * n_units)

        temp_steps = 0
        total_moves = 0
        accepted_moves = 0
        noop_moves = 0
        attempts = {ACTION_NAMES[a]: 0 for a in self.actions}
        accepts = {ACTION_NAMES[a]: 0 for a in self.actions}
        op_weights: Dict[int, float] = {a: 1.0 for a in self.actions}
        stagnant_steps = 0
        reheat_count = 0

        while temp >= min_temp and temp_steps < 200:
            temp_steps += 1
            step_moves = 0
            step_accepts = 0
            improved_best_this_step = False
            for _ in range(moves_per_t):
                if self.adaptive:
                    w_list = [op_weights[a] for a in self.actions]
                    act = self.rng.choices(self.actions, weights=w_list, k=1)[0]
                else:
                    act = self.rng.choice(self.actions)
                aname = ACTION_NAMES[act]
                attempts[aname] = attempts.get(aname, 0) + 1
                prev_snap = self.hb_tree.snapshot()
                changed = self.apply_action(act)
                if not changed:
                    noop_moves += 1
                    if self.adaptive:
                        op_weights[act] = max(0.15, 0.80 * op_weights[act])
                    continue
                total_moves += 1
                step_moves += 1
                self.hb_tree.pack()
                new_cost = self.evaluate_cost()
                delta = new_cost - cur_cost
                # Scale temperature relative to normalized cost (~O(1))
                eff_temp = max(1e-6, temp * 0.01)
                accept = (delta <= 0.0) or (self.rng.random() < math.exp(-delta / eff_temp))
                if accept:
                    cur_cost = new_cost
                    accepted_moves += 1
                    step_accepts += 1
                    accepts[aname] = accepts.get(aname, 0) + 1
                    if new_cost < best_cost:
                        best_cost = new_cost
                        best_snap = self.hb_tree.snapshot()
                        improved_best_this_step = True
                        if self.adaptive:
                            op_weights[act] = min(6.0, 0.85 * op_weights[act] + 0.15 * 5.0)
                    elif self.adaptive:
                        reward = 2.0 if delta < 0.0 else 0.6
                        op_weights[act] = min(6.0, 0.85 * op_weights[act] + 0.15 * reward)
                else:
                    self.hb_tree.restore(prev_snap)
                    if self.adaptive:
                        op_weights[act] = max(0.15, 0.90 * op_weights[act])

            if self.adaptive:
                acc_rate = step_accepts / max(1, step_moves)
                if acc_rate > 0.80:
                    step_decay = 0.72
                elif 0.25 <= acc_rate <= 0.65:
                    step_decay = 0.90
                else:
                    step_decay = 0.82
                temp *= step_decay
                if improved_best_this_step:
                    stagnant_steps = 0
                else:
                    stagnant_steps += 1
                if stagnant_steps >= 6 and reheat_count < 1:
                    self.hb_tree.restore(best_snap)
                    cur_cost = best_cost
                    temp = max(temp * 3.0, min_temp * 8.0)
                    stagnant_steps = 0
                    reheat_count += 1
            else:
                temp *= decay

        # Restore global best topological floorplan
        self.hb_tree.restore(best_snap)
        best_bb = self.hb_tree.pack()
        best_hpwl = self.compute_hpwl_nm()
        return SAPlacementReport(
            initial_cost=round(init_cost, 6),
            best_cost=round(best_cost, 6),
            initial_hpwl_nm=init_hpwl,
            best_hpwl_nm=best_hpwl,
            best_area_um2=round(best_bb.area / 1e6, 4),
            temperature_steps=temp_steps,
            total_moves=total_moves,
            accepted_moves=accepted_moves,
            noop_moves=noop_moves,
            action_attempts=attempts,
            action_accepts=accepts,
        )


# ---------------------------------------------------------------------------
# Compact Parasitic-Aware Row/Chain Simulated Annealing Placer (v2)
# ---------------------------------------------------------------------------


@dataclass
class CompactPlacementReport:
    """Telemetry from `CompactSAPlacer.run()`."""

    initial_phi: float
    best_phi: float
    best_hpwl_nm: int
    best_weighted_hpwl_nm: float
    core_area_um2: float
    estimated_ring_area_um2: float
    max_d_env: float
    vertical_gate_pct: float
    total_dummies: int
    total_abutments: int
    row_channels_nm: List[int] = field(default_factory=list)
    mu_final: Dict[str, float] = field(default_factory=dict)
    temperature_steps: int = 0
    total_moves: int = 0
    accepted_moves: int = 0


class CompactSAPlacer:
    """Parasitic-aware, micro-environment-consistent Euler-chain row SA placer."""

    def __init__(
        self,
        db: PlaceHierDB,
        *,
        origin_nm: int = 1000,
        seed: Optional[int] = None,
        neighbor_completion: str = "od_break_dummy",
    ) -> None:
        self.db = db
        self.origin_nm = db.rules.snap_up(origin_nm)
        self.seed = db.shared_cfg.sa_seed if seed is None else int(seed)
        self.rng = random.Random(self.seed)
        self.neighbor_completion = neighbor_completion
        self.plans = generate_candidate_chain_plans(db, neighbor_completion=neighbor_completion)
        if not self.plans:
            raise ValueError("No valid diffusion chain plans could be generated")

        # Augmented-Lagrangian multipliers per symmetric net pair
        self.mu_pq: Dict[Tuple[str, str], float] = {}
        for raw_a, raw_b in db.symmetric_net_pairs:
            na = db.resolve_net_name(raw_a)
            nb = db.resolve_net_name(raw_b)
            if na in db.nets and nb in db.nets and na != nb:
                self.mu_pq[(na, nb)] = 1.0

        # Normalization baselines from initial plan
        self._active_plan_idx = 0
        self._apply_plan(self.plans[0])
        bb0 = self.db.compute_core_bbox()
        self._norm_area = max(1.0, float((bb0.width + 1000) * (bb0.height + 1000)))
        self._norm_cap = 1.0
        self._norm_res = 1.0
        c0, r0, _, _ = self._compute_net_parasitics_full()
        tot_c0 = sum(float(self.db.nets[n].weight_c) * val for n, val in c0.items() if n in self.db.nets)
        tot_r0 = sum(float(self.db.nets[n].weight_r) * val for n, val in r0.items() if n in self.db.nets)
        self._norm_cap = max(1.0, tot_c0)
        self._norm_res = max(1.0, tot_r0)

    def _compute_row_channel_gap(
        self,
        lower_rows: Sequence[ChainRow],
        upper_rows: Sequence[ChainRow],
        slot_cx_map: Optional[Dict[str, int]] = None,
    ) -> int:
        """Dynamically derive minimum legal inter-row vertical gap via sweep-line track density & DRC."""
        rules = self.db.rules
        lower_insts = {s.name for r in lower_rows for s in r.slots if not s.is_dummy}
        upper_insts = {s.name for r in upper_rows for s in r.slots if not s.is_dummy}

        crossing_nets = 0
        horiz_intervals: List[Tuple[int, int]] = []
        forced_shield_crossing = 0
        max_crossing_wc = 0.0
        active_union = lower_insts | upper_insts

        for net_name, net in self.db.nets.items():
            if net.is_power or net.is_ground:
                continue
            insts_on_net = {self.db.pins[p].instance_name for p in net.pin_indices if p in self.db.pins}
            if (insts_on_net & lower_insts) and (insts_on_net & upper_insts):
                crossing_nets += 1
                max_crossing_wc = max(max_crossing_wc, float(net.weight_c))
                if net_name in self.db.forced_shield_nets or net.forced_shield:
                    forced_shield_crossing += 1
                rel_insts = insts_on_net & active_union
                if slot_cx_map:
                    cxs = [slot_cx_map[inm] for inm in rel_insts if inm in slot_cx_map]
                    if len(cxs) >= 2 and (max(cxs) - min(cxs)) > rules.mfg_grid_nm:
                        horiz_intervals.append((min(cxs), max(cxs)))
                elif len(rel_insts) >= 2:
                    horiz_intervals.append((0, 1000))

        # Sweep-line concurrent horizontal track density (non-overlapping intervals >= 200nm apart share a track)
        concurrent_horiz_tracks = 0
        if horiz_intervals:
            events: List[Tuple[int, int]] = []
            for x0, x1 in horiz_intervals:
                events.append((x0, 1))
                events.append((x1 + 200, -1))
            events.sort(key=lambda e: (e[0], e[1]))
            cur_cnt = 0
            for _, delta in events:
                cur_cnt += delta
                if cur_cnt > concurrent_horiz_tracks:
                    concurrent_horiz_tracks = cur_cnt

        bot_row = lower_rows[-1]
        top_row = upper_rows[0]
        same_pol = bot_row.polarity == top_row.polarity
        # Strict opt-in shielding ONLY for explicitly forced shield nets (default == 0!)
        shield_tracks = forced_shield_crossing

        if self.db.cluster_mode == "parametric":
            track_step = 220 if max_crossing_wc >= 6.0 else 180
            built_in_deduction = 200 if max_crossing_wc >= 6.0 else 280
            if same_pol:
                bot_rot = (bot_row.slots[0].rotate_time % 360) if bot_row.slots else 0
                top_rot = (top_row.slots[0].rotate_time % 360) if top_row.slots else 0
                built_in_m1 = 260 if (bot_rot == 0 and top_rot == 180) else 440
                req_tracks = concurrent_horiz_tracks + shield_tracks
                bbox_gap = max(120, req_tracks * track_step + 120 - built_in_m1)
            else:
                min_well_bbox_gap = max(360, 2 * rules.nw_od_nm - 400)
                req_horiz_tracks = max(2, concurrent_horiz_tracks + shield_tracks)
                req_space = req_horiz_tracks * track_step + 120
                bbox_gap = max(min_well_bbox_gap, req_space - built_in_deduction)
            return rules.snap_up(bbox_gap)

        track_pitch = 220 if max_crossing_wc >= 6.0 else max(180, min(220, self.db.shared_cfg.grid_step))
        if same_pol:
            req_tracks = max(1, concurrent_horiz_tracks + shield_tracks)
            req_m1_space = req_tracks * track_pitch + 120
            built_in_m1 = 440
            bbox_gap = max(140, req_m1_space - built_in_m1)
        else:
            req_tracks = max(2, max(crossing_nets, concurrent_horiz_tracks) + shield_tracks)
            req_m1_space = req_tracks * track_pitch + 200
            built_in_m1 = 320 if max_crossing_wc >= 6.0 else 400
            min_well_bbox_gap = max(200, 2 * rules.nw_od_nm - 400)
            bbox_gap = max(min_well_bbox_gap, req_m1_space - built_in_m1)
        return rules.snap_up(bbox_gap)

    def _apply_plan(self, plan: ChainPlan) -> List[int]:
        """Materialize `ChainPlan` coordinates onto `db.instances`, `db.dummy_instances`, and `db.abutment_pairs`."""
        rules = self.db.rules
        rows = plan.rows
        if not rows:
            return []

        row_x_coords: List[List[int]] = []
        row_bboxes: List[Box] = []
        slot_cx_map: Dict[str, int] = {}

        for row in rows:
            xs: List[int] = [0]
            for k, dx in enumerate(row.step_dx_nm):
                xs.append(xs[-1] + dx)
            # Align symmetric rows around x = 0; left-align unsymmetric rows around x = 0
            if row.is_symmetric_row and xs:
                last_w = row.slots[-1].template.raw_width
                row_center = 0.5 * (xs[0] + xs[-1] + last_w)
                shift_x = -rules.snap(row_center) + rules.snap(getattr(row, "x_offset_nm", 0))
                xs = [x + shift_x for x in xs]
            elif xs:
                off_x = rules.snap(getattr(row, "x_offset_nm", 0))
                if off_x:
                    xs = [x + off_x for x in xs]
            row_x_coords.append(xs)
            for s_idx, slot in enumerate(row.slots):
                if not slot.is_dummy:
                    slot_cx_map[slot.name] = xs[s_idx] + slot.template.raw_width // 2

            r_xmin = min(xs[k] for k in range(len(row.slots)))
            r_xmax = max(xs[k] + row.slots[k].template.raw_width for k in range(len(row.slots)))
            r_h = max(s.template.raw_height for s in row.slots)
            row_bboxes.append(Box(r_xmin, 0, r_xmax, r_h))

        # Compute dynamic vertical gaps bottom-to-top
        row_ys: List[int] = [0]
        row_gaps: List[int] = []
        for r_idx in range(len(rows) - 1):
            gap = self._compute_row_channel_gap(
                rows[: r_idx + 1], rows[r_idx + 1 :], slot_cx_map=slot_cx_map
            )
            row_gaps.append(gap)
            row_ys.append(rules.snap_up(row_ys[-1] + row_bboxes[r_idx].height + gap))

        # Shift all coordinates so global core+dummy min_x, min_y == origin_nm
        all_xmin = min(row_bboxes[r_idx].xmin for r_idx in range(len(rows)))
        all_ymin = min(row_ys)
        dx_glob = rules.snap(self.origin_nm - all_xmin)
        dy_glob = rules.snap(self.origin_nm - all_ymin)

        dummies: List[DummyInstance] = []
        abut_pairs: List[Tuple[str, str]] = []
        gnd_net = self.db.shared_cfg.gnd_net
        pwr_net = next((n for n in self.db.shared_cfg.io_nets if n != gnd_net), "VDD")

        for r_idx, row in enumerate(rows):
            ry = row_ys[r_idx] + dy_glob
            xs = row_x_coords[r_idx]
            for s_idx, slot in enumerate(row.slots):
                sx = xs[s_idx] + dx_glob
                if slot.is_dummy:
                    dummies.append(
                        DummyInstance(
                            name=slot.name,
                            model_name=slot.template.model_name,
                            polarity=slot.polarity,
                            tie_net=pwr_net if slot.polarity > 0 else gnd_net,
                            x=sx,
                            y=ry,
                            rotate_time=slot.rotate_time,
                            mirror_flag=slot.mirror_flag,
                            template=slot.template,
                            role=slot.role,
                        )
                    )
                else:
                    inst = self.db.instances[slot.name]
                    if (
                        inst.variants
                        and 0 <= slot.variant_idx < len(inst.variants)
                        and inst.variant_idx != slot.variant_idx
                    ):
                        inst.set_variant(slot.variant_idx, self.db.pins)
                    inst.x = sx
                    inst.y = ry
                    inst.rotate_time = slot.rotate_time
                    inst.mirror_flag = slot.mirror_flag

            for k, is_abut in enumerate(row.abut_flags):
                if is_abut:
                    sa = row.slots[k]
                    sb = row.slots[k + 1]
                    if (not sa.is_dummy) and (not sb.is_dummy):
                        abut_pairs.append((sa.name, sb.name))

        self.db.symmetry_axis_x = dx_glob
        self.db.dummy_instances = dummies
        self.db.abutment_pairs = abut_pairs
        self.db.pair_transforms = {}
        for sg in self.db.symmetry_groups:
            for lname, rname in sg.pairs:
                if lname != rname and lname in self.db.instances and rname in self.db.instances:
                    tf = infer_pair_transform(self.db.instances[lname], self.db.instances[rname], self.db.symmetry_axis_x)
                    self.db.pair_transforms[f"{lname}:{rname}"] = asdict(tf)

        plan.row_steps_nm = row_gaps
        return row_gaps

    def _compute_net_parasitics_full(
        self,
    ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, Dict[str, float]]]:
        """Compute per-net `(C_hat, R_hat, K_rudy, k_rudy_by_agg)` with exact RUDY overlap integral."""
        c_junc_map = compute_bsim4_net_junction_cap_ff(self.db)
        c_hat: Dict[str, float] = {}
        r_hat: Dict[str, float] = {}
        net_boxes: Dict[str, Box] = {}

        for net_name, net in self.db.nets.items():
            if net.is_power or net.is_ground or len(net.pin_indices) < 2:
                c_hat[net_name] = 0.0
                r_hat[net_name] = 0.0
                continue
            xs: List[float] = []
            ys: List[float] = []
            row_ys_spanned: set[int] = set()
            for pidx in net.pin_indices:
                pin = self.db.pins[pidx]
                inst = self.db.instances[pin.instance_name]
                dx, dy = pin.offset_from_origin(inst)
                xs.append(inst.x + dx)
                ys.append(inst.y + dy)
                row_ys_spanned.add(inst.y)

            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            span_x = xmax - xmin
            span_y = ymax - ymin
            rsmt_nm = (span_x + span_y) + (0.35 * min(span_x, span_y) if len(xs) >= 3 else 0.0)
            est_vias = max(0, len(xs) + 2 * max(0, len(row_ys_spanned) - 1) - 1)
            cj = max(0.0, c_junc_map.get(net_name, 0.0))

            c_ff = 0.00020 * rsmt_nm + 0.05 * est_vias + cj
            r_ohm = 0.00008 * rsmt_nm + 2.0 * est_vias
            c_hat[net_name] = max(0.0, c_ff)
            r_hat[net_name] = max(0.0, r_ohm)
            net_boxes[net_name] = Box(
                int(round(xmin)) - 250,
                int(round(ymin)) - 250,
                int(round(xmax)) + 250,
                int(round(ymax)) + 250,
            )

        # Exact RUDY line-density overlap integral K_{v,a} = c_sw_ref * rho_v * rho_a * A_ovl(Box_v, Box_a)
        w_wire_um = max(0.09, float(self.db.rules.get_min_width_nm("M2", 100)) / 1000.0)
        c_sw_ref = 0.10  # fF / um^2
        rho_map: Dict[str, float] = {}
        for nname, nb in net_boxes.items():
            w_um = max(w_wire_um, nb.width / 1000.0)
            h_um = max(w_wire_um, nb.height / 1000.0)
            rho_map[nname] = (w_wire_um * (w_um + h_um)) / (w_um * h_um)

        k_rudy: Dict[str, float] = {n: 0.0 for n in self.db.nets}
        k_rudy_by_agg: Dict[str, Dict[str, float]] = {n: {} for n in self.db.nets}
        agg_nets = [n for n, net in self.db.nets.items() if net.is_aggressor and n in net_boxes]
        for v_name, v_net in self.db.nets.items():
            if v_net.is_power or v_net.is_ground or v_net.is_aggressor or v_name not in net_boxes:
                continue
            vb = net_boxes[v_name]
            rho_v = rho_map[v_name]
            k_sum = 0.0
            for a_name in agg_nets:
                ab = net_boxes[a_name]
                ovl_nm2 = vb.overlap_area(ab)
                if ovl_nm2 > 0:
                    a_ovl_um2 = float(ovl_nm2) / 1e6
                    k_va = c_sw_ref * rho_v * rho_map[a_name] * a_ovl_um2
                    k_rudy_by_agg[v_name][a_name] = k_va
                    k_sum += k_va
            k_rudy[v_name] = k_sum

        return c_hat, r_hat, k_rudy, k_rudy_by_agg

    def _compute_net_parasitics(self) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
        c_hat, r_hat, k_rudy, _ = self._compute_net_parasitics_full()
        return c_hat, r_hat, k_rudy

    def _pair_mismatch_tolerances(
        self,
        c_hat: Dict[str, float],
        r_hat: Dict[str, float],
        na: str,
        nb: str,
    ) -> Tuple[float, float, float]:
        """Derive physical `(eps_C, eps_R, eps_K)` budgets from `vos_budget_mv` and `vov_mv`."""
        vos_mv = max(0.1, float(getattr(self.db.shared_cfg, "vos_budget_mv", 2.0)))
        vov_mv = max(10.0, float(getattr(self.db.shared_cfg, "vov_mv", 100.0)))
        delta = min(0.25, max(0.005, vos_mv / vov_mv))
        c_avg = 0.5 * (c_hat.get(na, 0.0) + c_hat.get(nb, 0.0))
        r_avg = 0.5 * (r_hat.get(na, 0.0) + r_hat.get(nb, 0.0))
        eps_c = max(0.02, delta * max(c_avg, 0.5))
        eps_r = max(0.10, delta * max(r_avg, 5.0))
        eps_k = max(0.005, delta * 0.5)
        return (eps_c, eps_r, eps_k)

    def _compute_port_hpwl_nm(self) -> int:
        """Compute exact port-centroid HPWL in nm without mutating placement."""
        total = 0
        for net in self.db.nets.values():
            if net.is_power or net.is_ground or len(net.pin_indices) < 2:
                continue
            xs: List[int] = []
            ys: List[int] = []
            for pidx in net.pin_indices:
                pin = self.db.pins[pidx]
                inst = self.db.instances[pin.instance_name]
                pboxes = inst.transformed_port_boxes().get(pin.port_name, [])
                if pboxes:
                    cx = sum(s[2].center[0] for s in pboxes) // len(pboxes)
                    cy = sum(s[2].center[1] for s in pboxes) // len(pboxes)
                else:
                    cx, cy = inst.bbox.center
                xs.append(cx)
                ys.append(cy)
            total += (max(xs) - min(xs)) + (max(ys) - min(ys))
        return total

    def _compute_port_weighted_hpwl_nm(self) -> float:
        total = 0.0
        for net in self.db.nets.values():
            if net.is_power or net.is_ground or len(net.pin_indices) < 2:
                continue
            w = float(net.weight) if net.weight > 0.0 else 0.0
            if w <= 0.0:
                continue
            xs: List[int] = []
            ys: List[int] = []
            for pidx in net.pin_indices:
                pin = self.db.pins[pidx]
                inst = self.db.instances[pin.instance_name]
                pboxes = inst.transformed_port_boxes().get(pin.port_name, [])
                if pboxes:
                    cx = sum(s[2].center[0] for s in pboxes) // len(pboxes)
                    cy = sum(s[2].center[1] for s in pboxes) // len(pboxes)
                else:
                    cx, cy = inst.bbox.center
                xs.append(cx)
                ys.append(cy)
            total += w * float((max(xs) - min(xs)) + (max(ys) - min(ys)))
        return total

    def evaluate_phi_place(self, plan: ChainPlan) -> Tuple[float, float]:
        """Evaluate complete strictly non-negative `Phi_place` objective and `max_D_env`."""
        core_bb = self.db.compute_core_bbox()
        full_bb = core_bb
        for d in self.db.dummy_instances:
            full_bb = full_bb.union(d.bbox)
        ring_w = max(1.0, float(full_bb.width + 920))
        ring_h = max(1.0, float(full_bb.height + 1140))
        area_norm = (ring_w * ring_h) / self._norm_area
        ratio = max(ring_w / ring_h, ring_h / ring_w)
        ar_pen = max(0.0, ratio - 1.35) ** 2

        c_hat, r_hat, k_rudy, k_rudy_by_agg = self._compute_net_parasitics_full()
        tot_wc = sum(float(self.db.nets[n].weight_c) * c_hat[n] for n in c_hat if n in self.db.nets)
        tot_wr = sum(float(self.db.nets[n].weight_r) * r_hat[n] for n in r_hat if n in self.db.nets)
        tot_k = sum(float(self.db.nets[n].weight_c) * k_rudy[n] for n in k_rudy if n in self.db.nets)

        # Augmented-Lagrangian differential pair mismatch term
        al_mismatch = 0.0
        for (na, nb), mu in self.mu_pq.items():
            eps_c, eps_r, eps_k = self._pair_mismatch_tolerances(c_hat, r_hat, na, nb)
            dc = abs(c_hat.get(na, 0.0) - c_hat.get(nb, 0.0)) / eps_c
            dr = abs(r_hat.get(na, 0.0) - r_hat.get(nb, 0.0)) / eps_r
            all_aggs = set(k_rudy_by_agg.get(na, {}).keys()) | set(k_rudy_by_agg.get(nb, {}).keys())
            dk_sq = sum(
                (abs(k_rudy_by_agg.get(na, {}).get(a, 0.0) - k_rudy_by_agg.get(nb, {}).get(a, 0.0)) / eps_k) ** 2
                for a in all_aggs
            )
            al_mismatch += mu * (dc * dc + dr * dr + dk_sq)

        # Micro-environment mismatch sum D_env(i, j) using real synthesized N-Well bounds
        sigs = compute_all_env_signatures(self.db, well_bounds=synthesize_nwells(self.db))
        d_env_sum = 0.0
        max_d_env = 0.0
        for sg in self.db.symmetry_groups:
            for lname, rname in sg.pairs:
                if lname == rname or lname not in sigs or rname not in sigs:
                    continue
                tf = infer_pair_transform(self.db.instances[lname], self.db.instances[rname], self.db.symmetry_axis_x)
                d_ij = compute_pair_env_distance(sigs[lname], sigs[rname], tf)
                d_env_sum += d_ij
                max_d_env = max(max_d_env, d_ij)

        # Power-rail direct-tie alignment & sensitive-pair keepout feedthrough avoidance
        rail_pen = 0.0
        keepout_straddle_pen = 0.0
        has_sym_rows = any(r.is_symmetric_row for r in plan.rows)
        if self.db.cluster_mode == "parametric" and has_sym_rows:
            gnd_net = self.db.shared_cfg.gnd_net
            pwr_net = next((n for n in self.db.shared_cfg.io_nets if n != gnd_net), "VDD")
            for inst in self.db.ordered_instances():
                pmap = dict(inst.ports_by_index)
                s_net = pmap.get("S", "")
                b_net = pmap.get("B", "")
                if not s_net or s_net != b_net:
                    continue
                rot_mod = inst.rotate_time % 360
                if self.db.rules.is_nmos(inst.model_name) and s_net == gnd_net:
                    rail_pen += 0.015 * max(0.0, float(inst.y - full_bb.ymin) / 1000.0)
                    if rot_mod == 180:
                        rail_pen += 0.06
                elif self.db.rules.is_pmos(inst.model_name) and s_net == pwr_net:
                    rail_pen += 0.025 * max(0.0, float(full_bb.ymax - inst.bbox.ymax) / 1000.0)
                    if rot_mod == 0:
                        rail_pen += 0.06

            # Penalize routing nets that must vertically straddle a foreign symmetric pair's keepout row
            sym_pairs_info: List[Tuple[int, int, int, Set[str]]] = []
            sym_partner_map: Dict[str, str] = {}
            for na_s, nb_s in self.mu_pq.keys():
                sym_partner_map[na_s] = nb_s
                sym_partner_map[nb_s] = na_s
            for sg in self.db.symmetry_groups:
                for lname, rname in sg.pairs:
                    if lname == rname or lname not in self.db.instances or rname not in self.db.instances:
                        continue
                    li = self.db.instances[lname]
                    ri = self.db.instances[rname]
                    if li.y != ri.y:
                        continue
                    allowed_nets: Set[str] = set()
                    for pi_inst in (li, ri):
                        for _, hn in pi_inst.ports_by_index:
                            allowed_nets.add(hn)
                            if hn in sym_partner_map:
                                allowed_nets.add(sym_partner_map[hn])
                    px0 = min(li.x, ri.x)
                    px1 = max(li.bbox.xmax, ri.bbox.xmax)
                    sym_pairs_info.append((li.y, px0, px1, allowed_nets))

            if sym_pairs_info:
                for net_name, net in self.db.nets.items():
                    if net_name not in sym_partner_map or net.is_power or net.is_ground or len(net.pin_indices) < 2:
                        continue
                    inst_ys = [self.db.instances[self.db.pins[p].instance_name].y for p in net.pin_indices if p in self.db.pins]
                    if len(inst_ys) < 2:
                        continue
                    ny_min, ny_max = min(inst_ys), max(inst_ys)
                    if ny_min == ny_max:
                        continue
                    inst_xs = [
                        self.db.instances[self.db.pins[p].instance_name].bbox.center[0]
                        for p in net.pin_indices
                        if p in self.db.pins
                    ]
                    nx_min, nx_max = min(inst_xs), max(inst_xs)
                    if not (nx_min < self.db.symmetry_axis_x - 50 and nx_max > self.db.symmetry_axis_x + 50):
                        continue
                    w_net = max(1.0, float(net.weight))
                    for py, px0, px1, allowed_nets in sym_pairs_info:
                        if ny_min < py < ny_max and net_name not in allowed_nets:
                            if nx_max >= px0 and nx_min <= px1:
                                keepout_straddle_pen += 0.08 * w_net
        elif self.db.cluster_mode == "parametric":
            for inst in self.db.ordered_instances():
                if (inst.rotate_time % 360) != 0:
                    rail_pen += 0.02

        # Penalize internal active-to-active OD breaks (STI stress boundaries) & row-width imbalance
        od_break_pen = 0.0
        if self.db.cluster_mode == "parametric" and plan.rows:
            active_breaks = 0
            active_row_widths: List[int] = []
            for r in plan.rows:
                for k, is_ab in enumerate(r.abut_flags):
                    if (not is_ab) and (not r.slots[k].is_dummy) and (not r.slots[k + 1].is_dummy):
                        active_breaks += 1
                act_insts = [self.db.instances[s.name] for s in r.slots if (not s.is_dummy) and s.name in self.db.instances]
                if act_insts:
                    rw = max(i.bbox.xmax for i in act_insts) - min(i.x for i in act_insts)
                    active_row_widths.append(rw)
            od_break_pen += 0.14 * float(active_breaks)
            if len(active_row_widths) >= 2:
                max_rw = max(active_row_widths)
                min_rw = min(active_row_widths)
                od_break_pen += 0.15 * (float(max_rw - min_rw) / max(1.0, float(max_rw)))

        # Vertical gate check (0/180 strict)
        vert_pen = 0.0
        for inst in self.db.ordered_instances():
            if (inst.rotate_time % 360) not in (0, 180):
                vert_pen += 500.0
        for dum in self.db.dummy_instances:
            if (dum.rotate_time % 360) not in (0, 180):
                vert_pen += 500.0

        phi = (
            0.60 * area_norm
            + 0.12 * ar_pen
            + 0.35 * (tot_wc / self._norm_cap)
            + 0.20 * (tot_wr / self._norm_res)
            + 0.12 * tot_k
            + 0.15 * al_mismatch
            + rail_pen
            + keepout_straddle_pen
            + od_break_pen
            + 15.0 * d_env_sum
            + vert_pen
        )
        return max(0.0, float(phi)), float(max_d_env)

    def _mutate_plan(self, plan: ChainPlan) -> ChainPlan:
        """Apply a symmetry- & DRC-preserving move on a `ChainPlan` (including local row offset exploration)."""
        cand = copy.deepcopy(plan)
        move_kind = self.rng.randrange(5)

        if move_kind == 0 and len(self.plans) > 1:
            return copy.deepcopy(self.rng.choice(self.plans))

        if move_kind == 1:
            n_idxs = [i for i, r in enumerate(cand.rows) if r.polarity < 0]
            p_idxs = [i for i, r in enumerate(cand.rows) if r.polarity > 0]
            pool = n_idxs if (len(n_idxs) >= 2 and (len(p_idxs) < 2 or self.rng.random() < 0.6)) else p_idxs
            if len(pool) >= 2:
                i, j = self.rng.sample(pool, 2)
                cand.rows[i], cand.rows[j] = cand.rows[j], cand.rows[i]
                return cand

        if move_kind == 2 and cand.rows:
            r_idx = self.rng.randrange(len(cand.rows))
            row = cand.rows[r_idx]
            from .chain_builder import _finalize_row_steps, _outer_nets_for_orientation
            for s in row.slots:
                s.rotate_time, s.mirror_flag = mirror_partner_orientation(s.rotate_time, s.mirror_flag, vertical_axis=False)
                if not s.is_dummy and s.name in self.db.instances:
                    s.left_net, s.right_net = _outer_nets_for_orientation(
                        self.db.instances[s.name],
                        s.mirror_flag,
                        variant_idx=s.variant_idx,
                        rotate_time=s.rotate_time,
                    )
            _finalize_row_steps(self.db, row)
            return cand

        if move_kind == 3:
            # Local translation row X-offset exploration ONLY for non-symmetric rows
            # (symmetric rows must stay aligned on the shared global symmetry axis to preserve WPE symmetry)
            asym_rows = [r for r in cand.rows if not r.is_symmetric_row]
            if asym_rows:
                row = self.rng.choice(asym_rows)
                delta_x = self.rng.choice((-265, -135, 0, 135, 265))
                if delta_x == 0:
                    row.x_offset_nm = 0
                else:
                    row.x_offset_nm = max(-1060, min(1060, self.db.rules.snap(row.x_offset_nm + delta_x)))
                return cand

        # Move 4: Mirror outer pair ordering inside a multi-pair symmetric row without dummies
        multi_rows = [
            i for i, r in enumerate(cand.rows)
            if r.is_symmetric_row and len(r.slots) >= 6 and all(not s.is_dummy for s in r.slots[1:-1])
        ]
        if multi_rows:
            r_idx = self.rng.choice(multi_rows)
            row = cand.rows[r_idx]
            row.slots[1], row.slots[2] = row.slots[2], row.slots[1]
            row.slots[-2], row.slots[-3] = row.slots[-3], row.slots[-2]
            from .chain_builder import _finalize_row_steps
            _finalize_row_steps(self.db, row)
        return cand

    def run(self) -> CompactPlacementReport:
        """Run parasitic-aware SA + Augmented-Lagrangian multiplier updates."""
        cur_plan = copy.deepcopy(self.plans[0])
        self._apply_plan(cur_plan)
        init_phi, _ = self.evaluate_phi_place(cur_plan)

        cur_phi = init_phi
        best_phi = init_phi
        best_plan = copy.deepcopy(cur_plan)

        # Deterministic scan across generated chain topologies before SA refinement
        for base_cand in self.plans[1:]:
            self._apply_plan(base_cand)
            c_phi, _ = self.evaluate_phi_place(base_cand)
            if c_phi < best_phi:
                best_phi = c_phi
                best_plan = copy.deepcopy(base_cand)
        cur_plan = copy.deepcopy(best_plan)
        cur_phi = best_phi
        self._apply_plan(cur_plan)

        temp = 1.0
        min_temp = 0.02
        steps = 0
        total_moves = 0
        accepted_moves = 0
        moves_per_t = min(24, max(10, len(self.plans)))

        while temp >= min_temp and steps < 16:
            steps += 1
            for _ in range(moves_per_t):
                total_moves += 1
                cand = self._mutate_plan(cur_plan)
                self._apply_plan(cand)
                cand_phi, _ = self.evaluate_phi_place(cand)
                delta = cand_phi - cur_phi
                if delta <= 0.0 or self.rng.random() < math.exp(-delta / max(1e-6, temp * 0.15)):
                    cur_plan = cand
                    cur_phi = cand_phi
                    accepted_moves += 1
                    if cand_phi < best_phi:
                        best_phi = cand_phi
                        best_plan = copy.deepcopy(cand)
                else:
                    self._apply_plan(cur_plan)

            # Augmented-Lagrangian multiplier update using physical tolerances & immediate cur_phi recomputation
            self._apply_plan(cur_plan)
            c_hat, r_hat, _, k_rudy_by_agg = self._compute_net_parasitics_full()
            for pair_key in list(self.mu_pq.keys()):
                na, nb = pair_key
                eps_c, eps_r, eps_k = self._pair_mismatch_tolerances(c_hat, r_hat, na, nb)
                ov_c = max(0.0, abs(c_hat.get(na, 0.0) - c_hat.get(nb, 0.0)) - eps_c) / eps_c
                ov_r = max(0.0, abs(r_hat.get(na, 0.0) - r_hat.get(nb, 0.0)) - eps_r) / eps_r
                all_aggs = set(k_rudy_by_agg.get(na, {}).keys()) | set(k_rudy_by_agg.get(nb, {}).keys())
                ov_k = sum(
                    max(0.0, abs(k_rudy_by_agg.get(na, {}).get(a, 0.0) - k_rudy_by_agg.get(nb, {}).get(a, 0.0)) - eps_k) / eps_k
                    for a in all_aggs
                )
                self.mu_pq[pair_key] = min(50.0, self.mu_pq[pair_key] + 0.25 * (ov_c + ov_r + ov_k))
            cur_phi, _ = self.evaluate_phi_place(cur_plan)
            self._apply_plan(best_plan)
            best_phi, _ = self.evaluate_phi_place(best_plan)
            self._apply_plan(cur_plan)
            temp *= 0.82

        # Finalize best plan and record chain metadata
        row_gaps = self._apply_plan(best_plan)
        final_phi, max_d_env = self.evaluate_phi_place(best_plan)

        best_hpwl = self._compute_port_hpwl_nm()
        best_whpwl = self._compute_port_weighted_hpwl_nm()

        core_bb = self.db.compute_core_bbox()
        full_bb = core_bb
        for d in self.db.dummy_instances:
            full_bb = full_bb.union(d.bbox)

        all_devs = list(self.db.ordered_instances()) + list(self.db.dummy_instances)
        vert_ok = sum(1 for x in all_devs if (x.rotate_time % 360) in (0, 180))
        vert_pct = 100.0 * vert_ok / max(1, len(all_devs))

        self.db.chain_metadata = {
            "row_count": len(best_plan.rows),
            "row_channels_nm": row_gaps,
            "rows": [
                {
                    "polarity": "PMOS" if r.polarity > 0 else "NMOS",
                    "slots": [s.name for s in r.slots],
                    "slot_variants": {
                        s.name: s.variant_idx for s in r.slots if (not s.is_dummy) and s.variant_idx != 0
                    },
                    "abut_flags": list(r.abut_flags),
                    "step_dx_nm": list(r.step_dx_nm),
                }
                for r in best_plan.rows
            ],
            "total_dummies": len(self.db.dummy_instances),
            "total_abutments": len(self.db.abutment_pairs),
            "max_d_env": round(max_d_env, 6),
            "vertical_gate_pct": round(vert_pct, 2),
        }

        return CompactPlacementReport(
            initial_phi=round(init_phi, 6),
            best_phi=round(final_phi, 6),
            best_hpwl_nm=best_hpwl,
            best_weighted_hpwl_nm=round(best_whpwl, 2),
            core_area_um2=round(core_bb.area / 1e6, 4),
            estimated_ring_area_um2=round((full_bb.width + 920) * (full_bb.height + 1140) / 1e6, 4),
            max_d_env=round(max_d_env, 6),
            vertical_gate_pct=round(vert_pct, 2),
            total_dummies=len(self.db.dummy_instances),
            total_abutments=len(self.db.abutment_pairs),
            row_channels_nm=row_gaps,
            mu_final={f"{a}:{b}": round(v, 4) for (a, b), v in self.mu_pq.items()},
            temperature_steps=steps,
            total_moves=total_moves,
            accepted_moves=accepted_moves,
        )
