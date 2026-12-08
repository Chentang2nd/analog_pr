"""Parasitic-aware 2.5D RC / coupling / aggressor-shielding field with strictly non-negative costs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .db import Box, DesignRules, HierDB, RoutedVia, RoutedWire, RouterConfig
from .drc import IndexedShape, SpatialLayerIndex


@dataclass(frozen=True)
class LayerParasiticParams:
    """N65 per-layer interconnect electrical parameters."""

    c_area_ff_per_um2: float
    c_fringe_0_ff_per_um: float
    r_sheet_ohm_per_sq: float
    c_sw_coeff_ff_um: float
    c_sw_s0_um: float
    s_shield_len_nm: float
    c_inter_area_ff_per_um2: float


@dataclass(frozen=True)
class ViaParasiticParams:
    """N65 per-via resistance and capacitance parameters."""

    via_r_ohm: float
    via_c_ff: float


N65_LAYER_PARAMS: Dict[str, LayerParasiticParams] = {
    "M1": LayerParasiticParams(0.042, 0.036, 0.35, 0.0085, 0.055, 500.0, 0.035),
    "M2": LayerParasiticParams(0.032, 0.032, 0.25, 0.0090, 0.055, 550.0, 0.032),
    "M3": LayerParasiticParams(0.026, 0.028, 0.25, 0.0090, 0.055, 550.0, 0.028),
    "M4": LayerParasiticParams(0.021, 0.025, 0.20, 0.0095, 0.060, 600.0, 0.024),
    "M5": LayerParasiticParams(0.017, 0.022, 0.20, 0.0095, 0.060, 600.0, 0.020),
    "M6": LayerParasiticParams(0.012, 0.020, 0.05, 0.0180, 0.080, 700.0, 0.015),
}

N65_VIA_PARAMS: Dict[str, ViaParasiticParams] = {
    "VIA1": ViaParasiticParams(3.5, 0.012),
    "VIA2": ViaParasiticParams(3.0, 0.012),
    "VIA3": ViaParasiticParams(3.0, 0.011),
    "VIA4": ViaParasiticParams(2.5, 0.010),
    "VIA5": ViaParasiticParams(0.8, 0.015),
}

AGGRESSOR_HALO_NM = 600
AGGRESSOR_PIN_EXEMPT_NM = 350
SHIELD_RADIUS_NM = 350


@dataclass(frozen=True)
class StepParasiticBreakdown:
    """Non-negative step cost and electrical increment for a single grid edge."""

    total_cost: float
    r_ohm: float
    c_gnd_ff: float
    c_couple_ff: float
    k_agg_ff: float
    shield_coverage: float


@dataclass(frozen=True)
class NetParasitics:
    """Extracted electrical parasitics for a single routed net."""

    net_name: str
    r_eff_ohm: float
    c_gnd_ff: float
    c_couple_ff: float
    c_total_ff: float
    k_clk_ff: float
    wirelength_nm: int
    via_counts_by_layer: Dict[str, int] = field(default_factory=dict)


def _is_aggressor_short_name(short_name: str) -> bool:
    low = short_name.lower()
    return (
        low in ("clk", "clkb", "clock", "ck", "ckb", "rst", "reset")
        or low.startswith("clk")
        or low.startswith("phi")
    )


def _overlap_1d(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def _box_overlap_area(a: Box, b: Box) -> int:
    return _overlap_1d(a.xmin, a.xmax, b.xmin, b.xmax) * _overlap_1d(a.ymin, a.ymax, b.ymin, b.ymax)


def _unexempt_ratio(seg_box: Box, exempt_boxes: Sequence[Box]) -> float:
    """Return fraction `[0.0, 1.0]` of `seg_box` outside `exempt_boxes` (exact 1D union along major axis)."""
    if not exempt_boxes:
        return 1.0
    hits = [ex for ex in exempt_boxes if ex.intersects(seg_box, proper=True)]
    if not hits:
        return 1.0
    horiz = seg_box.width >= seg_box.height
    s0, s1 = (seg_box.xmin, seg_box.xmax) if horiz else (seg_box.ymin, seg_box.ymax)
    span = max(1, s1 - s0)
    intervals: List[Tuple[int, int]] = []
    for ex in hits:
        e0, e1 = (ex.xmin, ex.xmax) if horiz else (ex.ymin, ex.ymax)
        c0, c1 = max(s0, e0), min(s1, e1)
        if c1 > c0:
            intervals.append((c0, c1))
    if not intervals:
        return 1.0
    intervals.sort()
    covered = 0
    cur0, cur1 = intervals[0]
    for a, b in intervals[1:]:
        if a <= cur1:
            cur1 = max(cur1, b)
        else:
            covered += cur1 - cur0
            cur0, cur1 = a, b
    covered += cur1 - cur0
    return max(0.0, min(1.0, 1.0 - covered / float(span)))


class GridParasiticField:
    """Unified 2.5D RC / Sakurai sidewall / Miller / aggressor parasitic field over `HierDB`."""

    def __init__(
        self,
        db: HierDB,
        *,
        beta_c: float = 250.0,
        beta_r: float = 4.0,
        eta_shield: float = 0.08,
        gamma_aggressor: float = 1000.0,
        aggressor_nets: Optional[Iterable[str]] = None,
        forced_shield_nets: Optional[Iterable[str]] = None,
    ) -> None:
        self.db = db
        self.rules: DesignRules = db.rules
        self.config: RouterConfig = db.config
        self.beta_c = float(beta_c)
        self.beta_r = float(beta_r)
        self.eta_shield = float(eta_shield)
        self.gamma_aggressor = float(gamma_aggressor)

        self.metal_indices: Dict[str, SpatialLayerIndex] = {
            m: SpatialLayerIndex(bucket_size_nm=1000) for m in self.rules.routing_metals
        }
        self.via_indices: Dict[str, SpatialLayerIndex] = {
            v: SpatialLayerIndex(bucket_size_nm=1000) for v in self.rules.routing_vias
        }
        self._routed_boxes_by_net: Dict[str, Dict[str, List[Box]]] = {}
        self._routed_vias_by_net: Dict[str, Dict[str, List[Box]]] = {}
        self._net_cache: Dict[str, NetParasitics] = {}

        # Anti-phase differential partners (`gamma_k = 2.0`)
        self.diff_partners: Dict[str, str] = {}
        for raw_a, raw_b in db.symmetric_net_pairs:
            na = db.resolve_net_name(raw_a)
            nb = db.resolve_net_name(raw_b)
            if na != nb:
                self.diff_partners[na] = nb
                self.diff_partners[nb] = na

        # Sensitive / differential victim nets
        self.sensitive_nets: Set[str] = set(self.diff_partners.keys())
        for raw_a, raw_b in db.symmetric_net_pairs:
            self.sensitive_nets.add(db.resolve_net_name(raw_a))
            self.sensitive_nets.add(db.resolve_net_name(raw_b))
        for cn in db.config.cap_aware_nets:
            self.sensitive_nets.add(db.resolve_net_name(cn))

        # Explicit forced shield nets ONLY (empty by default: never reward VSS/VDD proximity unrequested)
        raw_forced = db.forced_shield_nets if forced_shield_nets is None else forced_shield_nets
        self.forced_shield_nets: Set[str] = {db.resolve_net_name(s) for s in raw_forced}

        # Dynamic aggressor identification (LLM weights + name fallback) + 350 nm pin-access exemption windows
        self.aggressor_nets: Set[str] = set()
        if aggressor_nets is not None:
            self.aggressor_nets = {db.resolve_net_name(a) for a in aggressor_nets}
        else:
            prefix = f"{db.top_cell}_"
            for nname, net_obj in db.nets.items():
                if getattr(net_obj, "is_aggressor", False):
                    self.aggressor_nets.add(nname)
                    continue
                short = nname[len(prefix) :] if nname.startswith(prefix) else nname
                if _is_aggressor_short_name(short):
                    self.aggressor_nets.add(nname)

        self.aggressor_exempt_windows: Dict[str, List[Box]] = {}
        for agg in self.aggressor_nets:
            if agg not in db.nets:
                continue
            wins: List[Box] = []
            for p in db.net_pins(agg):
                if p.is_io or p.is_guard_ring:
                    continue
                for sh in p.shapes:
                    wins.append(sh.box.expanded(AGGRESSOR_PIN_EXEMPT_NM))
            self.aggressor_exempt_windows[agg] = wins

        # Populate static pin shapes so neighbor shielding & local coupling are physical from iteration 1
        self._load_static_pins()

    def _load_static_pins(self) -> None:
        for pin in self.db.pins.values():
            for sh in pin.shapes:
                if sh.layer_name in self.metal_indices:
                    self.metal_indices[sh.layer_name].insert(pin.net_name, sh.box, is_static=True)

    @staticmethod
    def layer_params(layer_name: str) -> LayerParasiticParams:
        return N65_LAYER_PARAMS.get(layer_name, N65_LAYER_PARAMS["M3"])

    @staticmethod
    def via_params(via_name: str) -> ViaParasiticParams:
        return N65_VIA_PARAMS.get(via_name, N65_VIA_PARAMS["VIA2"])

    def sidewall_cap_per_um(self, layer_name: str, spacing_nm: float) -> float:
        """No-double-decay smooth monotonic Sakurai sidewall capacitance in fF/um."""
        lp = self.layer_params(layer_name)
        s_um = max(0.0, float(spacing_nm)) / 1000.0
        return lp.c_sw_coeff_ff_um / (s_um + lp.c_sw_s0_um)

    def _net_weights(self, net_name: str) -> Tuple[float, float]:
        net = self.db.nets.get(net_name)
        if net is None:
            if net_name == self.config.gnd_net or net_name in self.config.io_nets:
                return (0.0, 0.0)
            return (2.0, 2.0)
        return (float(net.weight_c), float(net.weight_r))

    def _is_signal_net(self, net_name: str) -> bool:
        net = self.db.nets.get(net_name)
        if net is not None:
            return not (net.is_power or net.is_ground)
        return net_name != self.config.gnd_net and net_name not in self.config.io_nets

    def net_beta_c(self, net_name: str) -> float:
        """Per-net capacitance sensitivity weight (`beta_c * max(0.25, w_c / 2.0)`)."""
        w_c, _ = self._net_weights(net_name)
        return self.beta_c * max(0.25, w_c / 2.0)

    def net_beta_r(self, net_name: str) -> float:
        """Per-net resistance sensitivity weight (`beta_r * max(0.25, w_r / 2.0)`)."""
        _, w_r = self._net_weights(net_name)
        return self.beta_r * max(0.25, w_r / 2.0)

    def ground_cap_per_um(
        self,
        layer_name: str,
        width_nm: int,
        nbr_spacings_nm: Sequence[float | Tuple[float, float]] = (),
    ) -> float:
        """Ground capacitance in fF/um with PRL-weighted neighbor fringe shielding (strictly > 0)."""
        lp = self.layer_params(layer_name)
        w_um = max(0.005, float(width_nm) / 1000.0)
        area_c = lp.c_area_ff_per_um2 * w_um
        # Up to 2 sides can have fringe lines partially terminated on parallel neighbors, weighted by (prl / length_nm)
        weighted_terms: List[float] = []
        for item in nbr_spacings_nm:
            if isinstance(item, tuple):
                sp, prl_w = float(item[0]), max(0.0, min(1.0, float(item[1])))
            else:
                sp, prl_w = float(item), 1.0
            if sp <= AGGRESSOR_HALO_NM and prl_w > 0.0:
                weighted_terms.append(prl_w * 0.35 / (1.0 + max(0.0, sp) / lp.s_shield_len_nm))
        weighted_terms.sort(reverse=True)
        shield_sum = sum(weighted_terms[:2])
        fringe_sides = max(1.30, 2.0 - shield_sum)
        return area_c + fringe_sides * lp.c_fringe_0_ff_per_um

    def min_ground_cap_per_um(self, layer_name: str) -> float:
        lp = self.layer_params(layer_name)
        w_min_um = max(0.005, float(self.rules.min_width_nm.get(layer_name, 90)) / 1000.0)
        return lp.c_area_ff_per_um2 * w_min_um + 1.30 * lp.c_fringe_0_ff_per_um

    def miller_factor(self, net_a: str, net_b: str) -> float:
        """Anti-phase differential pairs incur `gamma_k = 2.0` Miller coupling."""
        if self.diff_partners.get(net_a) == net_b:
            return 2.0
        return 1.0

    def min_planar_cost_per_nm(self, net_name: Optional[str] = None) -> float:
        """Strict positive net-weighted lower bound on planar cost per nm for A* heuristic admissibility."""
        base_dir = min(self.config.cost_h, self.config.cost_v)
        max_w_nm = max(
            float(self.db.elec.max_width_nm if self.db.elec else 2000),
            float(self.config.power_wire_width),
            float(self.config.wire_width),
        )
        max_w_um = max_w_nm / 1000.0
        bc = self.net_beta_c(net_name) if net_name is not None else (self.beta_c * 0.25)
        br = self.net_beta_r(net_name) if net_name is not None else (self.beta_r * 0.25)
        best_elec = float("inf")
        for lname in self.rules.routing_metals:
            lp = self.layer_params(lname)
            c_min_nm = self.min_ground_cap_per_um(lname) / 1000.0
            r_min_nm = (lp.r_sheet_ohm_per_sq / max(0.1, max_w_um)) / 1000.0
            e_cost = bc * c_min_nm + br * r_min_nm
            if e_cost < best_elec:
                best_elec = e_cost
        return max(1e-6, base_dir + (best_elec if best_elec < float("inf") else 0.0))

    def min_via_cost(self, has_cpsat_plan: bool = False, net_name: Optional[str] = None) -> float:
        """Strict positive net-weighted lower bound on any via transition cost for A* heuristic admissibility."""
        base_via = max(100.0, self.config.cost_via - 120.0) if has_cpsat_plan else self.config.cost_via
        bc = self.net_beta_c(net_name) if net_name is not None else (self.beta_c * 0.25)
        br = self.net_beta_r(net_name) if net_name is not None else (self.beta_r * 0.25)
        best_elec = float("inf")
        for vname in self.rules.routing_vias:
            vp = self.via_params(vname)
            e_cost = bc * vp.via_c_ff + br * vp.via_r_ohm
            if e_cost < best_elec:
                best_elec = e_cost
        return max(1.0, base_via + (best_elec if best_elec < float("inf") else 0.0))

    def _invalidate_halo(self, layer_name: str, box: Box) -> None:
        search = box.expanded(AGGRESSOR_HALO_NM)
        for lname in self._adjacent_metals(layer_name) + [layer_name]:
            idx = self.metal_indices.get(lname)
            if idx is None:
                continue
            for sh in idx.query(search):
                self._net_cache.pop(sh.net_name, None)

    def _adjacent_metals(self, layer_name: str) -> List[str]:
        metals = self.rules.routing_metals
        if layer_name not in metals:
            return []
        i = metals.index(layer_name)
        adj: List[str] = []
        if i - 1 >= 0:
            adj.append(metals[i - 1])
        if i + 1 < len(metals):
            adj.append(metals[i + 1])
        return adj

    def commit_wire(self, net_name: str, layer_name: str, box: Box) -> None:
        if layer_name not in self.metal_indices:
            return
        self.metal_indices[layer_name].insert(net_name, box, is_static=False)
        self._routed_boxes_by_net.setdefault(net_name, {}).setdefault(layer_name, []).append(box)
        self._net_cache.pop(net_name, None)
        self._invalidate_halo(layer_name, box)

    def commit_via(
        self,
        net_name: str,
        via_name: str,
        cut_box: Box,
        lower_metal: str,
        lower_pad: Box,
        upper_metal: str,
        upper_pad: Box,
    ) -> None:
        if via_name in self.via_indices:
            self.via_indices[via_name].insert(net_name, cut_box, is_static=False)
            self._routed_vias_by_net.setdefault(net_name, {}).setdefault(via_name, []).append(cut_box)
        if lower_metal in self.metal_indices:
            self.metal_indices[lower_metal].insert(net_name, lower_pad, is_static=False)
            self._invalidate_halo(lower_metal, lower_pad)
        if upper_metal in self.metal_indices:
            self.metal_indices[upper_metal].insert(net_name, upper_pad, is_static=False)
            self._invalidate_halo(upper_metal, upper_pad)
        self._net_cache.pop(net_name, None)

    def clear_net(self, net_name: str) -> None:
        old_boxes = self._routed_boxes_by_net.pop(net_name, {})
        old_vias = self._routed_vias_by_net.pop(net_name, {})
        self._net_cache.pop(net_name, None)
        for idx in self.metal_indices.values():
            idx.remove_net_routed(net_name)
        for idx in self.via_indices.values():
            idx.remove_net_routed(net_name)
        for lname, blist in old_boxes.items():
            for b in blist:
                self._invalidate_halo(lname, b)
        for _vname, vlist in old_vias.items():
            for vb in vlist:
                for idx_name in self.metal_indices:
                    self._invalidate_halo(idx_name, vb)
                    break

    def _segment_coupling_and_shield(
        self,
        net_name: str,
        layer_name: str,
        seg_box: Box,
        length_nm: int,
        width_nm: int,
        check_adjacent: bool = True,
    ) -> Tuple[float, float, float, float, float, float]:
        """Return `(c_gnd_ff, c_couple_ff, k_agg_ff, shield_coverage, victim_coupling_pen, agg_crosstalk_pen)`."""
        l_um = max(0.0, float(length_nm)) / 1000.0
        idx = self.metal_indices.get(layer_name)
        nbr_spacings: List[Tuple[float, float]] = []
        c_couple_ff = 0.0
        k_agg_ff = 0.0
        victim_coupling_pen = 0.0
        agg_crosstalk_pen = 0.0
        gnd_net = self.config.gnd_net
        horiz = seg_box.width >= seg_box.height
        seg_len_axis = max(1, seg_box.width if horiz else seg_box.height)
        shield_intervals: List[Tuple[int, int]] = []
        s0, s1 = (seg_box.xmin, seg_box.xmax) if horiz else (seg_box.ymin, seg_box.ymax)
        len_denom = max(1.0, float(length_nm))
        self_is_agg = net_name in self.aggressor_nets

        if idx is not None:
            for cand in idx.query(seg_box.expanded(AGGRESSOR_HALO_NM)):
                if cand.net_name == net_name or cand.net_name == "__OBS__":
                    continue
                prl = seg_box.parallel_run_length(cand.box)
                if prl <= 0:
                    continue
                dist = seg_box.euclidean_distance(cand.box)
                if dist <= AGGRESSOR_HALO_NM:
                    nbr_spacings.append((dist, min(1.0, float(prl) / len_denom)))
                    c_sw = self.sidewall_cap_per_um(layer_name, dist) * (prl / 1000.0)
                    gamma = self.miller_factor(net_name, cand.net_name)
                    c_couple_ff += gamma * c_sw

                    # Bidirectional victim coupling harm penalty on any committed signal net
                    # (unless net_name is VSS actively shielding an explicitly requested forced_shield_net)
                    cand_is_sig = self._is_signal_net(cand.net_name)
                    if cand_is_sig and not (net_name == gnd_net and cand.net_name in self.forced_shield_nets):
                        victim_coupling_pen += self.net_beta_c(cand.net_name) * gamma * c_sw

                    if cand.net_name == gnd_net and dist <= SHIELD_RADIUS_NM:
                        a0, a1 = (cand.box.xmin, cand.box.xmax) if horiz else (cand.box.ymin, cand.box.ymax)
                        c0, c1 = max(s0, a0), min(s1, a1)
                        if c1 > c0:
                            shield_intervals.append((c0, c1))

                    if cand.net_name in self.aggressor_nets and not self_is_agg:
                        ratio = _unexempt_ratio(seg_box, self.aggressor_exempt_windows.get(cand.net_name, ()))
                        k_agg_ff += ratio * c_sw
                    elif self_is_agg and cand.net_name not in self.aggressor_nets and cand_is_sig:
                        w_c_cand = self._net_weights(cand.net_name)[0]
                        if w_c_cand > 0.0:
                            ratio = _unexempt_ratio(seg_box, self.aggressor_exempt_windows.get(net_name, ()))
                            agg_crosstalk_pen += (w_c_cand / 4.0) * self.gamma_aggressor * ratio * c_sw

        # Inter-layer vertical overlap coupling & adjacent-layer VSS shielding (when enabled)
        lp = self.layer_params(layer_name)
        if check_adjacent:
            for adj_layer in self._adjacent_metals(layer_name):
                adj_idx = self.metal_indices.get(adj_layer)
                if adj_idx is None:
                    continue
                c_inter = 0.5 * (lp.c_inter_area_ff_per_um2 + self.layer_params(adj_layer).c_inter_area_ff_per_um2)
                for cand in adj_idx.query(seg_box.expanded(SHIELD_RADIUS_NM)):
                    if cand.net_name == net_name or cand.net_name == "__OBS__":
                        continue
                    ovl_nm2 = _box_overlap_area(seg_box, cand.box)
                    if ovl_nm2 > 0:
                        c_ovl = c_inter * (ovl_nm2 / 1_000_000.0)
                        gamma = self.miller_factor(net_name, cand.net_name)
                        c_couple_ff += gamma * c_ovl
                        cand_is_sig = self._is_signal_net(cand.net_name)
                        if cand_is_sig and not (net_name == gnd_net and cand.net_name in self.forced_shield_nets):
                            victim_coupling_pen += self.net_beta_c(cand.net_name) * gamma * c_ovl
                        if cand.net_name in self.aggressor_nets and not self_is_agg:
                            ratio = _unexempt_ratio(seg_box, self.aggressor_exempt_windows.get(cand.net_name, ()))
                            k_agg_ff += ratio * c_ovl
                        elif self_is_agg and cand.net_name not in self.aggressor_nets and cand_is_sig:
                            w_c_cand = self._net_weights(cand.net_name)[0]
                            if w_c_cand > 0.0:
                                ratio = _unexempt_ratio(seg_box, self.aggressor_exempt_windows.get(net_name, ()))
                                agg_crosstalk_pen += (w_c_cand / 4.0) * self.gamma_aggressor * ratio * c_ovl
                    if cand.net_name == gnd_net and seg_box.euclidean_distance(cand.box) <= SHIELD_RADIUS_NM:
                        a0, a1 = (cand.box.xmin, cand.box.xmax) if horiz else (cand.box.ymin, cand.box.ymax)
                        c0, c1 = max(s0, a0), min(s1, a1)
                        if c1 > c0:
                            shield_intervals.append((c0, c1))

        # Merge shield intervals to get shielding coverage in [0.0, 1.0]
        shield_cov = 0.0
        if shield_intervals:
            shield_intervals.sort()
            covered = 0
            cur0, cur1 = shield_intervals[0]
            for a, b in shield_intervals[1:]:
                if a <= cur1:
                    cur1 = max(cur1, b)
                else:
                    covered += cur1 - cur0
                    cur0, cur1 = a, b
            covered += cur1 - cur0
            shield_cov = max(0.0, min(1.0, covered / float(seg_len_axis)))

        c_gnd_ff = self.ground_cap_per_um(layer_name, width_nm, nbr_spacings) * l_um
        return (c_gnd_ff, c_couple_ff, k_agg_ff, shield_cov, victim_coupling_pen, agg_crosstalk_pen)

    def evaluate_planar_step(
        self,
        *,
        net_name: str,
        layer_name: str,
        seg_box: Box,
        length_nm: int,
        width_nm: int,
        dir_cost: float,
        layer_mult: float = 1.0,
    ) -> StepParasiticBreakdown:
        """Compute strictly non-negative net-weighted parasitic-aware planar step cost."""
        lp = self.layer_params(layer_name)
        l_um = max(0.0, float(length_nm)) / 1000.0
        w_um = max(0.005, float(width_nm) / 1000.0)
        r_ohm = lp.r_sheet_ohm_per_sq * (l_um / w_um)

        w_c_self = self._net_weights(net_name)[0]
        is_sens = net_name in self.sensitive_nets
        check_adj = is_sens or bool(self.diff_partners) or (w_c_self > 0.0) or (net_name in self.aggressor_nets)
        c_gnd_ff, c_couple_ff, k_agg_ff, shield_cov, victim_coupling_pen, agg_crosstalk_pen = (
            self._segment_coupling_and_shield(
                net_name, layer_name, seg_box, length_nm, width_nm, check_adjacent=check_adj
            )
        )

        # Shielding is NEVER a default cost reduction; ONLY nets in forced_shield_nets get unshielded_pen
        eta = self.eta_shield if (net_name in self.forced_shield_nets) else 0.0
        unshielded_pen = eta * (1.0 - shield_cov) * float(length_nm)
        agg_pen = (
            (w_c_self / 4.0) * self.gamma_aggressor * k_agg_ff
            if (net_name not in self.aggressor_nets and (w_c_self > 0.0 or is_sens))
            else 0.0
        )

        total_cost = (
            dir_cost * layer_mult * float(length_nm)
            + self.net_beta_c(net_name) * (c_gnd_ff + c_couple_ff)
            + self.net_beta_r(net_name) * r_ohm
            + agg_pen
            + agg_crosstalk_pen
            + unshielded_pen
            + victim_coupling_pen
        )
        return StepParasiticBreakdown(
            total_cost=max(0.0, total_cost),
            r_ohm=r_ohm,
            c_gnd_ff=c_gnd_ff,
            c_couple_ff=c_couple_ff,
            k_agg_ff=k_agg_ff,
            shield_coverage=shield_cov,
        )

    def evaluate_via_step(
        self,
        via_name: str,
        base_via_cost: float,
        net_name: Optional[str] = None,
    ) -> StepParasiticBreakdown:
        """Compute strictly non-negative net-weighted parasitic-aware via transition cost."""
        vp = self.via_params(via_name)
        bc = self.net_beta_c(net_name) if net_name is not None else self.beta_c
        br = self.net_beta_r(net_name) if net_name is not None else self.beta_r
        total = max(1.0, base_via_cost + bc * vp.via_c_ff + br * vp.via_r_ohm)
        return StepParasiticBreakdown(
            total_cost=total,
            r_ohm=vp.via_r_ohm,
            c_gnd_ff=vp.via_c_ff,
            c_couple_ff=0.0,
            k_agg_ff=0.0,
            shield_coverage=1.0,
        )

    def extract_net_parasitics(self, net_name: str) -> NetParasitics:
        """Compute full net-level R_eff, C_gnd, C_couple, K_clk, and via counts."""
        cached = self._net_cache.get(net_name)
        if cached is not None:
            return cached

        wires_by_layer = self._routed_boxes_by_net.get(net_name, {})
        vias_by_layer = self._routed_vias_by_net.get(net_name, {})

        total_r = 0.0
        total_cgnd = 0.0
        total_ccouple = 0.0
        total_kagg = 0.0
        total_wl = 0

        for lname, boxes in wires_by_layer.items():
            lp = self.layer_params(lname)
            for b in boxes:
                length_nm = max(b.width, b.height)
                width_nm = max(1, min(b.width, b.height))
                total_wl += length_nm
                total_r += lp.r_sheet_ohm_per_sq * (length_nm / float(width_nm))
                cg, cc, ka, _, _, _ = self._segment_coupling_and_shield(net_name, lname, b, length_nm, width_nm)
                total_cgnd += cg
                total_ccouple += cc
                total_kagg += ka

        via_counts: Dict[str, int] = {}
        for vname, vboxes in vias_by_layer.items():
            cnt = len(vboxes)
            if cnt > 0:
                via_counts[vname] = cnt
                vp = self.via_params(vname)
                total_r += cnt * vp.via_r_ohm
                total_cgnd += cnt * vp.via_c_ff

        res = NetParasitics(
            net_name=net_name,
            r_eff_ohm=round(total_r, 6),
            c_gnd_ff=round(total_cgnd, 6),
            c_couple_ff=round(total_ccouple, 6),
            c_total_ff=round(total_cgnd + total_ccouple, 6),
            k_clk_ff=round(total_kagg, 6),
            wirelength_nm=total_wl,
            via_counts_by_layer=via_counts,
        )
        self._net_cache[net_name] = res
        return res


def extract_layout_parasitics(
    db: HierDB,
    wires_by_net: Optional[Dict[str, List[RoutedWire]]] = None,
    vias_by_net: Optional[Dict[str, List[RoutedVia]]] = None,
) -> Dict[str, NetParasitics]:
    """Build a fresh `GridParasiticField` over committed routed geometry and extract all net parasitics."""
    field = GridParasiticField(db)
    w_src = wires_by_net if wires_by_net is not None else db.routed_wires
    v_src = vias_by_net if vias_by_net is not None else db.routed_vias
    for net_name in sorted(set(w_src.keys()) | set(v_src.keys())):
        for rw in w_src.get(net_name, ()):
            field.commit_wire(net_name, rw.layer_name, rw.box)
        for rv in v_src.get(net_name, ()):
            field.commit_via(
                net_name,
                rv.via_name,
                rv.cut_box,
                rv.lower_metal,
                rv.lower_pad,
                rv.upper_metal,
                rv.upper_pad,
            )
    out: Dict[str, NetParasitics] = {}
    for net_name in sorted(db.nets.keys()):
        out[net_name] = field.extract_net_parasitics(net_name)
    return out
