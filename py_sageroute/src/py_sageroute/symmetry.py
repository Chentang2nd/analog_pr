"""Symmetry axis detection and full/partial/central symmetry constraint analysis."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .db import Box, HierDB, PairTransform, Pin


@dataclass(frozen=True)
class SymmetryAxis:
    """Detected global symmetry transformation."""

    mode: str  # "vertical_mirror", "horizontal_mirror", or "central"
    axis_x: int
    axis_y: int = 0

    def reflect_point(self, x: int, y: int) -> Tuple[int, int]:
        if self.mode == "vertical_mirror":
            return (2 * self.axis_x - x, y)
        if self.mode == "horizontal_mirror":
            return (x, 2 * self.axis_y - y)
        if self.mode == "central":
            return (2 * self.axis_x - x, 2 * self.axis_y - y)
        return (x, y)

    def reflect_box(self, box: Box) -> Box:
        p0 = self.reflect_point(box.xmin, box.ymin)
        p1 = self.reflect_point(box.xmax, box.ymax)
        return Box(min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1]))

    def to_transform(self) -> PairTransform:
        return PairTransform(
            kind=self.mode,
            axis_x_2=2 * self.axis_x,
            axis_y_2=2 * self.axis_y,
        )


@dataclass
class SymmetricNetSpec:
    """Symmetry classification for a net pair `(net_a, net_b)` or self-symmetric net `(net_a, net_a)`."""

    net_a: str
    net_b: str
    is_self_symmetric: bool
    is_partial: bool
    matched_pin_pairs: List[Tuple[int, int]] = field(default_factory=list)
    unmatched_pins_a: List[int] = field(default_factory=list)
    unmatched_pins_b: List[int] = field(default_factory=list)
    transform: Optional[PairTransform] = None


@dataclass
class SymmetryPlan:
    """Complete symmetry plan extracted from placement + symmetry JSON specs."""

    axis: Optional[SymmetryAxis]
    net_specs: List[SymmetricNetSpec] = field(default_factory=list)
    paired_net_lookup: Dict[str, SymmetricNetSpec] = field(default_factory=dict)
    pair_transforms: List[PairTransform] = field(default_factory=list)
    net_transform_lookup: Dict[str, PairTransform] = field(default_factory=dict)
    device_transforms: Dict[Tuple[str, str], PairTransform] = field(default_factory=dict)


def detect_symmetry_axis(db: HierDB, tolerance_nm: int = 25) -> Optional[SymmetryAxis]:
    """Infer mirror or central symmetry axis from placed symmetric device groups."""
    grp = db.symmetry_device_groups.get(db.top_cell, {})
    if not grp:
        return None

    v_axes: Counter[int] = Counter()
    h_axes: Counter[int] = Counter()
    c_centers: Counter[Tuple[int, int]] = Counter()

    for inst_a_name, inst_b_name in grp.items():
        if inst_a_name not in db.instances or inst_b_name not in db.instances:
            continue
        ba = db.instances[inst_a_name].physical_bbox()
        bb = db.instances[inst_b_name].physical_bbox()
        mid_x = (ba.xmin + bb.xmax) // 2 if ba.xmin <= bb.xmin else (bb.xmin + ba.xmax) // 2
        mid_y = (ba.ymin + bb.ymax) // 2 if ba.ymin <= bb.ymin else (bb.ymin + ba.ymax) // 2

        if abs(ba.ymin - bb.ymin) <= tolerance_nm and abs(ba.ymax - bb.ymax) <= tolerance_nm:
            v_axes[mid_x] += 1
        elif abs(ba.xmin - bb.xmin) <= tolerance_nm and abs(ba.xmax - bb.xmax) <= tolerance_nm:
            h_axes[mid_y] += 1
        else:
            c_centers[(mid_x, mid_y)] += 1

    if db.config.symisland_is_vertical and v_axes:
        best_x = v_axes.most_common(1)[0][0]
        return SymmetryAxis(mode="vertical_mirror", axis_x=best_x, axis_y=0)
    if h_axes:
        best_y = h_axes.most_common(1)[0][0]
        return SymmetryAxis(mode="horizontal_mirror", axis_x=0, axis_y=best_y)
    if c_centers:
        cx, cy = c_centers.most_common(1)[0][0]
        return SymmetryAxis(mode="central", axis_x=cx, axis_y=cy)
    if v_axes:
        best_x = v_axes.most_common(1)[0][0]
        return SymmetryAxis(mode="vertical_mirror", axis_x=best_x, axis_y=0)
    return None


def _build_bidirectional_device_map(db: HierDB) -> Dict[str, str]:
    grp = db.symmetry_device_groups.get(db.top_cell, {})
    mapping: Dict[str, str] = {}
    for a, b in grp.items():
        mapping[a] = b
        mapping[b] = a
    return mapping


def match_pins_under_transform(
    pins_a: List[Pin],
    pins_b: List[Pin],
    transform: PairTransform,
    dev_map: Dict[str, str],
    geom_tol_nm: int = 20,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Match geometrically aligned pins between `net_a` and `net_b` under generalized `PairTransform`."""
    matched: List[Tuple[int, int]] = []
    used_a = set()
    used_b = set()

    # Pass 1: Structural device-pair + terminal port match verified against transform tolerance
    for pa in pins_a:
        if pa.is_io or pa.is_guard_ring or pa.instance_name is None:
            continue
        partner_inst = dev_map.get(pa.instance_name)
        if partner_inst is None:
            continue
        rx, ry = transform.apply_point(*pa.center)
        for pb in pins_b:
            if pb.idx in used_b or pb.is_io or pb.is_guard_ring:
                continue
            if pb.instance_name == partner_inst and pb.port_name == pa.port_name:
                bx, by = pb.center
                if abs(rx - bx) <= geom_tol_nm and abs(ry - by) <= geom_tol_nm:
                    if pa.idx not in used_a and pb.idx not in used_b:
                        used_a.add(pa.idx)
                        used_b.add(pb.idx)
                        matched.append((pa.idx, pb.idx))
                break

    # Pass 2: Pure geometric transform match for any remaining aligned pins
    for pa in pins_a:
        if pa.idx in used_a or pa.is_io or pa.is_guard_ring:
            continue
        rx, ry = transform.apply_point(*pa.center)
        best_pb: Optional[Pin] = None
        best_d = geom_tol_nm + 1
        for pb in pins_b:
            if pb.idx in used_b or pb.is_io or pb.is_guard_ring:
                continue
            bx, by = pb.center
            d = abs(rx - bx) + abs(ry - by)
            if abs(rx - bx) <= geom_tol_nm and abs(ry - by) <= geom_tol_nm and d < best_d:
                best_d = d
                best_pb = pb
        if best_pb is not None:
            used_a.add(pa.idx)
            used_b.add(best_pb.idx)
            matched.append((pa.idx, best_pb.idx))

    unmatched_a = [p.idx for p in pins_a if p.idx not in used_a and not p.is_io and not p.is_guard_ring]
    unmatched_b = [p.idx for p in pins_b if p.idx not in used_b and not p.is_io and not p.is_guard_ring]
    return matched, unmatched_a, unmatched_b


def match_pins_under_symmetry(
    pins_a: List[Pin],
    pins_b: List[Pin],
    axis: SymmetryAxis,
    dev_map: Dict[str, str],
    geom_tol_nm: int = 20,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Backward-compatible wrapper delegating to `match_pins_under_transform`."""
    return match_pins_under_transform(pins_a, pins_b, axis.to_transform(), dev_map, geom_tol_nm=geom_tol_nm)


def _count_pin_matches(db: HierDB, inst_a_name: str, inst_b_name: str, xform: PairTransform, tol: int = 25) -> int:
    ia = db.instances[inst_a_name]
    ib = db.instances[inst_b_name]
    pins_a = [db.pins[idx] for idx in ia.pin_indices if idx in db.pins]
    pins_b = [db.pins[idx] for idx in ib.pin_indices if idx in db.pins]
    hits = 0
    for pa in pins_a:
        rx, ry = xform.apply_point(*pa.center)
        for pb in pins_b:
            if pb.port_name == pa.port_name:
                bx, by = pb.center
                if abs(rx - bx) <= tol and abs(ry - by) <= tol:
                    hits += 1
                break
    return hits


def _infer_device_transforms(db: HierDB, axis: Optional[SymmetryAxis]) -> Tuple[Optional[SymmetryAxis], Dict[Tuple[str, str], PairTransform], List[PairTransform]]:
    """Combine explicit `db.pair_transforms` with inferred mirror or translation `PairTransform`s."""
    device_transforms: Dict[Tuple[str, str], PairTransform] = {}
    unique_transforms: List[PairTransform] = []

    def _add_unique(xf: PairTransform) -> None:
        sig = (xf.kind, xf.axis_x_2, xf.axis_y_2, xf.dx, xf.dy)
        if not any((u.kind, u.axis_x_2, u.axis_y_2, u.dx, u.dy) == sig for u in unique_transforms):
            unique_transforms.append(xf)

    for pt in db.pair_transforms:
        if pt.inst_a and pt.inst_b:
            device_transforms[(pt.inst_a, pt.inst_b)] = pt
            device_transforms[(pt.inst_b, pt.inst_a)] = pt.inverted()
        _add_unique(pt)

    # Infer axis from explicit mirror transforms if none detected yet
    eff_axis = axis
    if eff_axis is None:
        for pt in unique_transforms:
            if pt.is_mirror() and pt.axis_x_2 % 2 == 0 and pt.axis_y_2 % 2 == 0:
                eff_axis = SymmetryAxis(mode=pt.kind, axis_x=pt.axis_x_2 // 2, axis_y=pt.axis_y_2 // 2)
                break

    grp = db.symmetry_device_groups.get(db.top_cell, {})
    has_only_translation = bool(unique_transforms) and all(pt.kind == "translation" for pt in unique_transforms)
    inferred_translations = 0
    inferred_mirrors = 0

    # Pass 1: Check all pairs with `axis` vs `translation` to see if any pair is genuinely mirrored
    pair_entries: List[Tuple[str, str, PairTransform, int, PairTransform | None, int, bool]] = []
    for a, b in grp.items():
        if a not in db.instances or b not in db.instances or (a, b) in device_transforms or a == b:
            continue
        ia = db.instances[a]
        ib = db.instances[b]
        ba = ia.physical_bbox()
        bb = ib.physical_bbox()
        trans_xf = PairTransform(
            kind="translation",
            dx=bb.xmin - ba.xmin,
            dy=bb.ymin - ba.ymin,
            inst_a=a,
            inst_b=b,
        )
        trans_hits = _count_pin_matches(db, a, b, trans_xf)
        mirror_xf = eff_axis.to_transform() if eff_axis is not None else None
        mirror_hits = _count_pin_matches(db, a, b, mirror_xf) if mirror_xf is not None else -1
        same_orient = (ia.rotate_time == ib.rotate_time) and (ia.mirror_flag == ib.mirror_flag)
        pair_entries.append((a, b, trans_xf, trans_hits, mirror_xf, mirror_hits, same_orient))
        if mirror_xf is not None and (mirror_hits > trans_hits or (mirror_hits == trans_hits and not same_orient)):
            inferred_mirrors += 1

    # If a valid mirror/central axis exists (at least one pair is mirrored), bind all remaining pairs to that mirror axis
    # (never mix spurious translations into a global mirror layout unless explicitly provided in db.pair_transforms).
    # Only when NO mirror pair exists (`inferred_mirrors == 0`) do we infer pure translation transforms.
    for a, b in grp.items():
        if a not in db.instances or b not in db.instances or (a, b) in device_transforms:
            continue
        if a == b and eff_axis is not None:
            xf = eff_axis.to_transform()
            device_transforms[(a, b)] = xf
            _add_unique(xf)

    for a, b, trans_xf, trans_hits, mirror_xf, _mirror_hits, same_orient in pair_entries:
        if inferred_mirrors > 0 and mirror_xf is not None:
            chosen = PairTransform(
                kind=mirror_xf.kind,
                axis_x_2=mirror_xf.axis_x_2,
                axis_y_2=mirror_xf.axis_y_2,
                inst_a=a,
                inst_b=b,
            )
            device_transforms[(a, b)] = chosen
            device_transforms[(b, a)] = chosen.inverted()
            _add_unique(chosen)
        elif trans_hits > 0 or same_orient:
            ia_bb = db.instances[a].physical_bbox()
            ib_bb = db.instances[b].physical_bbox()
            if ia_bb.width == ib_bb.width and ia_bb.height == ib_bb.height:
                device_transforms[(a, b)] = trans_xf
                device_transforms[(b, a)] = trans_xf.inverted()
                _add_unique(trans_xf)
                inferred_translations += 1

    # If all pairs are pure translation (no mirror symmetry), clear global mirror axis
    if (has_only_translation and inferred_mirrors == 0) or (inferred_translations > 0 and inferred_mirrors == 0 and not any(u.is_mirror() for u in unique_transforms)):
        eff_axis = None

    return eff_axis, device_transforms, unique_transforms


def _select_transform_for_nets(
    db: HierDB,
    na: str,
    nb: str,
    dev_map: Dict[str, str],
    device_transforms: Dict[Tuple[str, str], PairTransform],
    axis: Optional[SymmetryAxis],
    unique_transforms: Sequence[PairTransform],
) -> Optional[PairTransform]:
    """Select the best `PairTransform` mapping pins of `na` onto pins of `nb`."""
    pins_a = db.net_pins(na)
    pins_b = db.net_pins(nb)
    insts_b = {p.instance_name for p in pins_b if p.instance_name is not None}

    votes: Counter[Tuple[str, int, int, int, int]] = Counter()
    by_sig: Dict[Tuple[str, int, int, int, int], PairTransform] = {}
    for pa in pins_a:
        if pa.instance_name is None:
            continue
        partner = dev_map.get(pa.instance_name)
        if partner and partner in insts_b and (pa.instance_name, partner) in device_transforms:
            xf = device_transforms[(pa.instance_name, partner)]
            sig = (xf.kind, xf.axis_x_2, xf.axis_y_2, xf.dx, xf.dy)
            votes[sig] += 1
            by_sig[sig] = xf

    if votes:
        best_sig = votes.most_common(1)[0][0]
        return by_sig[best_sig]
    if axis is not None:
        return axis.to_transform()
    if unique_transforms:
        # Pick transform maximizing pin matches between na and nb
        best_xf = unique_transforms[0]
        best_m = -1
        for cand_xf in (unique_transforms[0], unique_transforms[0].inverted()):
            m, _, _ = match_pins_under_transform(pins_a, pins_b, cand_xf, dev_map)
            if len(m) > best_m:
                best_m = len(m)
                best_xf = cand_xf
        return best_xf
    return None


def build_symmetry_plan(db: HierDB) -> SymmetryPlan:
    """Analyze device placement and symmetric net specifications to produce a `SymmetryPlan`."""
    raw_axis = detect_symmetry_axis(db)
    axis, device_transforms, unique_transforms = _infer_device_transforms(db, raw_axis)
    if axis is None and not unique_transforms:
        return SymmetryPlan(axis=None)

    dev_map = _build_bidirectional_device_map(db)
    plan = SymmetryPlan(
        axis=axis,
        pair_transforms=unique_transforms,
        device_transforms=device_transforms,
    )
    seen_nets = set()

    # 1. Explicit symmetric net pairs from `symmetric_net.json`
    for raw_a, raw_b in db.symmetric_net_pairs:
        na = db.resolve_net_name(raw_a)
        nb = db.resolve_net_name(raw_b)
        if na not in db.nets or nb not in db.nets:
            continue
        pins_a = db.net_pins(na)
        pins_b = db.net_pins(nb)
        is_self = na == nb
        xform = _select_transform_for_nets(db, na, nb, dev_map, device_transforms, axis, unique_transforms)
        if xform is None:
            continue
        matched, ua, ub = match_pins_under_transform(pins_a, pins_b, xform, dev_map)
        is_partial = bool(ua or ub)
        spec = SymmetricNetSpec(
            net_a=na,
            net_b=nb,
            is_self_symmetric=is_self,
            is_partial=is_partial,
            matched_pin_pairs=matched,
            unmatched_pins_a=ua,
            unmatched_pins_b=ub,
            transform=xform,
        )
        plan.net_specs.append(spec)
        plan.paired_net_lookup[na] = spec
        plan.paired_net_lookup[nb] = spec
        plan.net_transform_lookup[na] = xform
        plan.net_transform_lookup[nb] = xform.inverted()
        seen_nets.add(na)
        seen_nets.add(nb)

    # 2. Auto-detect self-symmetric internal/clock signal nets (e.g., `net0`, `net2`, `clk`)
    default_xf = axis.to_transform() if axis is not None else (unique_transforms[0] if unique_transforms else None)
    if default_xf is not None:
        for net_name, net in db.nets.items():
            if net_name in seen_nets or net.is_io or len(net.pin_indices) < 2:
                continue
            pins = db.net_pins(net_name)
            matched, ua, _ = match_pins_under_transform(pins, pins, default_xf, dev_map)
            non_trivial_pairs = [pair for pair in matched if pair[0] != pair[1]]
            if non_trivial_pairs:
                spec = SymmetricNetSpec(
                    net_a=net_name,
                    net_b=net_name,
                    is_self_symmetric=True,
                    is_partial=bool(ua),
                    matched_pin_pairs=matched,
                    unmatched_pins_a=ua,
                    unmatched_pins_b=[],
                    transform=default_xf,
                )
                plan.net_specs.append(spec)
                plan.paired_net_lookup[net_name] = spec
                plan.net_transform_lookup[net_name] = default_xf
                seen_nets.add(net_name)

    return plan
