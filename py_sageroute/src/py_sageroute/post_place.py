"""Post-placement geometry handler (`pp.gds` ingestion & standalone synthesis).

Handles:
1. Ingesting existing post-processed placement GDS (`--pp_gds`) and binding M6 Power Stripes
   to `io` nets (`VDD` top stripe, `VSS` bottom stripe) and Guard Ring M1 rings to `gnd` (`VSS`).
2. Generating NWELL enclosures, inner/outer Guard Rings (OD/PP/CO/M1), and top/bottom M6
   Power Stripes directly from placed devices when `--pp_gds` is not supplied.
3. Extracting layer-aware routing obstacles and sensitive-region keepouts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .db import Box, HierDB, Net, Pin, PinShape
from .gds_io import GdsPolygon


@dataclass
class PostPlaceSummary:
    """Summary of post-placement structures bound into `HierDB`."""

    used_existing_pp_gds: bool
    power_stripe_boxes: Dict[str, Box] = field(default_factory=dict)
    guard_ring_m1_boxes: List[Box] = field(default_factory=list)
    tagged_metal_boxes_by_net: Dict[str, List[Box]] = field(default_factory=dict)
    sensitive_keepout_boxes: List[Box] = field(default_factory=list)
    overall_bbox: Optional[Box] = None


def _compute_instances_bbox(db: HierDB) -> Box:
    boxes = [inst.physical_bbox() for inst in db.instances.values()]
    if not boxes:
        return Box(0, 0, 2000, 2000)
    return Box(
        min(b.xmin for b in boxes),
        min(b.ymin for b in boxes),
        max(b.xmax for b in boxes),
        max(b.ymax for b in boxes),
    )


def _generate_post_placement_polygons(db: HierDB) -> List[GdsPolygon]:
    """Synthesize NWELL, Guard Ring (OD/PP/CO/M1), and M6 Power Stripes when `pp.gds` is absent."""
    polys: List[GdsPolygon] = []
    inst_bb = _compute_instances_bbox(db)
    lm = db.rules.layer_map
    m1_w = db.rules.min_width_nm.get("M1", 90)

    # 1. Contiguous NWELL enclosure over PMOS instances
    pmos_boxes = [
        inst.physical_bbox()
        for inst in db.instances.values()
        if inst.model_name in db.rules.pmos_models
    ]
    if pmos_boxes and "NW" in lm:
        nw_margin = db.rules.nw_od_nm
        nw_box = Box(
            min(b.xmin for b in pmos_boxes) - nw_margin,
            min(b.ymin for b in pmos_boxes) - nw_margin,
            max(b.xmax for b in pmos_boxes) + nw_margin,
            max(b.ymax for b in pmos_boxes) + nw_margin,
        )
        polys.append(GdsPolygon.from_box(lm["NW"], 0, nw_box.xmin, nw_box.ymin, nw_box.xmax, nw_box.ymax))

    # 2. Outer Guard Ring around core bbox
    gr_pad = max(500, db.config.guard_ring_margin // 4)
    gx0 = inst_bb.xmin - gr_pad
    gy0 = inst_bb.ymin - gr_pad
    gx1 = inst_bb.xmax + gr_pad
    gy1 = inst_bb.ymax + gr_pad

    ring_boxes = [
        Box(gx0, gy0, gx0 + m1_w, gy1),  # left
        Box(gx1 - m1_w, gy0, gx1, gy1),  # right
        Box(gx0, gy0, gx1, gy0 + m1_w),  # bottom
        Box(gx0, gy1 - m1_w, gx1, gy1),  # top
    ]
    for rbox in ring_boxes:
        if "OD" in lm:
            od = rbox.expanded(30)
            polys.append(GdsPolygon.from_box(lm["OD"], 0, od.xmin, od.ymin, od.xmax, od.ymax))
        if "PP" in lm:
            pp = rbox.expanded(70)
            polys.append(GdsPolygon.from_box(lm["PP"], 0, pp.xmin, pp.ymin, pp.xmax, pp.ymax))
        if "M1" in lm:
            polys.append(GdsPolygon.from_box(lm["M1"], 0, rbox.xmin, rbox.ymin, rbox.xmax, rbox.ymax))

    # 3. Top and Bottom M6 Power Stripes (height = 20 * M1_min_w = 1800 nm, matching PANDA)
    top_metal = db.config.rlayer_max
    if top_metal in lm and len(db.config.io_nets) >= 1:
        stripe_h = 20 * m1_w
        stripe_gap = max(1800, db.config.guard_ring_margin)
        sx0 = gx0 - 15
        sx1 = gx1 + 15
        top_gds = lm[top_metal]
        top_dt = db.rules.metal_datatype(top_metal)
        # First IO net (VDD) at top
        polys.append(GdsPolygon.from_box(top_gds, top_dt, sx0, gy1 + stripe_gap, sx1, gy1 + stripe_gap + stripe_h))
        # Second IO net (VSS) at bottom
        if len(db.config.io_nets) >= 2:
            polys.append(
                GdsPolygon.from_box(top_gds, top_dt, sx0, gy0 - stripe_gap - stripe_h, sx1, gy0 - stripe_gap)
            )

    return polys


def _group_connected_boxes(boxes: List[Box]) -> List[List[Box]]:
    n = len(boxes)
    if n <= 1:
        return [list(boxes)] if n == 1 else []
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if boxes[i].intersects(boxes[j], proper=False):
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[ri] = rj

    comps: Dict[int, List[Box]] = {}
    for i, b in enumerate(boxes):
        comps.setdefault(_find(i), []).append(b)
    return list(comps.values())


def prepare_post_placement(db: HierDB, enable_sensitive_keepout: bool = False) -> PostPlaceSummary:
    """Bind post-placement polygons (`pp.gds`, `pp.json`, or synthesized) into `HierDB` pins and obstacles."""
    used_existing = len(db.post_place_polygons) > 0
    if not used_existing:
        db.post_place_polygons = _generate_post_placement_polygons(db)

    lm = db.rules.layer_map
    nw_gds = lm.get("NW", 3)
    m1_gds = lm.get("M1", 31)
    top_metal_name = db.config.rlayer_max
    top_metal_gds = lm.get(top_metal_name, 36)

    # Collect NWELL boxes for protective VDD/NW-interior discrimination
    nw_boxes: List[Box] = list(db.nwell_boxes)
    for poly in db.post_place_polygons:
        if poly.layer == nw_gds:
            nb = Box(*poly.bbox)
            if nb not in nw_boxes:
                nw_boxes.append(nb)
    db.nwell_boxes = nw_boxes

    # Map existing post_place_polygons by (gds_layer, box) to avoid duplicating polygons
    existing_poly_keys: Set[Tuple[int, Box]] = {
        (p.layer, Box(*p.bbox)) for p in db.post_place_polygons
    }

    # Index explicitly tagged post-placement metals from `pp.json`
    tagged_by_net_layer: Dict[Tuple[str, str, int], List[Tuple[Box, str]]] = {}
    tagged_stripe_nets: Dict[str, List[Box]] = {}
    tagged_m1_boxes: List[Box] = []
    for tm in db.tagged_post_metals:
        resolved_net = db.resolve_net_name(tm.net)
        glayer = tm.gds_layer or lm.get(tm.layer, m1_gds)
        dt = tm.datatype if db.rules.rule_mode == "pdk-accurate" else 0
        if (glayer, tm.box) not in existing_poly_keys:
            db.post_place_polygons.append(
                GdsPolygon.from_box(glayer, dt, tm.box.xmin, tm.box.ymin, tm.box.xmax, tm.box.ymax)
            )
            existing_poly_keys.add((glayer, tm.box))
        if tm.layer == top_metal_name or tm.role == "power_stripe":
            tagged_stripe_nets.setdefault(resolved_net, []).append(tm.box)
        else:
            tagged_by_net_layer.setdefault((resolved_net, tm.layer, glayer), []).append((tm.box, tm.role))
            if tm.layer == "M1":
                tagged_m1_boxes.append(tm.box)

    # Also ensure tagged vias (if any) are present in post_place_polygons
    for tv in db.tagged_post_vias:
        glayer = tv.gds_layer or lm.get(tv.layer, 30)
        dt = tv.datatype if db.rules.rule_mode == "pdk-accurate" else 0
        if (glayer, tv.box) not in existing_poly_keys:
            db.post_place_polygons.append(
                GdsPolygon.from_box(glayer, dt, tv.box.xmin, tv.box.ymin, tv.box.xmax, tv.box.ymax)
            )
            existing_poly_keys.add((glayer, tv.box))

    # Identify M6 power stripes and remaining untagged M1 polygons in post_place_polygons
    stripe_candidates: List[Box] = []
    gr_m1_boxes: List[Box] = []
    for poly in db.post_place_polygons:
        b = Box(*poly.bbox)
        if poly.layer == top_metal_gds and b.width >= 2000 and b.height >= 400:
            if not any(b == sb for sboxes in tagged_stripe_nets.values() for sb in sboxes):
                stripe_candidates.append(b)
        elif poly.layer == m1_gds:
            # Skip any M1 already explicitly tagged by `tagged_post_metals`
            if any(b == tb or tb.contains_box(b) for tb in tagged_m1_boxes):
                continue
            # Protective check: never blindly bind M1 boxes strictly inside NW (N+ well pickup / PMOS dummy) to VSS!
            if any(nw.contains_box(b) for nw in nw_boxes):
                continue
            gr_m1_boxes.append(b)

    # Sort untagged stripe candidates by y: highest y -> first non-ground IO net (VDD), lowest y -> gnd net (VSS)
    stripe_boxes_by_net: Dict[str, Box] = {}
    all_stripe_boxes_by_net: Dict[str, List[Box]] = {k: list(v) for k, v in tagged_stripe_nets.items()}
    if stripe_candidates:
        stripe_candidates_sorted = sorted(stripe_candidates, key=lambda b: b.center[1], reverse=True)
        non_gnd_io = [n for n in db.config.io_nets if n != db.config.gnd_net]
        if non_gnd_io and len(stripe_candidates_sorted) >= 1 and non_gnd_io[0] not in all_stripe_boxes_by_net:
            all_stripe_boxes_by_net[non_gnd_io[0]] = [stripe_candidates_sorted[0]]
        if db.config.gnd_net in db.config.io_nets and len(stripe_candidates_sorted) >= 2 and db.config.gnd_net not in all_stripe_boxes_by_net:
            all_stripe_boxes_by_net[db.config.gnd_net] = [stripe_candidates_sorted[-1]]

    for net_name, boxes in all_stripe_boxes_by_net.items():
        if boxes:
            stripe_boxes_by_net[net_name] = boxes[0]

    next_pin_id = (max(db.pins.keys()) + 1) if db.pins else 0

    def _ensure_net(net_name: str) -> None:
        if net_name not in db.nets:
            db.nets[net_name] = Net(
                name=net_name,
                is_power=(net_name != db.config.gnd_net),
                is_ground=(net_name == db.config.gnd_net),
                is_io=(net_name in db.config.io_nets or net_name in ("VDD", "VSS")),
                is_external_port=True,
            )

    # Register Power Stripes as IO Pins on their respective nets
    for net_name, sboxes in all_stripe_boxes_by_net.items():
        _ensure_net(net_name)
        io_pin = Pin(
            idx=next_pin_id,
            name=f"{db.top_cell}_IO_{net_name}",
            net_name=net_name,
            instance_name=None,
            port_name=net_name,
            shapes=[PinShape(layer_name=top_metal_name, gds_layer=top_metal_gds, box=sb) for sb in sboxes],
            is_io=True,
            role="power_stripe",
        )
        db.pins[next_pin_id] = io_pin
        db.nets[net_name].pin_indices.append(next_pin_id)
        next_pin_id += 1

    # Register explicitly tagged post-placement metals strictly by their declared net (preventing VDD-VSS short!)
    tagged_boxes_summary: Dict[str, List[Box]] = {}
    for (net_name, lname, glayer), items in sorted(tagged_by_net_layer.items()):
        _ensure_net(net_name)
        boxes = [b for b, _ in items]
        roles = [r for _, r in items if r]
        role_str = roles[0] if roles else "tagged_post"
        tagged_boxes_summary.setdefault(net_name, []).extend(boxes)
        for comp_idx, comp_boxes in enumerate(_group_connected_boxes(boxes)):
            t_pin = Pin(
                idx=next_pin_id,
                name=f"{db.top_cell}_TAG_{net_name}_{lname}_{comp_idx}",
                net_name=net_name,
                instance_name=None,
                port_name=role_str.upper() if role_str else "TAP",
                shapes=[PinShape(layer_name=lname, gds_layer=glayer, box=b) for b in comp_boxes],
                is_guard_ring=True,
                role=role_str,
            )
            db.pins[next_pin_id] = t_pin
            db.nets[net_name].pin_indices.append(next_pin_id)
            next_pin_id += 1

    # Register remaining untagged Guard Ring M1 strips on ground net (`VSS`)
    gnd_name = db.config.gnd_net
    if gr_m1_boxes and gnd_name in db.nets:
        for ring_idx, boxes in enumerate(_group_connected_boxes(gr_m1_boxes)):
            gr_pin = Pin(
                idx=next_pin_id,
                name=f"{db.top_cell}_GR_{ring_idx}",
                net_name=gnd_name,
                instance_name=None,
                port_name="GR",
                shapes=[PinShape(layer_name="M1", gds_layer=m1_gds, box=b) for b in boxes],
                is_guard_ring=True,
                role="guard_ring",
            )
            db.pins[next_pin_id] = gr_pin
            db.nets[gnd_name].pin_indices.append(next_pin_id)
            next_pin_id += 1

    # Optional sensitive-area keepout boxes over symmetric differential pair active cores,
    # paired with allowed nets (pins of the pair + their symmetric partner nets) so own-pin access is never blocked.
    if enable_sensitive_keepout:
        db.sensitive_boxes.clear()
        db.sensitive_box_allowed_nets.clear()
        sym_net_partner: Dict[str, str] = {}
        for s_a, s_b in db.symmetric_net_pairs:
            na = db.resolve_net_name(s_a)
            nb = db.resolve_net_name(s_b)
            sym_net_partner[na] = nb
            sym_net_partner[nb] = na

        sym_grp = db.symmetry_device_groups.get(db.top_cell, {})
        for a, b in sym_grp.items():
            if a in db.instances and b in db.instances and a < b:
                allowed: Set[str] = set()
                for inst_name in (a, b):
                    for _pl, net_n in db.instances[inst_name].ports_by_index:
                        allowed.add(net_n)
                        if net_n in sym_net_partner:
                            allowed.add(sym_net_partner[net_n])
                for inst_name in (a, b):
                    db.sensitive_boxes.append(db.instances[inst_name].physical_bbox())
                    db.sensitive_box_allowed_nets.append(set(allowed))

    all_polys = db.base_polygons + db.post_place_polygons
    overall_bb: Optional[Box] = None
    if all_polys:
        overall_bb = Box(
            min(p.bbox[0] for p in all_polys),
            min(p.bbox[1] for p in all_polys),
            max(p.bbox[2] for p in all_polys),
            max(p.bbox[3] for p in all_polys),
        )

    return PostPlaceSummary(
        used_existing_pp_gds=used_existing,
        power_stripe_boxes=stripe_boxes_by_net,
        guard_ring_m1_boxes=gr_m1_boxes,
        tagged_metal_boxes_by_net=tagged_boxes_summary,
        sensitive_keepout_boxes=list(db.sensitive_boxes),
        overall_bbox=overall_bb,
    )
