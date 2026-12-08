"""Core 1-nm integer DBU placement primitives, configs, rigid transforms, and PlaceHierDB."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .gds_io import GdsCell, GdsPolygon, GdsText
from .pdk_rules import (
    UnifiedTechRules,
    ViaRule,
    extract_via_rules,
    get_datatype as _pdk_get_datatype,
    get_layer_id as _pdk_get_layer_id,
    get_min_width_nm as _pdk_get_min_width_nm,
    get_pdk_metal_spacing_nm as _pdk_get_metal_spacing_nm,
    get_raw_spacing_nm as _pdk_get_raw_spacing_nm,
)


@dataclass(frozen=True)
class Box:
    """Axis-aligned integer rectangle in 1-nm database units (DBU)."""

    xmin: int
    ymin: int
    xmax: int
    ymax: int

    def __post_init__(self) -> None:
        if self.xmin > self.xmax or self.ymin > self.ymax:
            object.__setattr__(self, "xmin", min(self.xmin, self.xmax))
            object.__setattr__(self, "xmax", max(self.xmin, self.xmax))
            object.__setattr__(self, "ymin", min(self.ymin, self.ymax))
            object.__setattr__(self, "ymax", max(self.ymin, self.ymax))

    @property
    def width(self) -> int:
        return self.xmax - self.xmin

    @property
    def height(self) -> int:
        return self.ymax - self.ymin

    @property
    def center(self) -> Tuple[int, int]:
        return ((self.xmin + self.xmax) // 2, (self.ymin + self.ymax) // 2)

    @property
    def center_f(self) -> Tuple[float, float]:
        return (0.5 * (self.xmin + self.xmax), 0.5 * (self.ymin + self.ymax))

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def contains_point(self, x: int, y: int) -> bool:
        return self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax

    def contains_box(self, other: "Box") -> bool:
        return (
            self.xmin <= other.xmin
            and self.xmax >= other.xmax
            and self.ymin <= other.ymin
            and self.ymax >= other.ymax
        )

    def intersects(self, other: "Box", proper: bool = False) -> bool:
        """Return True if boxes touch/overlap (`proper=False`) or share positive area (`proper=True`)."""
        if proper:
            return (
                self.xmin < other.xmax
                and self.xmax > other.xmin
                and self.ymin < other.ymax
                and self.ymax > other.ymin
            )
        return (
            self.xmin <= other.xmax
            and self.xmax >= other.xmin
            and self.ymin <= other.ymax
            and self.ymax >= other.ymin
        )

    def overlap_area(self, other: "Box") -> int:
        ox = max(0, min(self.xmax, other.xmax) - max(self.xmin, other.xmin))
        oy = max(0, min(self.ymax, other.ymax) - max(self.ymin, other.ymin))
        return ox * oy

    def gap_xy(self, other: "Box") -> Tuple[int, int]:
        """Return non-negative `(dx, dy)` edge-to-edge separation; `(0, 0)` if touching/overlapping."""
        dx = max(0, other.xmin - self.xmax, self.xmin - other.xmax)
        dy = max(0, other.ymin - self.ymax, self.ymin - other.ymax)
        return (dx, dy)

    def euclidean_distance(self, other: "Box") -> float:
        dx, dy = self.gap_xy(other)
        if dx == 0:
            return float(dy)
        if dy == 0:
            return float(dx)
        return math.hypot(dx, dy)

    def expanded(self, dx: int, dy: Optional[int] = None) -> "Box":
        ey = dx if dy is None else dy
        return Box(self.xmin - dx, self.ymin - ey, self.xmax + dx, self.ymax + ey)

    def translated(self, dx: int, dy: int) -> "Box":
        return Box(self.xmin + dx, self.ymin + dy, self.xmax + dx, self.ymax + dy)

    def overlaps(self, other: "Box") -> bool:
        return self.intersects(other, proper=True)

    def touches_or_overlaps(self, other: "Box") -> bool:
        return self.intersects(other, proper=False)

    def union(self, other: "Box") -> "Box":
        return Box(
            min(self.xmin, other.xmin),
            min(self.ymin, other.ymin),
            max(self.xmax, other.xmax),
            max(self.ymax, other.ymax),
        )

    def to_list(self) -> List[int]:
        return [self.xmin, self.ymin, self.xmax, self.ymax]


@dataclass
class PlacementRules(UnifiedTechRules):
    """Technology rules normalized to integer 1-nm DBU (`lef.json`), inheriting `UnifiedTechRules`."""

    def is_pmos(self, model_name: str) -> bool:
        m = model_name.lower()
        return model_name in self.pmos_models or any(p.lower() == m for p in self.pmos_models) or "pch" in m

    def is_nmos(self, model_name: str) -> bool:
        m = model_name.lower()
        return model_name in self.nmos_models or any(n.lower() == m for n in self.nmos_models) or "nch" in m

    def get_via_rules(self) -> Dict[str, ViaRule]:
        return extract_via_rules(self)


@dataclass
class SharedConfig:
    """Shared PANDA SA & post-placement parameters (`allconfig.json`)."""

    sa_actions: List[int] = field(default_factory=lambda: [2, 4, 6, 7])
    sa_initial_T: float = 100.0
    sa_min_T: float = 0.3
    sa_cooling_rate: float = 0.3
    sa_moves_per_T_factor: int = 2
    sa_seed: int = 20
    symisland_is_vertical: bool = True
    guard_ring_margin: int = 2000
    route_magnitude: int = 200
    grid_step: int = 200
    big_grid_step: int = 1000
    wire_width: int = 240
    power_wire_width: int = 240
    min_spacing: int = 1500
    rlayer_min: str = "M1"
    rlayer_max: str = "M6"
    gnd_net: str = "VSS"
    io_nets: List[str] = field(default_factory=lambda: ["VDD", "VSS"])
    lvs_pins: List[str] = field(default_factory=list)
    technology_node: str = "T65"
    min_x: int = -30000
    min_y: int = -30000
    max_x: int = 60000
    max_y: int = 60000
    shield_nets: List[str] = field(default_factory=list)
    dummy_lvs_marker: Optional[Tuple[int, int]] = None
    vos_budget_mv: float = 2.0
    vov_mv: float = 100.0


@dataclass
class PlacePRConfig:
    """Analytical global placement & Augmented-Lagrangian parameters (`placepr.json`)."""

    maxIters: int = 200
    optimAlg: str = "Adam"
    adamLR: float = 200.0
    adamBeta1: float = 0.9
    adamBeta2: float = 0.999
    useLSEWL: bool = True
    useOverlap: bool = True
    useHier: bool = False
    useSym: bool = True
    useSSF: bool = False
    useCluster: bool = False
    useCollinear: bool = False
    useBoundary: bool = False
    useArray: bool = False
    useHierOVL: bool = False
    maxLambda: float = 30.0
    lambdaStrategy: str = "magical"
    softZeta: float = 0.98
    hardEta: float = 0.05
    thresOBJ: float = 1.0
    thresOVL: float = 0.05
    thresSYM: float = 0.05
    updateInterval: int = 3
    initWLGamma: float = 1.0
    initOVLGamma: float = 1.0
    ssStrategy: str = "linesearch"
    lsRule: str = "Armijo"
    initAlpha: float = 100.0
    multipAlpha: float = 0.5
    minAlpha: float = 0.1
    lsConst1: float = 0.8
    dspacing: int = 2000
    cspacing: int = 2000
    pmos_expansion: int = 160


@dataclass
class PCellTemplate:
    """Flattened physical PCell template loaded from `pcells/<subckt>__<inst>.gds`."""

    cell_name: str
    instance_name: str
    model_name: str
    raw_bbox: Box
    polygons: List[GdsPolygon]
    texts: List[GdsText]
    port_shapes_raw: Dict[str, List[Tuple[str, int, Box]]] = field(default_factory=dict)
    od_boxes_raw: List[Box] = field(default_factory=list)
    nw_boxes_raw: List[Box] = field(default_factory=list)

    @property
    def raw_width(self) -> int:
        return self.raw_bbox.width

    @property
    def raw_height(self) -> int:
        return self.raw_bbox.height


def transform_point_panda(
    x_raw: int,
    y_raw: int,
    raw_bbox: Box,
    placed_x: int,
    placed_y: int,
    rotate_time: int = 0,
    mirror_flag: int = 0,
) -> Tuple[int, int]:
    """Exact PANDA 2D rigid transformation verified against `double_tail_comparator.gp.gds`.

    1. Normalize raw PCell coordinates to `[0, W] x [0, H]` via `(u, v) = (x_raw - xmin, y_raw - ymin)`.
    2. Apply horizontal mirror if `mirror_flag == 1`: `u1 = W - u`, `v1 = v`.
    3. Apply clockwise rotation `rotate_time in {0, 90, 180, 270}` preserving lower-left `(0, 0)`:
       - `0`:   `(u2, v2) = (u1, v1)`
       - `90`:  `(u2, v2) = (v1, W - u1)`  (swaps physical dimensions to `(H, W)`)
       - `180`: `(u2, v2) = (W - u1, H - v1)`
       - `270`: `(u2, v2) = (H - v1, u1)`  (swaps physical dimensions to `(H, W)`)
    4. Translate by `(placed_x, placed_y)`.
    """
    w = raw_bbox.width
    h = raw_bbox.height
    u = x_raw - raw_bbox.xmin
    v = y_raw - raw_bbox.ymin
    u1 = (w - u) if mirror_flag else u
    v1 = v
    rot = int(rotate_time) % 360
    if rot == 0:
        u2, v2 = u1, v1
    elif rot == 90:
        u2, v2 = v1, w - u1
    elif rot == 180:
        u2, v2 = w - u1, h - v1
    elif rot == 270:
        u2, v2 = h - v1, u1
    else:
        raise ValueError(f"Unsupported rotate_time={rotate_time}; expected 0, 90, 180, or 270")
    return (placed_x + u2, placed_y + v2)


def transform_box_panda(
    box_raw: Box,
    raw_bbox: Box,
    placed_x: int,
    placed_y: int,
    rotate_time: int = 0,
    mirror_flag: int = 0,
) -> Box:
    p0 = transform_point_panda(box_raw.xmin, box_raw.ymin, raw_bbox, placed_x, placed_y, rotate_time, mirror_flag)
    p1 = transform_point_panda(box_raw.xmax, box_raw.ymax, raw_bbox, placed_x, placed_y, rotate_time, mirror_flag)
    return Box(min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1]))


def transform_polygon_panda(
    poly: GdsPolygon,
    raw_bbox: Box,
    placed_x: int,
    placed_y: int,
    rotate_time: int = 0,
    mirror_flag: int = 0,
) -> GdsPolygon:
    pts = tuple(
        transform_point_panda(px, py, raw_bbox, placed_x, placed_y, rotate_time, mirror_flag)
        for px, py in poly.points
    )
    return GdsPolygon(layer=poly.layer, datatype=poly.datatype, points=pts)


def mirror_partner_orientation(
    rotate_time: int,
    mirror_flag: int,
    vertical_axis: bool = True,
) -> Tuple[int, int]:
    """Compute the exact reflected partner `(rotate_time, mirror_flag)` on $D_4$.

    Algebraic identity under `transform_point_panda` for EVERY raw point `(x_raw, y_raw)`:
    - Across a vertical mirror axis `x = axis_x` (`x_L + x_R + W_phys == 2 * axis_x`, `y_L == y_R`):
      `rot_R = (360 - rot_L) % 360`, `mir_R = 1 - mir_L`
      (fixes native PANDA's `90 <-> 90` Y-flip bug by mapping `90, mir=1 <-> 270, mir=0`).
    - Across a horizontal mirror axis `y = axis_y` (`x_B == x_T`, `y_B + y_T + H_phys == 2 * axis_y`):
      `rot_T = (180 - rot_B) % 360`, `mir_T = 1 - mir_B`.
    """
    rot = int(rotate_time) % 360
    mir = 1 if mirror_flag else 0
    if vertical_axis:
        return ((360 - rot) % 360, 1 - mir)
    return ((180 - rot) % 360, 1 - mir)


@dataclass
class PlacePin:
    """Logical device terminal pin (`<top>_<inst>_<term_idx>`) bound to PCell port boxes."""

    idx: int
    name: str
    net_name: str
    instance_name: str
    port_name: str
    term_index: int
    raw_boxes: List[Tuple[str, int, Box]] = field(default_factory=list)

    def offset_from_origin(self, inst: "PlaceInstance") -> Tuple[float, float]:
        """Exact pin centroid offset `(dx, dy)` relative to `(inst.x, inst.y)` under current orientation."""
        tmpl = inst.active_template()
        if tmpl is None or not self.raw_boxes:
            pw, ph = inst.physical_size()
            return (0.5 * pw, 0.5 * ph)
        cxs: List[float] = []
        cys: List[float] = []
        for _, _, rbox in self.raw_boxes:
            tbox = transform_box_panda(rbox, tmpl.raw_bbox, 0, 0, inst.rotate_time, inst.mirror_flag)
            cx, cy = tbox.center_f
            cxs.append(cx)
            cys.append(cy)
        return (sum(cxs) / len(cxs), sum(cys) / len(cys))

    def transformed_boxes(self, inst: "PlaceInstance") -> List[Tuple[str, int, Box]]:
        tmpl = inst.active_template()
        if tmpl is None:
            return []
        return [
            (
                lname,
                glayer,
                transform_box_panda(rbox, tmpl.raw_bbox, inst.x, inst.y, inst.rotate_time, inst.mirror_flag),
            )
            for lname, glayer, rbox in self.raw_boxes
        ]


@dataclass
class PlaceInstance:
    """Placeable device/subcircuit instance in `PlaceHierDB`."""

    idx: int  # 1-based Cell index matching PANDA HierDB
    hier_name: str
    instance_name: str
    subckt_name: str
    model_name: str
    ports_by_index: List[Tuple[str, str]]  # [(port_label, hier_net_name), ...]
    params: Dict[str, str] = field(default_factory=dict)
    x: int = 0
    y: int = 0
    rotate_time: int = 0
    mirror_flag: int = 0
    template: Optional[PCellTemplate] = None
    variants: List[PCellTemplate] = field(default_factory=list)
    variant_idx: int = 0
    pin_indices: List[int] = field(default_factory=list)
    fallback_width: int = 1650
    fallback_height: int = 980

    def active_template(self) -> Optional[PCellTemplate]:
        if self.variants and 0 <= self.variant_idx < len(self.variants):
            return self.variants[self.variant_idx]
        return self.template

    def physical_size(self) -> Tuple[int, int]:
        tmpl = self.active_template()
        rw = tmpl.raw_width if tmpl is not None else self.fallback_width
        rh = tmpl.raw_height if tmpl is not None else self.fallback_height
        rot = int(self.rotate_time) % 360
        if rot in (90, 270):
            return (rh, rw)
        return (rw, rh)

    @property
    def width(self) -> int:
        return self.physical_size()[0]

    @property
    def height(self) -> int:
        return self.physical_size()[1]

    def physical_bbox(self) -> Box:
        pw, ph = self.physical_size()
        return Box(self.x, self.y, self.x + pw, self.y + ph)

    @property
    def bbox(self) -> Box:
        return self.physical_bbox()

    def set_variant(self, idx: int, pins: Dict[int, PlacePin]) -> None:
        if not self.variants or idx < 0 or idx >= len(self.variants):
            return
        self.variant_idx = idx
        tmpl = self.variants[idx]
        self.template = tmpl
        for pidx in self.pin_indices:
            pin = pins[pidx]
            pin.raw_boxes = list(tmpl.port_shapes_raw.get(pin.port_name, []))

    def transformed_polygons(self) -> List[GdsPolygon]:
        tmpl = self.active_template()
        if tmpl is None:
            return []
        return [
            transform_polygon_panda(p, tmpl.raw_bbox, self.x, self.y, self.rotate_time, self.mirror_flag)
            for p in tmpl.polygons
        ]

    def transformed_texts(self) -> List[GdsText]:
        tmpl = self.active_template()
        if tmpl is None:
            return []
        return [
            GdsText(
                layer=t.layer,
                texttype=t.texttype,
                position=transform_point_panda(
                    t.position[0],
                    t.position[1],
                    tmpl.raw_bbox,
                    self.x,
                    self.y,
                    self.rotate_time,
                    self.mirror_flag,
                ),
                string=t.string,
            )
            for t in tmpl.texts
        ]

    def transformed_port_boxes(self) -> Dict[str, List[Tuple[str, int, Box]]]:
        tmpl = self.active_template()
        if tmpl is None:
            return {}
        out: Dict[str, List[Tuple[str, int, Box]]] = {}
        for plabel, items in tmpl.port_shapes_raw.items():
            out[plabel] = [
                (
                    lname,
                    glayer,
                    transform_box_panda(rbox, tmpl.raw_bbox, self.x, self.y, self.rotate_time, self.mirror_flag),
                )
                for lname, glayer, rbox in items
            ]
        return out

    def transformed_od_boxes(self) -> List[Box]:
        tmpl = self.active_template()
        if tmpl is None:
            return []
        return [
            transform_box_panda(b, tmpl.raw_bbox, self.x, self.y, self.rotate_time, self.mirror_flag)
            for b in tmpl.od_boxes_raw
        ]

    def transformed_nw_boxes(self) -> List[Box]:
        tmpl = self.active_template()
        if tmpl is None:
            return []
        return [
            transform_box_panda(b, tmpl.raw_bbox, self.x, self.y, self.rotate_time, self.mirror_flag)
            for b in tmpl.nw_boxes_raw
        ]


@dataclass
class DummyInstance:
    """Static power-tied dummy transistor placed for diffusion-chain / neighborhood symmetry."""

    name: str
    model_name: str
    polarity: int  # +1 PMOS, -1 NMOS
    tie_net: str   # "VDD" or "VSS"
    x: int = 0
    y: int = 0
    rotate_time: int = 0
    mirror_flag: int = 0
    template: Optional[PCellTemplate] = None
    role: str = "chain_end_dummy"

    def physical_size(self) -> Tuple[int, int]:
        if self.template is None:
            return (940, 980)
        rw, rh = self.template.raw_width, self.template.raw_height
        return (rh, rw) if (int(self.rotate_time) % 360) in (90, 270) else (rw, rh)

    @property
    def width(self) -> int:
        return self.physical_size()[0]

    @property
    def height(self) -> int:
        return self.physical_size()[1]

    def physical_bbox(self) -> Box:
        pw, ph = self.physical_size()
        return Box(self.x, self.y, self.x + pw, self.y + ph)

    @property
    def bbox(self) -> Box:
        return self.physical_bbox()

    def transformed_polygons(self) -> List[GdsPolygon]:
        if self.template is None:
            return []
        return [
            transform_polygon_panda(p, self.template.raw_bbox, self.x, self.y, self.rotate_time, self.mirror_flag)
            for p in self.template.polygons
        ]

    def transformed_od_boxes(self) -> List[Box]:
        if self.template is None:
            return []
        return [
            transform_box_panda(b, self.template.raw_bbox, self.x, self.y, self.rotate_time, self.mirror_flag)
            for b in self.template.od_boxes_raw
        ]

    def transformed_nw_boxes(self) -> List[Box]:
        if self.template is None:
            return []
        return [
            transform_box_panda(b, self.template.raw_bbox, self.x, self.y, self.rotate_time, self.mirror_flag)
            for b in self.template.nw_boxes_raw
        ]

    def transformed_port_boxes(self) -> Dict[str, List[Tuple[str, int, Box]]]:
        if self.template is None:
            return {}
        out: Dict[str, List[Tuple[str, int, Box]]] = {}
        for plabel, items in self.template.port_shapes_raw.items():
            out[plabel] = [
                (
                    lname,
                    glayer,
                    transform_box_panda(rbox, self.template.raw_bbox, self.x, self.y, self.rotate_time, self.mirror_flag),
                )
                for lname, glayer, rbox in items
            ]
        return out


@dataclass
class PlaceNet:
    """Electrical net connecting `PlacePin` indices in `PlaceHierDB`."""

    name: str
    pin_indices: List[int] = field(default_factory=list)
    is_power: bool = False
    is_ground: bool = False
    is_io: bool = False
    is_external_port: bool = False
    is_aggressor: bool = False
    weight: float = 1.0
    weight_c: float = 1.0
    weight_r: float = 1.0
    weight_role: str = "signal"
    weight_reason: str = ""
    forced_shield: bool = False


@dataclass
class SymmetryGroupSpec:
    """Single symmetry island specification from `multi_symmetric_group.json`."""

    group_name: str
    pairs: List[Tuple[str, str]] = field(default_factory=list)  # (left, right); left == right => self-sym
    normals: List[str] = field(default_factory=list)


@dataclass
class SubCktSpec:
    """Parsed SPICE `.subckt` specification."""

    name: str
    ports: List[str] = field(default_factory=list)
    instance_names: List[str] = field(default_factory=list)


@dataclass
class PlaceHierDB:
    """Complete hierarchical placement database for `py_paprika`."""

    top_cell: str
    rules: PlacementRules
    shared_cfg: SharedConfig
    place_cfg: PlacePRConfig
    subckts: Dict[str, SubCktSpec] = field(default_factory=dict)
    instances: Dict[str, PlaceInstance] = field(default_factory=dict)
    pins: Dict[int, PlacePin] = field(default_factory=dict)
    nets: Dict[str, PlaceNet] = field(default_factory=dict)
    symmetry_groups: List[SymmetryGroupSpec] = field(default_factory=list)
    symmetric_net_pairs: List[Tuple[str, str]] = field(default_factory=list)
    widen_nets: List[str] = field(default_factory=list)
    symmetry_axis_x: int = 3560
    symmetry_axis_y: int = 0
    post_place_polygons: List[GdsPolygon] = field(default_factory=list)
    nwell_boxes: List[Box] = field(default_factory=list)
    guard_ring_boxes: List[Box] = field(default_factory=list)
    power_stripe_boxes: Dict[str, Box] = field(default_factory=dict)
    post_place_metadata: Dict[str, object] = field(default_factory=dict)
    pr_validation: Dict[str, object] = field(default_factory=dict)
    cluster_mode: str = "legacy"
    neighbor_completion: str = "od_break_dummy"
    cluster_pcell_dir: Optional[str] = None
    dummy_instances: List[DummyInstance] = field(default_factory=list)
    abutment_pairs: List[Tuple[str, str]] = field(default_factory=list)
    pair_transforms: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    chain_metadata: Dict[str, Any] = field(default_factory=dict)
    post_metals_tagged: List[Dict[str, Any]] = field(default_factory=list)
    post_vias_tagged: List[Dict[str, Any]] = field(default_factory=list)
    forced_shield_nets: Set[str] = field(default_factory=set)
    llm_weights_meta: Dict[str, Any] = field(default_factory=dict)
    dummy_lvs_marker: Optional[Tuple[int, int]] = None

    def ordered_instances(self) -> List[PlaceInstance]:
        return sorted(self.instances.values(), key=lambda item: item.idx)

    def pmos_instances(self) -> List[PlaceInstance]:
        return [inst for inst in self.ordered_instances() if self.rules.is_pmos(inst.model_name)]

    def nmos_instances(self) -> List[PlaceInstance]:
        return [inst for inst in self.ordered_instances() if self.rules.is_nmos(inst.model_name)]

    def all_sym_pairs(self) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        for sg in self.symmetry_groups:
            for a, b in sg.pairs:
                if a in self.instances and b in self.instances:
                    out.append((a, b))
        return out

    def compute_core_bbox(self) -> Box:
        insts = self.ordered_instances()
        if not insts:
            return Box(0, 0, 0, 0)
        boxes = [inst.physical_bbox() for inst in insts]
        return Box(
            min(b.xmin for b in boxes),
            min(b.ymin for b in boxes),
            max(b.xmax for b in boxes),
            max(b.ymax for b in boxes),
        )

    def resolve_net_name(self, raw_name: str) -> str:
        if raw_name in self.nets:
            return raw_name
        prefixed = f"{self.top_cell}_{raw_name}"
        if prefixed in self.nets:
            return prefixed
        return raw_name

    def compute_hpwl(self, include_io: bool = False) -> float:
        """Compute exact pin-centroid Half-Perimeter Wirelength (HPWL) in nm."""
        total = 0.0
        for net in self.nets.values():
            if not include_io and net.is_io:
                continue
            if len(net.pin_indices) < 2:
                continue
            xs: List[float] = []
            ys: List[float] = []
            for pidx in net.pin_indices:
                pin = self.pins[pidx]
                inst = self.instances[pin.instance_name]
                dx, dy = pin.offset_from_origin(inst)
                xs.append(inst.x + dx)
                ys.append(inst.y + dy)
            if len(xs) >= 2:
                total += (max(xs) - min(xs)) + (max(ys) - min(ys))
        return total

    def compute_weighted_hpwl(self, include_io: bool = False) -> float:
        """Compute electrical-sensitivity-weighted pin-centroid HPWL in nm."""
        total = 0.0
        for net in self.nets.values():
            if not include_io and (net.is_power or net.is_ground or net.is_io):
                continue
            if len(net.pin_indices) < 2:
                continue
            w = float(net.weight) if net.weight > 0.0 else 0.0
            if w <= 0.0:
                continue
            xs: List[float] = []
            ys: List[float] = []
            for pidx in net.pin_indices:
                pin = self.pins[pidx]
                inst = self.instances[pin.instance_name]
                dx, dy = pin.offset_from_origin(inst)
                xs.append(inst.x + dx)
                ys.append(inst.y + dy)
            if len(xs) >= 2:
                total += w * ((max(xs) - min(xs)) + (max(ys) - min(ys)))
        return total

    def build_gp_cell(self) -> GdsCell:
        polys: List[GdsPolygon] = []
        for inst in self.ordered_instances():
            polys.extend(inst.transformed_polygons())
        for dum in self.dummy_instances:
            polys.extend(dum.transformed_polygons())
        return GdsCell(name=self.top_cell, polygons=polys, texts=[])

    def build_pp_cell(self) -> GdsCell:
        polys: List[GdsPolygon] = []
        for inst in self.ordered_instances():
            polys.extend(inst.transformed_polygons())
        for dum in self.dummy_instances:
            polys.extend(dum.transformed_polygons())
        polys.extend(self.post_place_polygons)
        return GdsCell(name=self.top_cell, polygons=polys, texts=[])


def _detect_aggressor_nets(db: PlaceHierDB) -> set[str]:
    """Identify dynamic clock / strobe / aggressor gate nets topologically and by name."""
    aggressors: set[str] = set()
    sym_diff_nets: set[str] = set()
    for raw_a, raw_b in db.symmetric_net_pairs:
        sym_diff_nets.add(db.resolve_net_name(raw_a))
        sym_diff_nets.add(db.resolve_net_name(raw_b))

    partner_map: Dict[str, str] = {}
    tail_or_switch_insts: set[str] = set()
    for sg in db.symmetry_groups:
        for a, b in sg.pairs:
            if a != b:
                partner_map[a] = b
                partner_map[b] = a
            else:
                tail_or_switch_insts.add(a)
        for n in sg.normals:
            tail_or_switch_insts.add(n)

    for net_name, net in db.nets.items():
        if net.is_power or net.is_ground or net_name in sym_diff_nets:
            continue
        pins = [db.pins[pidx] for pidx in net.pin_indices if pidx in db.pins]
        if not pins:
            continue
        ports = {p.port_name for p in pins}
        if ports != {"G"}:
            continue
        short_name = net_name[len(db.top_cell) + 1 :].lower() if (db.top_cell and net_name.startswith(f"{db.top_cell}_")) else net_name.lower()
        # Static DC bias lines must NEVER be classified as switching aggressors
        is_dc_bias = (
            short_name in ("vbias", "ibias", "vcm", "vref", "vbp", "vbn", "bias")
            or "bias" in short_name
            or short_name.startswith(("vcm", "vref"))
        )
        if is_dc_bias:
            continue
        insts = {p.instance_name for p in pins}
        drives_parallel_pair = any(partner_map.get(i) in insts for i in insts)
        drives_tail_switch = any(i in tail_or_switch_insts for i in insts)
        looks_like_clk = (
            short_name in ("clk", "clkb", "clock", "ck", "ckb", "rst", "reset", "en", "enb")
            or any(tok in short_name for tok in ("clk", "clock", "phi", "strobe", "rst"))
        )
        if looks_like_clk or (net.is_external_port and (drives_parallel_pair or drives_tail_switch)):
            aggressors.add(net_name)
    return aggressors


def compute_net_sensitivity_weights(
    db: PlaceHierDB,
    explicit_weights: Optional[Dict[str, float]] = None,
    sensitivity_mode: str = "legacy",
) -> Dict[str, float]:
    """Assign topological & electrical-sensitivity weights `w_net` to every net in `db`.

    Modes:
    - `"legacy"` (default): preserves original Paprika weights (`2.5` regen diff pairs, `1.8`
      other diff pairs, `1.4` self-sym/normal-connected, `1.0` baseline, `0.0` power/ground)
      for backwards compatibility.
    - `"calibrated"`: removes the flat `1.4` blanket boost and assigns calibrated analog
      sensitivity tiers (`8.0` regenerative cross-coupled loop, `6.0` pre-amp / differential D-G
      or diode-mirror node, `4.5` differential input gate pair, `2.5` common-source tail node,
      `1.5` dynamic clock aggressor with `is_aggressor=True`, `1.0` normal signal, `0.0` power).
    """
    aggressor_nets = _detect_aggressor_nets(db)
    for net_name, net in db.nets.items():
        net.is_aggressor = net_name in aggressor_nets

    if sensitivity_mode != "calibrated":
        partner_map: Dict[str, str] = {}
        self_or_normal_insts: set[str] = set()
        for sg in db.symmetry_groups:
            for a, b in sg.pairs:
                if a == b:
                    self_or_normal_insts.add(a)
                else:
                    partner_map[a] = b
                    partner_map[b] = a
            for nname in sg.normals:
                self_or_normal_insts.add(nname)

        weights: Dict[str, float] = {}
        for net_name, net in db.nets.items():
            if net.is_power or net.is_ground:
                weights[net_name] = 0.0
                continue
            insts_on_net = {db.pins[pidx].instance_name for pidx in net.pin_indices if pidx in db.pins}
            is_self_sym = any(iname in self_or_normal_insts for iname in insts_on_net) or any(
                partner_map.get(iname) in insts_on_net for iname in insts_on_net
            )
            weights[net_name] = 1.4 if is_self_sym else 1.0

        for raw_a, raw_b in db.symmetric_net_pairs:
            na = db.resolve_net_name(raw_a)
            nb = db.resolve_net_name(raw_b)
            if na not in db.nets or nb not in db.nets:
                continue
            if db.nets[na].is_power or db.nets[na].is_ground:
                continue
            if na == nb:
                weights[na] = max(weights.get(na, 1.0), 1.4)
                continue
            ports_a = {db.pins[pidx].port_name for pidx in db.nets[na].pin_indices if pidx in db.pins}
            ports_b = {db.pins[pidx].port_name for pidx in db.nets[nb].pin_indices if pidx in db.pins}
            is_regen_or_heavy = (
                ("D" in ports_a and "G" in ports_a)
                or ("D" in ports_b and "G" in ports_b)
                or len(db.nets[na].pin_indices) >= 4
                or len(db.nets[nb].pin_indices) >= 4
            )
            pair_w = 2.5 if is_regen_or_heavy else 1.8
            weights[na] = max(weights.get(na, 1.0), pair_w)
            weights[nb] = max(weights.get(nb, 1.0), pair_w)
    else:
        # Calibrated topological sensitivity assignment (P0-6 fix)
        inst_dg: Dict[str, Tuple[str, str]] = {}
        inst_ports_map: Dict[str, Dict[str, str]] = {}
        for iname, inst in db.instances.items():
            pmap = {plabel: hnet for plabel, hnet in inst.ports_by_index}
            inst_ports_map[iname] = pmap
            if "D" in pmap and "G" in pmap:
                inst_dg[iname] = (pmap["D"], pmap["G"])

        # Detect mutual cross-coupled D<->G regenerative loop pairs
        cross_coupled_nets: set[str] = set()
        inst_names = list(inst_dg.keys())
        for i in range(len(inst_names)):
            d1, g1 = inst_dg[inst_names[i]]
            if d1 == g1:
                continue
            for j in range(i + 1, len(inst_names)):
                d2, g2 = inst_dg[inst_names[j]]
                if d1 == g2 and d2 == g1:
                    cross_coupled_nets.add(d1)
                    cross_coupled_nets.add(d2)

        # Detect symmetric differential pairs & common-source tail nets
        sym_pair_insts: List[Tuple[str, str]] = [
            (a, b) for sg in db.symmetry_groups for a, b in sg.pairs if a != b and a in db.instances and b in db.instances
        ]
        tail_source_nets: set[str] = set()
        diff_gate_nets: set[str] = set()
        for a, b in sym_pair_insts:
            pa = inst_ports_map.get(a, {})
            pb = inst_ports_map.get(b, {})
            sa, sb = pa.get("S", ""), pb.get("S", "")
            if sa and sa == sb and sa in db.nets and not (db.nets[sa].is_power or db.nets[sa].is_ground):
                tail_source_nets.add(sa)
            ga, gb = pa.get("G", ""), pb.get("G", "")
            if ga and gb and ga != gb and ga in db.nets and gb in db.nets:
                ports_ga = {db.pins[p].port_name for p in db.nets[ga].pin_indices if p in db.pins}
                ports_gb = {db.pins[p].port_name for p in db.nets[gb].pin_indices if p in db.pins}
                if ports_ga == {"G"} and ports_gb == {"G"} and ga not in aggressor_nets and gb not in aggressor_nets:
                    diff_gate_nets.add(ga)
                    diff_gate_nets.add(gb)

        sym_net_set: set[str] = set()
        for raw_a, raw_b in db.symmetric_net_pairs:
            na = db.resolve_net_name(raw_a)
            nb = db.resolve_net_name(raw_b)
            if na in db.nets and nb in db.nets and na != nb:
                sym_net_set.add(na)
                sym_net_set.add(nb)

        weights = {}
        for net_name, net in db.nets.items():
            if net.is_power or net.is_ground:
                weights[net_name] = 0.0
                continue
            ports = {db.pins[p].port_name for p in net.pin_indices if p in db.pins}
            if net_name in cross_coupled_nets:
                weights[net_name] = 8.0
            elif (net_name in sym_net_set and "D" in ports) or ("D" in ports and "G" in ports):
                weights[net_name] = 6.0
            elif net_name in diff_gate_nets or (net_name in sym_net_set and ports == {"G"}):
                weights[net_name] = 4.5
            elif net_name in tail_source_nets:
                weights[net_name] = 2.5
            elif net_name in aggressor_nets:
                weights[net_name] = 1.5
            else:
                weights[net_name] = 1.0

        # Equalize symmetric net pairs
        for raw_a, raw_b in db.symmetric_net_pairs:
            na = db.resolve_net_name(raw_a)
            nb = db.resolve_net_name(raw_b)
            if na in weights and nb in weights:
                if db.nets[na].is_power or db.nets[na].is_ground:
                    continue
                eq_w = max(weights[na], weights[nb])
                weights[na] = eq_w
                weights[nb] = eq_w

    if explicit_weights:
        for raw_k, val in explicit_weights.items():
            resolved = db.resolve_net_name(str(raw_k))
            if resolved in db.nets and not (db.nets[resolved].is_power or db.nets[resolved].is_ground):
                weights[resolved] = max(0.0, float(val))

        for raw_a, raw_b in db.symmetric_net_pairs:
            na = db.resolve_net_name(raw_a)
            nb = db.resolve_net_name(raw_b)
            if na in weights and nb in weights:
                eq_w = max(weights[na], weights[nb])
                weights[na] = eq_w
                weights[nb] = eq_w

    for net_name, net in db.nets.items():
        w_val = float(weights.get(net_name, 0.0 if (net.is_power or net.is_ground) else 1.0))
        net.weight = w_val
        if net.is_power or net.is_ground:
            net.weight_c = 0.0
            net.weight_r = 0.0
            net.weight_role = "power" if net.is_power else "ground"
        elif sensitivity_mode == "calibrated":
            short_low = (
                net_name[len(db.top_cell) + 1 :].lower()
                if (db.top_cell and net_name.startswith(f"{db.top_cell}_"))
                else net_name.lower()
            )
            is_dc_bias = (
                short_low in ("vbias", "ibias", "vcm", "vref", "vbp", "vbn", "bias")
                or "bias" in short_low
                or short_low.startswith(("vcm", "vref"))
            )
            if is_dc_bias:
                net.is_aggressor = False
                net.weight_c = 2.0
                net.weight_r = 1.5
                net.weight_role = "dc_bias"
                net.weight_reason = "Static DC bias node; non-aggressor."
            elif net.is_aggressor:
                net.weight_c = 4.5
                net.weight_r = 8.0
                net.weight_role = "clk_aggressor"
            else:
                net.weight_c = w_val
                net.weight_r = max(1.0, round(0.8 * w_val, 3))
                net.weight_role = "calibrated_signal"
        else:
            net.weight_c = w_val
            net.weight_r = w_val
            net.weight_role = "legacy_signal"
    return weights


def synthesize_aspect_variants(
    tmpl: PCellTemplate,
    rules: PlacementRules,
    scales: Sequence[Tuple[float, float]] = ((0.75, 1.35), (1.35, 0.75)),
) -> List[PCellTemplate]:
    """Generate grid-snapped soft-macro aspect-ratio variants alongside `tmpl`."""
    variants: List[PCellTemplate] = [tmpl]
    if not scales:
        return variants

    bx0, by0 = tmpl.raw_bbox.xmin, tmpl.raw_bbox.ymin
    g = max(1, rules.mfg_grid_nm)

    def _scale_pt(px: int, py: int, sx: float, sy: float) -> Tuple[int, int]:
        nx = bx0 + int(round(((px - bx0) * sx) / g)) * g
        ny = by0 + int(round(((py - by0) * sy) / g)) * g
        return (nx, ny)

    def _scale_box(b: Box, sx: float, sy: float) -> Box:
        p0 = _scale_pt(b.xmin, b.ymin, sx, sy)
        p1 = _scale_pt(b.xmax, b.ymax, sx, sy)
        return Box(p0[0], p0[1], max(p0[0] + g, p1[0]), max(p0[1] + g, p1[1]))

    for idx, (sx, sy) in enumerate(scales, start=1):
        new_polys = [
            GdsPolygon(
                layer=p.layer,
                datatype=p.datatype,
                points=tuple(_scale_pt(px, py, sx, sy) for px, py in p.points),
            )
            for p in tmpl.polygons
        ]
        new_texts = [
            GdsText(
                layer=t.layer,
                texttype=t.texttype,
                position=_scale_pt(t.position[0], t.position[1], sx, sy),
                string=t.string,
            )
            for t in tmpl.texts
        ]
        new_ports: Dict[str, List[Tuple[str, int, Box]]] = {
            pname: [(lname, glay, _scale_box(b, sx, sy)) for lname, glay, b in items]
            for pname, items in tmpl.port_shapes_raw.items()
        }
        new_ods = [_scale_box(b, sx, sy) for b in tmpl.od_boxes_raw]
        new_nws = [_scale_box(b, sx, sy) for b in tmpl.nw_boxes_raw]
        new_raw_bb = _scale_box(tmpl.raw_bbox, sx, sy)
        variants.append(
            PCellTemplate(
                cell_name=f"{tmpl.cell_name}_v{idx}",
                instance_name=tmpl.instance_name,
                model_name=tmpl.model_name,
                raw_bbox=new_raw_bb,
                polygons=new_polys,
                texts=new_texts,
                port_shapes_raw=new_ports,
                od_boxes_raw=new_ods,
                nw_boxes_raw=new_nws,
            )
        )
    return variants
