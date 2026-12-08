"""Hierarchical B*-Tree (`HB*-Tree`), Symmetry Island, and ASF-B*-Tree + 4-Contour-Group representation.

Faithfully models `Paprika`'s topological analog floorplan representation:
- Representative half-plane Automatically Symmetric Feasible B*-Tree (`ASF-B*-Tree`) per `SymmetryIsland`
- Four contour groups (`0: TOP`, `1: BOTTOM`, `2: RIGHT`, `3: LEFT`) for island `normal` devices
- Polarity-aware (`PMOS`/`NMOS`) skyline packing enforcing routing channels + NWELL-to-NMOS-OD clearance
- Top-level `HB*-Tree` unifying multiple symmetry islands and ungrouped external nodes (`external_nodes_index_`).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .db import Box, PlaceHierDB, mirror_partner_orientation

CONTOUR_TOP = 0
CONTOUR_BOTTOM = 1
CONTOUR_RIGHT = 2
CONTOUR_LEFT = 3


@dataclass
class _SkylineSeg:
    """Piecewise-constant upper skyline segment `[x0, x1)` with height `y` and device polarity."""

    x0: int
    x1: int
    y: int
    polarity: int  # +1 PMOS, -1 NMOS, 0 neutral


class _ContourSkyline:
    """1D piecewise-constant skyline supporting polarity-aware vertical clearance queries."""

    def __init__(self) -> None:
        self.segs: List[_SkylineSeg] = []

    def query_y(self, x0: int, x1: int, polarity: int, base_gap: int, well_extra: int) -> int:
        if x1 <= x0 or not self.segs:
            return 0
        ymax = 0
        for s in self.segs:
            if s.x1 <= x0 or s.x0 >= x1:
                continue
            extra = well_extra if (polarity != 0 and s.polarity != 0 and polarity != s.polarity) else 0
            ymax = max(ymax, s.y + base_gap + extra)
        return ymax

    def insert(self, x0: int, x1: int, top_y: int, polarity: int) -> None:
        if x1 <= x0:
            return
        next_segs: List[_SkylineSeg] = []
        inserted = False
        new_seg = _SkylineSeg(x0=x0, x1=x1, y=top_y, polarity=polarity)
        for s in self.segs:
            if s.x1 <= x0:
                next_segs.append(s)
            elif s.x0 >= x1:
                if not inserted:
                    next_segs.append(new_seg)
                    inserted = True
                next_segs.append(s)
            else:
                if s.x0 < x0:
                    next_segs.append(_SkylineSeg(x0=s.x0, x1=x0, y=s.y, polarity=s.polarity))
                if not inserted:
                    next_segs.append(new_seg)
                    inserted = True
                if s.x1 > x1:
                    next_segs.append(_SkylineSeg(x0=x1, x1=s.x1, y=s.y, polarity=s.polarity))
        if not inserted:
            next_segs.append(new_seg)
        self.segs = next_segs


@dataclass
class ASFNode:
    """Representative node inside a `SymmetryIsland`'s `ASF-B*-Tree`."""

    node_id: int
    left_inst: str
    right_inst: str
    is_self_symmetric: bool
    polarity: int  # +1 PMOS, -1 NMOS, 0 other


@dataclass
class SymmetryIsland:
    """Symmetry island combining an `ASF-B*-Tree` and 4 peripheral contour groups (`0..3`)."""

    group_name: str
    asf_nodes: List[ASFNode] = field(default_factory=list)
    root_id: Optional[int] = None
    parent: Dict[int, Optional[int]] = field(default_factory=dict)
    left_child: Dict[int, Optional[int]] = field(default_factory=dict)
    right_child: Dict[int, Optional[int]] = field(default_factory=dict)
    normal_nodes: List[str] = field(default_factory=list)
    contour_groups: Dict[int, List[str]] = field(
        default_factory=lambda: {
            CONTOUR_TOP: [],
            CONTOUR_BOTTOM: [],
            CONTOUR_RIGHT: [],
            CONTOUR_LEFT: [],
        }
    )

    def preorder_sequence(self) -> List[int]:
        out: List[int] = []
        if self.root_id is None:
            return out
        stack = [self.root_id]
        while stack:
            nid = stack.pop()
            out.append(nid)
            rc = self.right_child.get(nid)
            lc = self.left_child.get(nid)
            if rc is not None:
                stack.append(rc)
            if lc is not None:
                stack.append(lc)
        return out

    def validate_tree(self) -> bool:
        n = len(self.asf_nodes)
        if n == 0:
            return self.root_id is None
        seq = self.preorder_sequence()
        return len(seq) == n and set(seq) == set(range(n))


@dataclass
class PackedIslandResult:
    """Local island coordinates centered around local vertical axis `x = 0` (shifted to `[0, W] x [0, H]`)."""

    bbox: Box
    core_without_normals_bbox: Box
    local_axis_x: int
    local_positions: Dict[str, Tuple[int, int]]  # inst_name -> (x_local, y_local) in [0, W] x [0, H]


class HBStarTree:
    """Hierarchical B*-Tree (`HB*-Tree`) managing Symmetry Islands and external ungrouped devices."""

    def __init__(
        self,
        db: PlaceHierDB,
        channel_spacing_nm: int = 800,
        origin_nm: int = 1000,
        allow_compact_spacing: Optional[bool] = None,
    ) -> None:
        self.db = db
        compact_sp = (db.cluster_mode != "legacy") if allow_compact_spacing is None else bool(allow_compact_spacing)
        min_floor = 140 if compact_sp else 400
        self.channel_spacing_nm = max(min_floor, db.rules.snap_up(channel_spacing_nm))
        self.origin_nm = db.rules.snap_up(origin_nm)
        self.well_extra_nm = db.rules.snap_up(
            max(
                db.place_cfg.pmos_expansion,
                2 * db.rules.nw_od_nm + db.rules.get_spacing_nm("NW", "NW", 470),
            )
        )

        self.islands: List[SymmetryIsland] = []
        # Exact field matching native `HBplace_.external_nodes_index_`
        self.external_nodes_index_: List[str] = []

        # Top-level B*-Tree over hierarchy blocks: ("island", idx) or ("external", ext_idx)
        self.top_nodes: List[Tuple[str, int]] = []
        self.top_root: Optional[int] = None
        self.top_parent: Dict[int, Optional[int]] = {}
        self.top_left: Dict[int, Optional[int]] = {}
        self.top_right: Dict[int, Optional[int]] = {}

        self._build_initial_hierarchy()

    def _inst_polarity(self, inst_name: str) -> int:
        inst = self.db.instances[inst_name]
        if self.db.rules.is_pmos(inst.model_name):
            return 1
        if self.db.rules.is_nmos(inst.model_name):
            return -1
        return 0

    def _build_initial_hierarchy(self) -> None:
        grouped_insts = set()
        vertical = self.db.shared_cfg.symisland_is_vertical

        for sg in self.db.symmetry_groups:
            asf_nodes: List[ASFNode] = []
            for nid, (left_name, right_name) in enumerate(sg.pairs):
                grouped_insts.add(left_name)
                grouped_insts.add(right_name)
                pol = self._inst_polarity(left_name)
                is_self = left_name == right_name
                asf_nodes.append(
                    ASFNode(
                        node_id=nid,
                        left_inst=left_name,
                        right_inst=right_name,
                        is_self_symmetric=is_self,
                        polarity=pol,
                    )
                )
                # Initialize mirror-consistent orientations
                li = self.db.instances[left_name]
                ri = self.db.instances[right_name]
                if is_self:
                    li.rotate_time = 0
                    li.mirror_flag = 0
                else:
                    li.rotate_time = 0
                    li.mirror_flag = 1 if vertical else 0
                    r_rot, r_mir = mirror_partner_orientation(li.rotate_time, li.mirror_flag, vertical)
                    ri.rotate_time = r_rot
                    ri.mirror_flag = r_mir

            island = SymmetryIsland(group_name=sg.group_name, asf_nodes=asf_nodes, normal_nodes=list(sg.normals))
            for nname in sg.normals:
                grouped_insts.add(nname)
                ni = self.db.instances[nname]
                ni.rotate_time = 0
                ni.mirror_flag = 0
                pol = self._inst_polarity(nname)
                # Polarity-aware initial contour group assignment:
                # PMOS normal -> TOP contour (near VDD); NMOS normal -> BOTTOM contour (near VSS)
                if pol > 0:
                    island.contour_groups[CONTOUR_TOP].append(nname)
                elif pol < 0:
                    island.contour_groups[CONTOUR_BOTTOM].append(nname)
                else:
                    island.contour_groups[CONTOUR_RIGHT].append(nname)

            # Build initial polarity-ordered ASF-B*-Tree:
            # Order NMOS pairs at bottom, PMOS pairs above, max 2 pairs side-by-side per row for compact aspect ratio
            ordered_nids = sorted(
                range(len(asf_nodes)),
                key=lambda k: (asf_nodes[k].polarity, asf_nodes[k].left_inst),
            )
            self._wire_balanced_rows_asf_tree(island, ordered_nids, max_cols=1)
            self.islands.append(island)

        for inst in self.db.ordered_instances():
            if inst.instance_name not in grouped_insts:
                self.external_nodes_index_.append(inst.instance_name)

        # Build top-level B*-Tree nodes
        for idx in range(len(self.islands)):
            self.top_nodes.append(("island", idx))
        for eidx in range(len(self.external_nodes_index_)):
            self.top_nodes.append(("external", eidx))

        n_top = len(self.top_nodes)
        if n_top > 0:
            self.top_root = 0
            for i in range(n_top):
                self.top_parent[i] = None if i == 0 else (i - 1)
                self.top_left[i] = None
                self.top_right[i] = (i + 1) if (i + 1) < n_top else None

    @staticmethod
    def _wire_balanced_rows_asf_tree(island: SymmetryIsland, ordered_nids: Sequence[int], max_cols: int = 1) -> None:
        island.parent.clear()
        island.left_child.clear()
        island.right_child.clear()
        if not ordered_nids:
            island.root_id = None
            return
        for nid in ordered_nids:
            island.parent[nid] = None
            island.left_child[nid] = None
            island.right_child[nid] = None

        rows: List[List[int]] = []
        cur_row: List[int] = []
        prev_pol: Optional[int] = None
        for nid in ordered_nids:
            pol = island.asf_nodes[nid].polarity
            if cur_row and (len(cur_row) >= max_cols or (prev_pol is not None and pol != prev_pol)):
                rows.append(cur_row)
                cur_row = []
            cur_row.append(nid)
            prev_pol = pol
        if cur_row:
            rows.append(cur_row)

        island.root_id = rows[0][0]
        for r_idx, row in enumerate(rows):
            for c_idx in range(len(row) - 1):
                u, v = row[c_idx], row[c_idx + 1]
                island.left_child[u] = v
                island.parent[v] = u
            if r_idx + 1 < len(rows):
                u, w = row[0], rows[r_idx + 1][0]
                island.right_child[u] = w
                island.parent[w] = u

    def snapshot(self) -> Dict[str, object]:
        """Capture complete topological + orientation state for fast O(N) SA rollback."""
        inst_orient = {
            name: (inst.rotate_time, inst.mirror_flag, inst.variant_idx, inst.x, inst.y)
            for name, inst in self.db.instances.items()
        }
        islands_snap = []
        for isl in self.islands:
            islands_snap.append(
                (
                    isl.root_id,
                    dict(isl.parent),
                    dict(isl.left_child),
                    dict(isl.right_child),
                    [ ASFNode(n.node_id, n.left_inst, n.right_inst, n.is_self_symmetric, n.polarity) for n in isl.asf_nodes ],
                    {g: list(lst) for g, lst in isl.contour_groups.items()},
                )
            )
        return {
            "inst_orient": inst_orient,
            "islands": islands_snap,
            "top_nodes": list(self.top_nodes),
            "top_root": self.top_root,
            "top_parent": dict(self.top_parent),
            "top_left": dict(self.top_left),
            "top_right": dict(self.top_right),
            "axis_x": self.db.symmetry_axis_x,
            "axis_y": self.db.symmetry_axis_y,
        }

    def restore(self, snap: Dict[str, object]) -> None:
        """Restore topological + orientation state from a snapshot."""
        inst_orient: Dict[str, Tuple[int, int, int, int, int]] = snap["inst_orient"]  # type: ignore[assignment]
        for name, (rot, mir, vidx, x, y) in inst_orient.items():
            inst = self.db.instances[name]
            inst.rotate_time = rot
            inst.mirror_flag = mir
            inst.variant_idx = vidx
            inst.x = x
            inst.y = y
        islands_snap: list = snap["islands"]  # type: ignore[assignment]
        for isl, (root_id, par, lc, rc, asf_copy, cgroups) in zip(self.islands, islands_snap):
            isl.root_id = root_id
            isl.parent = dict(par)
            isl.left_child = dict(lc)
            isl.right_child = dict(rc)
            isl.asf_nodes = [
                ASFNode(n.node_id, n.left_inst, n.right_inst, n.is_self_symmetric, n.polarity)
                for n in asf_copy
            ]
            isl.contour_groups = {g: list(lst) for g, lst in cgroups.items()}
        self.top_nodes = list(snap["top_nodes"])  # type: ignore[arg-type]
        self.top_root = snap["top_root"]  # type: ignore[assignment]
        self.top_parent = dict(snap["top_parent"])  # type: ignore[arg-type]
        self.top_left = dict(snap["top_left"])  # type: ignore[arg-type]
        self.top_right = dict(snap["top_right"])  # type: ignore[arg-type]
        self.db.symmetry_axis_x = int(snap["axis_x"])  # type: ignore[arg-type]
        self.db.symmetry_axis_y = int(snap["axis_y"])  # type: ignore[arg-type]

    def pack_island(self, island: SymmetryIsland) -> PackedIslandResult:
        """Evaluate an island's `ASF-B*-Tree` + 4 contour groups around local symmetry axis `x = 0`."""
        rules = self.db.rules
        sp_x = self.channel_spacing_nm
        sp_y = self.channel_spacing_nm
        half_sp_x = rules.snap_up(sp_x // 2)
        well_extra = self.well_extra_nm
        vertical = self.db.shared_cfg.symisland_is_vertical

        coords: Dict[str, Tuple[int, int]] = {}
        skyline = _ContourSkyline()

        def _dfs_asf(nid: int, ref_x: int) -> None:
            node = island.asf_nodes[nid]
            li = self.db.instances[node.left_inst]
            ri = self.db.instances[node.right_inst]
            # Enforce exact mirror partner orientation
            if not node.is_self_symmetric:
                r_rot, r_mir = mirror_partner_orientation(li.rotate_time, li.mirror_flag, vertical)
                ri.rotate_time = r_rot
                ri.mirror_flag = r_mir
            pw, ph = ri.physical_size()

            if node.is_self_symmetric:
                half_w = rules.snap_up(pw // 2)
                x_self = -half_w
                q_x1 = half_w + half_sp_x
                y_pos = rules.snap_up(skyline.query_y(0, q_x1, node.polarity, sp_y if skyline.segs else 0, well_extra))
                skyline.insert(0, q_x1, y_pos + ph, node.polarity)
                coords[node.left_inst] = (x_self, y_pos)
                next_right_x = half_w + sp_x
                same_col_x = half_sp_x
            else:
                x_right = max(half_sp_x, rules.snap_up(ref_x))
                q_x1 = x_right + pw + sp_x
                y_pos = rules.snap_up(
                    skyline.query_y(x_right, q_x1, node.polarity, sp_y if skyline.segs else 0, well_extra)
                )
                skyline.insert(x_right, q_x1, y_pos + ph, node.polarity)
                x_left = -x_right - pw
                coords[node.left_inst] = (x_left, y_pos)
                coords[node.right_inst] = (x_right, y_pos)
                next_right_x = x_right + pw + sp_x
                same_col_x = x_right

            lc = island.left_child.get(nid)
            rc = island.right_child.get(nid)
            if lc is not None:
                _dfs_asf(lc, next_right_x)
            if rc is not None:
                _dfs_asf(rc, same_col_x)

        if island.root_id is not None:
            _dfs_asf(island.root_id, half_sp_x)

        if coords:
            core_boxes = [
                Box(x, y, x + self.db.instances[name].width, y + self.db.instances[name].height)
                for name, (x, y) in coords.items()
            ]
            core_bb = Box(
                min(b.xmin for b in core_boxes),
                min(b.ymin for b in core_boxes),
                max(b.xmax for b in core_boxes),
                max(b.ymax for b in core_boxes),
            )
            top_pol = 0
            bot_pol = 0
            # Identify polarity of highest and lowest ASF nodes for well-safe contour attachment
            top_inst_name = max(coords.keys(), key=lambda nm: coords[nm][1] + self.db.instances[nm].height)
            bot_inst_name = min(coords.keys(), key=lambda nm: coords[nm][1])
            top_pol = self._inst_polarity(top_inst_name)
            bot_pol = self._inst_polarity(bot_inst_name)
        else:
            core_bb = Box(0, 0, 0, 0)
            top_pol = 0
            bot_pol = 0

        cur_top_y = core_bb.ymax
        cur_top_pol = top_pol
        # Contour Group 0: TOP contour (axis-centered spine above island)
        for nname in island.contour_groups.get(CONTOUR_TOP, []):
            ni = self.db.instances[nname]
            nw, nh = ni.physical_size()
            pol = self._inst_polarity(nname)
            extra = well_extra if (pol != 0 and cur_top_pol != 0 and pol != cur_top_pol) else 0
            ny = rules.snap_up(cur_top_y + (sp_y + extra if coords else 0))
            nx = -rules.snap(nw // 2)
            coords[nname] = (nx, ny)
            cur_top_y = ny + nh
            cur_top_pol = pol

        cur_bot_y = core_bb.ymin
        cur_bot_pol = bot_pol
        # Contour Group 1: BOTTOM contour (axis-centered spine below island)
        for nname in island.contour_groups.get(CONTOUR_BOTTOM, []):
            ni = self.db.instances[nname]
            nw, nh = ni.physical_size()
            pol = self._inst_polarity(nname)
            extra = well_extra if (pol != 0 and cur_bot_pol != 0 and pol != cur_bot_pol) else 0
            ny = rules.snap_down(cur_bot_y - (sp_y + extra if coords else 0) - nh)
            nx = -rules.snap(nw // 2)
            coords[nname] = (nx, ny)
            cur_bot_y = ny
            cur_bot_pol = pol

        # Recompute span before attaching LEFT / RIGHT flank contour groups
        if coords:
            mid_boxes = [
                Box(x, y, x + self.db.instances[name].width, y + self.db.instances[name].height)
                for name, (x, y) in coords.items()
            ]
            mid_bb = Box(
                min(b.xmin for b in mid_boxes),
                min(b.ymin for b in mid_boxes),
                max(b.xmax for b in mid_boxes),
                max(b.ymax for b in mid_boxes),
            )
        else:
            mid_bb = Box(0, 0, 0, 0)

        # Contour Group 2: RIGHT contour
        ry_cursor = mid_bb.ymin
        r_prev_pol = 0
        for nname in island.contour_groups.get(CONTOUR_RIGHT, []):
            ni = self.db.instances[nname]
            nw, nh = ni.physical_size()
            pol = self._inst_polarity(nname)
            # Check polarity compatibility against existing instances in y-band
            extra_x = 0
            for ename, (ex, ey) in coords.items():
                epol = self._inst_polarity(ename)
                eh = self.db.instances[ename].height
                if pol != 0 and epol != 0 and pol != epol:
                    if not (ry_cursor + nh + well_extra <= ey or ry_cursor >= ey + eh + well_extra):
                        extra_x = well_extra
                        break
            extra_y = well_extra if (pol != 0 and r_prev_pol != 0 and pol != r_prev_pol) else 0
            ny = rules.snap_up(ry_cursor + (sp_y + extra_y if r_prev_pol != 0 else 0))
            nx = rules.snap_up(mid_bb.xmax + sp_x + extra_x)
            coords[nname] = (nx, ny)
            ry_cursor = ny + nh
            r_prev_pol = pol

        # Contour Group 3: LEFT contour
        ly_cursor = mid_bb.ymin
        l_prev_pol = 0
        for nname in island.contour_groups.get(CONTOUR_LEFT, []):
            ni = self.db.instances[nname]
            nw, nh = ni.physical_size()
            pol = self._inst_polarity(nname)
            extra_x = 0
            for ename, (ex, ey) in coords.items():
                epol = self._inst_polarity(ename)
                eh = self.db.instances[ename].height
                if pol != 0 and epol != 0 and pol != epol:
                    if not (ly_cursor + nh + well_extra <= ey or ly_cursor >= ey + eh + well_extra):
                        extra_x = well_extra
                        break
            extra_y = well_extra if (pol != 0 and l_prev_pol != 0 and pol != l_prev_pol) else 0
            ny = rules.snap_up(ly_cursor + (sp_y + extra_y if l_prev_pol != 0 else 0))
            nx = rules.snap_down(mid_bb.xmin - sp_x - extra_x - nw)
            coords[nname] = (nx, ny)
            ly_cursor = ny + nh
            l_prev_pol = pol

        if not coords:
            return PackedIslandResult(
                bbox=Box(0, 0, 0, 0),
                core_without_normals_bbox=Box(0, 0, 0, 0),
                local_axis_x=0,
                local_positions={},
            )

        all_boxes = [
            Box(x, y, x + self.db.instances[name].width, y + self.db.instances[name].height)
            for name, (x, y) in coords.items()
        ]
        raw_bb = Box(
            min(b.xmin for b in all_boxes),
            min(b.ymin for b in all_boxes),
            max(b.xmax for b in all_boxes),
            max(b.ymax for b in all_boxes),
        )
        shift_x = -raw_bb.xmin
        shift_y = -raw_bb.ymin
        shifted_coords = {name: (x + shift_x, y + shift_y) for name, (x, y) in coords.items()}
        norm_bb = Box(0, 0, raw_bb.width, raw_bb.height)
        core_norm_bb = core_bb.translated(shift_x, shift_y)
        return PackedIslandResult(
            bbox=norm_bb,
            core_without_normals_bbox=core_norm_bb,
            local_axis_x=shift_x,
            local_positions=shifted_coords,
        )

    def pack(self) -> Box:
        """Pack top-level `HB*-Tree` (all Symmetry Islands + external nodes) into `PlaceHierDB`."""
        rules = self.db.rules
        sp_x = self.channel_spacing_nm
        sp_y = self.channel_spacing_nm
        well_extra = self.well_extra_nm

        island_results: Dict[int, PackedIslandResult] = {
            idx: self.pack_island(isl) for idx, isl in enumerate(self.islands)
        }

        top_skyline = _ContourSkyline()
        block_origins: Dict[int, Tuple[int, int]] = {}
        island_axes: List[int] = []

        def _block_size_and_pol(t_idx: int) -> Tuple[int, int, int]:
            kind, sub_idx = self.top_nodes[t_idx]
            if kind == "island":
                res = island_results[sub_idx]
                return (res.bbox.width, res.bbox.height, 0)
            ename = self.external_nodes_index_[sub_idx]
            inst = self.db.instances[ename]
            pw, ph = inst.physical_size()
            return (pw, ph, self._inst_polarity(ename))

        def _dfs_top(t_idx: int, ref_x: int) -> None:
            bw, bh, bpol = _block_size_and_pol(t_idx)
            bx = rules.snap_up(ref_x)
            by = rules.snap_up(
                top_skyline.query_y(bx, bx + bw + sp_x, bpol, sp_y if top_skyline.segs else 0, well_extra)
            )
            top_skyline.insert(bx, bx + bw + sp_x, by + bh, bpol)
            block_origins[t_idx] = (bx, by)
            lc = self.top_left.get(t_idx)
            rc = self.top_right.get(t_idx)
            if lc is not None:
                _dfs_top(lc, bx + bw + sp_x)
            if rc is not None:
                _dfs_top(rc, bx)

        if self.top_root is not None:
            _dfs_top(self.top_root, 0)

        # Align vertical symmetry axes when multiple islands are stacked vertically
        target_axis_x: Optional[int] = None
        if self.db.shared_cfg.symisland_is_vertical and island_results:
            candidate_axes = []
            for t_idx, (kind, sub_idx) in enumerate(self.top_nodes):
                if kind == "island" and t_idx in block_origins:
                    bx, _ = block_origins[t_idx]
                    candidate_axes.append(bx + island_results[sub_idx].local_axis_x)
            if candidate_axes:
                target_axis_x = max(candidate_axes)

        for t_idx, (kind, sub_idx) in enumerate(self.top_nodes):
            if t_idx not in block_origins:
                continue
            bx, by = block_origins[t_idx]
            if kind == "island":
                res = island_results[sub_idx]
                # Only shift horizontally to align shared axis if islands do not share the same row
                cur_axis = bx + res.local_axis_x
                extra_dx = 0
                if target_axis_x is not None and len(self.islands) > 1 and bx == 0:
                    extra_dx = target_axis_x - cur_axis
                island_axes.append(cur_axis + extra_dx)
                for iname, (lx, ly) in res.local_positions.items():
                    inst = self.db.instances[iname]
                    inst.x = bx + extra_dx + lx
                    inst.y = by + ly
            else:
                ename = self.external_nodes_index_[sub_idx]
                inst = self.db.instances[ename]
                inst.x = bx
                inst.y = by

        # Shift entire placement to `(origin_nm, origin_nm)` while keeping `mfg_grid_nm` alignment
        insts = self.db.ordered_instances()
        if not insts:
            return Box(0, 0, 0, 0)
        min_x = min(i.x for i in insts)
        min_y = min(i.y for i in insts)
        dx = rules.snap(self.origin_nm - min_x)
        dy = rules.snap(self.origin_nm - min_y)
        for inst in insts:
            inst.x += dx
            inst.y += dy

        if island_axes:
            self.db.symmetry_axis_x = island_axes[0] + dx
        else:
            bb = self.db.compute_core_bbox()
            self.db.symmetry_axis_x = rules.snap(0.5 * (bb.xmin + bb.xmax))
        return self.db.compute_core_bbox()
