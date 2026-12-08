"""OR-Tools CP-SAT Exact Analog Placement & Minimum-Displacement Legalizer.

Implements:
1. Exact global placement for small-to-medium analog modules (<= 40 cells) using native
   `AddNoOverlap2D`, shape-grouped `NewFixedSizeIntervalVar` / `NewOptionalFixedSizeIntervalVar`
   (joint soft-macro variant & D4 orientation selection), exact linear reflection-symmetry
   constraints, and polarity-separated contiguous NWELL bands.
2. Minimum-displacement CP-SAT legalization (`legalize()`) for large-scale analytical placement
   so continuous wirelength/density solutions preserve their compact topology on the 5-nm grid.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from ortools.sat.python import cp_model

from .db import (
    Box,
    PCellTemplate,
    PlaceHierDB,
    PlaceInstance,
    mirror_partner_orientation,
    transform_box_panda,
)


@dataclass
class CPSATPlacementReport:
    """Telemetry from `CPSATPlacer.run()` or `CPSATPlacer.legalize()`."""

    status: str
    solve_time_sec: float
    num_instances: int
    num_options: int
    objective_value: float
    hpwl_nm: int
    weighted_hpwl_nm: float
    area_um2: float
    is_optimal: bool
    mode: str = "exact_global"


@dataclass(frozen=True)
class _PlacementOption:
    """Discrete `(variant_idx, rotate_time, mirror_flag)` option for an instance or pair."""

    variant_idx: int
    rot_left: int
    mir_left: int
    w_g: int
    h_g: int
    rot_right: int
    mir_right: int
    port_offsets_left: Dict[str, Tuple[int, int]]
    port_offsets_right: Dict[str, Tuple[int, int]]


class CPSATPlacer:
    """Google OR-Tools CP-SAT analog placement & legalization engine."""

    def __init__(
        self,
        db: PlaceHierDB,
        channel_spacing_nm: int = 800,
        origin_nm: int = 1000,
    ) -> None:
        self.db = db
        self.rules = db.rules
        self.grid_nm = max(1, int(db.rules.mfg_grid_nm))
        self.channel_spacing_nm = max(400, db.rules.snap_up(channel_spacing_nm))
        self.origin_nm = db.rules.snap_up(origin_nm)
        self.well_extra_nm = db.rules.snap_up(
            max(
                db.place_cfg.pmos_expansion,
                2 * db.rules.nw_od_nm + db.rules.spacing_nm.get("NW", {}).get("NW", 470),
            )
        )
        self.sp_x_g = max(1, math.ceil(self.channel_spacing_nm / self.grid_nm))
        self.sp_y_g = self.sp_x_g
        self.well_gap_g = max(self.sp_y_g, math.ceil(self.well_extra_nm / self.grid_nm))
        self.insts = db.ordered_instances()

    def _inst_polarity(self, inst: PlaceInstance) -> int:
        if self.rules.is_pmos(inst.model_name):
            return 1
        if self.rules.is_nmos(inst.model_name):
            return -1
        return 0

    def _template_for_variant(self, inst: PlaceInstance, v_idx: int) -> Optional[PCellTemplate]:
        if inst.variants and 0 <= v_idx < len(inst.variants):
            return inst.variants[v_idx]
        return inst.template

    def _port_offsets_g(
        self,
        inst: PlaceInstance,
        tmpl: Optional[PCellTemplate],
        rot: int,
        mir: int,
    ) -> Dict[str, Tuple[int, int]]:
        if tmpl is None:
            pw = inst.fallback_height if rot in (90, 270) else inst.fallback_width
            ph = inst.fallback_width if rot in (90, 270) else inst.fallback_height
            cx_g = int(round((0.5 * pw) / self.grid_nm))
            cy_g = int(round((0.5 * ph) / self.grid_nm))
            return {plabel: (cx_g, cy_g) for plabel, _ in inst.ports_by_index}

        offsets: Dict[str, Tuple[int, int]] = {}
        pw = tmpl.raw_height if rot in (90, 270) else tmpl.raw_width
        ph = tmpl.raw_width if rot in (90, 270) else tmpl.raw_height
        for plabel, _ in inst.ports_by_index:
            shapes = tmpl.port_shapes_raw.get(plabel, [])
            if shapes:
                cxs: List[float] = []
                cys: List[float] = []
                for _, _, rbox in shapes:
                    tbox = transform_box_panda(rbox, tmpl.raw_bbox, 0, 0, rot, mir)
                    cx, cy = tbox.center_f
                    cxs.append(cx)
                    cys.append(cy)
                dx_g = int(round((sum(cxs) / len(cxs)) / self.grid_nm))
                dy_g = int(round((sum(cys) / len(cys)) / self.grid_nm))
            else:
                dx_g = int(round((0.5 * pw) / self.grid_nm))
                dy_g = int(round((0.5 * ph) / self.grid_nm))
            offsets[plabel] = (dx_g, dy_g)
        return offsets

    def _physical_size_g(self, inst: PlaceInstance, tmpl: Optional[PCellTemplate], rot: int) -> Tuple[int, int]:
        rw = tmpl.raw_width if tmpl is not None else inst.fallback_width
        rh = tmpl.raw_height if tmpl is not None else inst.fallback_height
        pw, ph = (rh, rw) if rot in (90, 270) else (rw, rh)
        return (
            max(1, int(math.ceil(pw / self.grid_nm))),
            max(1, int(math.ceil(ph / self.grid_nm))),
        )

    def _collect_symmetry_structure(
        self,
    ) -> Tuple[List[Tuple[str, str]], List[str], List[str], List[str]]:
        """Return `(sym_pairs, self_sym_insts, spine_normals, external_insts)`."""
        sym_pairs: List[Tuple[str, str]] = []
        self_sym: List[str] = []
        normals: List[str] = []
        grouped = set()
        for sg in self.db.symmetry_groups:
            for lname, rname in sg.pairs:
                if lname not in self.db.instances or rname not in self.db.instances:
                    continue
                if lname == rname:
                    if lname not in grouped:
                        self_sym.append(lname)
                        grouped.add(lname)
                elif lname not in grouped and rname not in grouped:
                    sym_pairs.append((lname, rname))
                    grouped.add(lname)
                    grouped.add(rname)
            for nname in sg.normals:
                if nname in self.db.instances and nname not in grouped:
                    normals.append(nname)
                    grouped.add(nname)
        externals = [inst.instance_name for inst in self.insts if inst.instance_name not in grouped]
        return sym_pairs, self_sym, normals, externals

    def _build_pair_options(
        self,
        li: PlaceInstance,
        ri: Optional[PlaceInstance],
        *,
        allow_rotation: bool,
        vertical: bool,
        is_self_sym: bool,
        fixed_current: bool,
    ) -> List[_PlacementOption]:
        if fixed_current:
            v_idx = li.variant_idx if (li.variants and 0 <= li.variant_idx < len(li.variants)) else 0
            tmpl_l = self._template_for_variant(li, v_idx)
            w_g, h_g = self._physical_size_g(li, tmpl_l, li.rotate_time)
            if ri is not None:
                r_rot, r_mir = mirror_partner_orientation(li.rotate_time, li.mirror_flag, vertical)
                tmpl_r = self._template_for_variant(ri, v_idx)
                po_r = self._port_offsets_g(ri, tmpl_r, r_rot, r_mir)
            else:
                r_rot, r_mir = li.rotate_time, li.mirror_flag
                po_r = {}
            return [
                _PlacementOption(
                    variant_idx=v_idx,
                    rot_left=li.rotate_time,
                    mir_left=li.mirror_flag,
                    w_g=w_g,
                    h_g=h_g,
                    rot_right=r_rot,
                    mir_right=r_mir,
                    port_offsets_left=self._port_offsets_g(li, tmpl_l, li.rotate_time, li.mirror_flag),
                    port_offsets_right=po_r,
                )
            ]

        rot_list = (0, 180) if (is_self_sym or not allow_rotation) else (0, 180, 90, 270)
        n_vars = max(1, len(li.variants))
        options: List[_PlacementOption] = []
        seen_sigs = set()

        for v_idx in range(n_vars):
            tmpl_l = self._template_for_variant(li, v_idx)
            tmpl_r = self._template_for_variant(ri, v_idx) if ri is not None else None
            for rot_l in rot_list:
                w_g, h_g = self._physical_size_g(li, tmpl_l, rot_l)
                for mir_l in (0, 1):
                    po_l = self._port_offsets_g(li, tmpl_l, rot_l, mir_l)
                    if ri is not None:
                        rot_r, mir_r = mirror_partner_orientation(rot_l, mir_l, vertical)
                        po_r = self._port_offsets_g(ri, tmpl_r, rot_r, mir_r)
                    else:
                        rot_r, mir_r = rot_l, mir_l
                        po_r = {}
                    sig = (
                        v_idx,
                        w_g,
                        h_g,
                        tuple(sorted(po_l.items())),
                        tuple(sorted(po_r.items())),
                    )
                    if sig in seen_sigs and len(options) > 0:
                        continue
                    seen_sigs.add(sig)
                    options.append(
                        _PlacementOption(
                            variant_idx=v_idx,
                            rot_left=rot_l,
                            mir_left=mir_l,
                            w_g=w_g,
                            h_g=h_g,
                            rot_right=rot_r,
                            mir_right=mir_r,
                            port_offsets_left=po_l,
                            port_offsets_right=po_r,
                        )
                    )
        return options

    def _compute_bounds_g(self) -> Tuple[int, int]:
        """Tighter conservative canvas upper bound `(max_x_g, max_y_g)` in grid units."""
        ws: List[int] = []
        hs: List[int] = []
        for inst in self.insts:
            mw, mh = inst.width, inst.height
            for tmpl in inst.variants:
                mw = max(mw, tmpl.raw_width, tmpl.raw_height)
                mh = max(mh, tmpl.raw_width, tmpl.raw_height)
            ws.append(int(math.ceil(mw / self.grid_nm)) + self.sp_x_g)
            hs.append(int(math.ceil(mh / self.grid_nm)) + self.well_gap_g)
        # Allow up to ~60% of serial chain length on each axis (generous yet prevents huge domain search)
        sum_w = sum(ws)
        sum_h = sum(hs)
        max_x_g = max(600, int(math.ceil(sum_w * 0.65)) + self.sp_x_g)
        max_y_g = max(600, int(math.ceil(sum_h * 0.85)) + self.well_gap_g)
        return max_x_g, max_y_g

    def _apply_solution_and_shift(
        self,
        coords_g: Dict[str, Tuple[int, int]],
        chosen_opts: Dict[str, Tuple[int, int, int]],
        axis_x_g: int,
    ) -> Box:
        g = self.grid_nm
        for iname, (v_idx, rot, mir) in chosen_opts.items():
            inst = self.db.instances[iname]
            if inst.variants and 0 <= v_idx < len(inst.variants):
                inst.set_variant(v_idx, self.db.pins)
            inst.rotate_time = rot
            inst.mirror_flag = mir

        if not coords_g:
            return Box(0, 0, 0, 0)

        min_xg = min(xy[0] for xy in coords_g.values())
        min_yg = min(xy[1] for xy in coords_g.values())
        origin_g = int(round(self.origin_nm / g))
        dx_g = origin_g - min_xg
        dy_g = origin_g - min_yg

        for iname, (xg, yg) in coords_g.items():
            inst = self.db.instances[iname]
            inst.x = (xg + dx_g) * g
            inst.y = (yg + dy_g) * g

        self.db.symmetry_axis_x = (axis_x_g + dx_g) * g
        return self.db.compute_core_bbox()

    def _solve_cp_model(
        self,
        *,
        mode: str,
        max_time_sec: float,
        allow_rotation: bool,
        warm_start: bool,
        fixed_current: bool,
        cx_target: Optional[np.ndarray] = None,
        cy_target: Optional[np.ndarray] = None,
        axis_x_target: Optional[float] = None,
    ) -> Tuple[Optional[CPSATPlacementReport], Optional[Box]]:
        t0 = time.perf_counter()
        if not self.insts:
            return (
                CPSATPlacementReport(
                    status="OPTIMAL",
                    solve_time_sec=0.0,
                    num_instances=0,
                    num_options=0,
                    objective_value=0.0,
                    hpwl_nm=0,
                    weighted_hpwl_nm=0.0,
                    area_um2=0.0,
                    is_optimal=True,
                    mode=mode,
                ),
                Box(0, 0, 0, 0),
            )

        model = cp_model.CpModel()
        vertical = self.db.shared_cfg.symisland_is_vertical
        sym_pairs, self_sym, normals, externals = self._collect_symmetry_structure()
        max_x_g, max_y_g = self._compute_bounds_g()
        if cx_target is not None and len(cx_target) > 0:
            max_x_g = max(max_x_g, int(math.ceil(float(np.max(cx_target)) / self.grid_nm)) + 400)
        if cy_target is not None and len(cy_target) > 0:
            max_y_g = max(max_y_g, int(math.ceil(float(np.max(cy_target)) / self.grid_nm)) + 400)

        x_vars: Dict[str, cp_model.IntVar] = {}
        y_vars: Dict[str, cp_model.IntVar] = {}
        eff_w: Dict[str, cp_model.LinearExpr | int] = {}
        eff_h: Dict[str, cp_model.LinearExpr | int] = {}
        port_x: Dict[Tuple[str, str], cp_model.LinearExpr] = {}
        port_y: Dict[Tuple[str, str], cp_model.LinearExpr] = {}

        all_x_intervals: List[cp_model.IntervalVar] = []
        all_y_intervals: List[cp_model.IntervalVar] = []

        unit_option_records: List[
            Tuple[str, Optional[str], List[Tuple[cp_model.BoolVar, _PlacementOption]]]
        ] = []
        total_options = 0
        rot_penalty_terms: List[cp_model.BoolVar] = []

        axis_x_g = model.NewIntVar(0, max_x_g, "axis_x_g")

        def _register_single(
            iname: str,
            opts: List[_PlacementOption],
            b_vars: List[cp_model.BoolVar],
            is_right_partner: bool = False,
        ) -> None:
            inst = self.db.instances[iname]
            xv = model.NewIntVar(0, max_x_g, f"x_{iname}")
            yv = model.NewIntVar(0, max_y_g, f"y_{iname}")
            x_vars[iname] = xv
            y_vars[iname] = yv

            # Group options by unique physical footprint `(w_g, h_g)` so `AddNoOverlap2D`
            # creates at most ONE fixed/optional interval per distinct rectangle size!
            shape_groups: Dict[Tuple[int, int], List[int]] = {}
            for k, opt in enumerate(opts):
                shape_groups.setdefault((opt.w_g, opt.h_g), []).append(k)

            if len(shape_groups) == 1:
                (w_g, h_g) = next(iter(shape_groups.keys()))
                x_iv = model.NewFixedSizeIntervalVar(xv, w_g + self.sp_x_g, f"xiv_{iname}")
                y_iv = model.NewFixedSizeIntervalVar(yv, h_g + self.sp_y_g, f"yiv_{iname}")
                all_x_intervals.append(x_iv)
                all_y_intervals.append(y_iv)
                eff_w[iname] = w_g
                eff_h[iname] = h_g
            else:
                w_terms = []
                h_terms = []
                for s_idx, ((w_g, h_g), k_indices) in enumerate(shape_groups.items()):
                    if len(k_indices) == 1:
                        sbv = b_vars[k_indices[0]]
                    else:
                        sbv = model.NewBoolVar(f"shp_{iname}_{s_idx}")
                        model.Add(sbv == sum(b_vars[k] for k in k_indices))
                    x_iv = model.NewOptionalFixedSizeIntervalVar(
                        xv, w_g + self.sp_x_g, sbv, f"xiv_{iname}_{s_idx}"
                    )
                    y_iv = model.NewOptionalFixedSizeIntervalVar(
                        yv, h_g + self.sp_y_g, sbv, f"yiv_{iname}_{s_idx}"
                    )
                    all_x_intervals.append(x_iv)
                    all_y_intervals.append(y_iv)
                    w_terms.append(w_g * sbv)
                    h_terms.append(h_g * sbv)
                eff_w[iname] = sum(w_terms)
                eff_h[iname] = sum(h_terms)

            for plabel, _ in inst.ports_by_index:
                if (iname, plabel) in port_x:
                    continue
                dx_vals = []
                dy_vals = []
                for opt in opts:
                    po = opt.port_offsets_right if is_right_partner else opt.port_offsets_left
                    dx_vals.append(po.get(plabel, (opt.w_g // 2, opt.h_g // 2))[0])
                    dy_vals.append(po.get(plabel, (opt.w_g // 2, opt.h_g // 2))[1])
                if len(set(dx_vals)) == 1:
                    port_x[(iname, plabel)] = xv + dx_vals[0]
                else:
                    port_x[(iname, plabel)] = xv + sum(dx_vals[k] * b_vars[k] for k in range(len(opts)))
                if len(set(dy_vals)) == 1:
                    port_y[(iname, plabel)] = yv + dy_vals[0]
                else:
                    port_y[(iname, plabel)] = yv + sum(dy_vals[k] * b_vars[k] for k in range(len(opts)))

        # 1. Symmetry pairs share boolean selector literals so shape/orientation mirror exactly
        half_sp_x_g = max(1, math.ceil(self.sp_x_g / 2))
        for lname, rname in sym_pairs:
            li = self.db.instances[lname]
            ri = self.db.instances[rname]
            opts = self._build_pair_options(
                li,
                ri,
                allow_rotation=allow_rotation,
                vertical=vertical,
                is_self_sym=False,
                fixed_current=fixed_current,
            )
            b_vars: List[cp_model.BoolVar] = []
            for k, opt in enumerate(opts):
                bv = model.NewBoolVar(f"opt_{lname}_{rname}_{k}")
                b_vars.append(bv)
                if opt.rot_left in (90, 270):
                    rot_penalty_terms.append(bv)
            model.AddExactlyOne(b_vars)
            total_options += len(opts)

            _register_single(lname, opts, b_vars, is_right_partner=False)
            _register_single(rname, opts, b_vars, is_right_partner=True)

            # Exact reflection symmetry across `x = axis_x_g`
            model.Add(x_vars[lname] + x_vars[rname] + eff_w[lname] == 2 * axis_x_g)
            model.Add(y_vars[lname] == y_vars[rname])
            model.Add(x_vars[rname] >= axis_x_g + half_sp_x_g)

            unit_option_records.append((lname, rname, list(zip(b_vars, opts))))

        # 2. Self-symmetric paired devices (`li == ri`)
        for sname in self_sym:
            si = self.db.instances[sname]
            opts = self._build_pair_options(
                si,
                None,
                allow_rotation=False,
                vertical=vertical,
                is_self_sym=True,
                fixed_current=fixed_current,
            )
            b_vars = [model.NewBoolVar(f"opt_{sname}_{k}") for k in range(len(opts))]
            model.AddExactlyOne(b_vars)
            total_options += len(opts)
            _register_single(sname, opts, b_vars, is_right_partner=False)
            all_even = all(opt.w_g % 2 == 0 for opt in opts)
            if all_even:
                model.Add(2 * x_vars[sname] + eff_w[sname] == 2 * axis_x_g)
            else:
                diff = model.NewIntVar(-1, 1, f"self_off_{sname}")
                model.Add(2 * x_vars[sname] + eff_w[sname] - 2 * axis_x_g == diff)
            unit_option_records.append((sname, None, list(zip(b_vars, opts))))

        # 3. Spine normals (`sg.normals`) and external ungrouped devices
        spine_bias_terms: List[cp_model.IntVar] = []
        for iname in normals + externals:
            inst = self.db.instances[iname]
            opts = self._build_pair_options(
                inst,
                None,
                allow_rotation=allow_rotation,
                vertical=vertical,
                is_self_sym=False,
                fixed_current=fixed_current,
            )
            b_vars = []
            for k, opt in enumerate(opts):
                bv = model.NewBoolVar(f"opt_{iname}_{k}")
                b_vars.append(bv)
                if opt.rot_left in (90, 270):
                    rot_penalty_terms.append(bv)
            model.AddExactlyOne(b_vars)
            total_options += len(opts)
            _register_single(iname, opts, b_vars, is_right_partner=False)
            if iname in normals:
                sb = model.NewIntVar(0, 2 * max_x_g, f"spine_dev_{iname}")
                model.AddAbsEquality(sb, 2 * x_vars[iname] + eff_w[iname] - 2 * axis_x_g)
                spine_bias_terms.append(sb)
            unit_option_records.append((iname, None, list(zip(b_vars, opts))))

        # 4. Native 2D non-overlap constraint (zero Big-M)
        model.AddNoOverlap2D(all_x_intervals, all_y_intervals)

        # 5. Contiguous single-NWELL polarity band separation: NMOS below `y_well_split_g`, PMOS above
        nmos_insts = [inst.instance_name for inst in self.insts if self._inst_polarity(inst) < 0]
        pmos_insts = [inst.instance_name for inst in self.insts if self._inst_polarity(inst) > 0]
        if nmos_insts and pmos_insts:
            y_well_split_g = model.NewIntVar(0, max_y_g, "y_well_split_g")
            for nname in nmos_insts:
                model.Add(y_vars[nname] + eff_h[nname] + self.well_gap_g <= y_well_split_g)
            for pname in pmos_insts:
                model.Add(y_vars[pname] >= y_well_split_g)

        # 6. Bounding box & sensitivity-weighted linear HPWL
        w_box_g = model.NewIntVar(1, max_x_g, "W_g")
        h_box_g = model.NewIntVar(1, max_y_g, "H_g")
        for inst in self.insts:
            iname = inst.instance_name
            model.Add(w_box_g >= x_vars[iname] + eff_w[iname])
            model.Add(h_box_g >= y_vars[iname] + eff_h[iname])

        weighted_hpwl_terms: List[cp_model.LinearExpr] = []
        for net_name, net in sorted(self.db.nets.items()):
            if net.is_power or net.is_ground or net.is_io:
                continue
            if len(net.pin_indices) < 2:
                continue
            nw_scaled = max(1, int(round(10.0 * max(0.0, float(net.weight)))))
            pxs = []
            pys = []
            for pidx in net.pin_indices:
                pin = self.db.pins[pidx]
                key = (pin.instance_name, pin.port_name)
                if key in port_x:
                    pxs.append(port_x[key])
                    pys.append(port_y[key])
            if len(pxs) < 2:
                continue
            nxmin = model.NewIntVar(0, max_x_g, f"nxmin_{net_name}")
            nxmax = model.NewIntVar(0, max_x_g, f"nxmax_{net_name}")
            nymin = model.NewIntVar(0, max_y_g, f"nymin_{net_name}")
            nymax = model.NewIntVar(0, max_y_g, f"nymax_{net_name}")
            for px_e in pxs:
                model.Add(nxmin <= px_e)
                model.Add(nxmax >= px_e)
            for py_e in pys:
                model.Add(nymin <= py_e)
                model.Add(nymax >= py_e)
            weighted_hpwl_terms.append(nw_scaled * ((nxmax - nxmin) + (nymax - nymin)))

        # Aspect ratio soft penalty `|W_g - H_g|`
        ar_diff_g = model.NewIntVar(0, max_x_g + max_y_g, "ar_diff_g")
        model.AddAbsEquality(ar_diff_g, w_box_g - h_box_g)

        obj_terms: List[cp_model.LinearExpr] = []
        if mode == "legalize" and cx_target is not None and cy_target is not None:
            name_to_idx = {inst.instance_name: idx for idx, inst in enumerate(self.insts)}
            raw_tx_nm = [float(cx_target[name_to_idx[inst.instance_name]]) - 0.5 * inst.width for inst in self.insts]
            raw_ty_nm = [float(cy_target[name_to_idx[inst.instance_name]]) - 0.5 * inst.height for inst in self.insts]
            shift_x_nm = -min(raw_tx_nm) if raw_tx_nm else 0.0
            shift_y_nm = -min(raw_ty_nm) if raw_ty_nm else 0.0
            disp_w = max(8, 240 // max(1, len(self.insts)))
            for inst in self.insts:
                iname = inst.instance_name
                idx = name_to_idx[iname]
                tx_g = max(0, int(round((float(cx_target[idx]) - 0.5 * inst.width + shift_x_nm) / self.grid_nm)))
                ty_g = max(0, int(round((float(cy_target[idx]) - 0.5 * inst.height + shift_y_nm) / self.grid_nm)))
                dx_dev = model.NewIntVar(0, max_x_g, f"dx_dev_{iname}")
                dy_dev = model.NewIntVar(0, max_y_g, f"dy_dev_{iname}")
                model.AddAbsEquality(dx_dev, x_vars[iname] - tx_g)
                model.AddAbsEquality(dy_dev, y_vars[iname] - ty_g)
                obj_terms.append(disp_w * (dx_dev + dy_dev))
            if axis_x_target is not None:
                tax_g = max(0, int(round((float(axis_x_target) + shift_x_nm) / self.grid_nm)))
                ax_dev = model.NewIntVar(0, max_x_g, "ax_dev")
                model.AddAbsEquality(ax_dev, axis_x_g - tax_g)
                obj_terms.append(disp_w * ax_dev)
            obj_terms.append(180 * (w_box_g + h_box_g))
            if weighted_hpwl_terms:
                obj_terms.append(sum(weighted_hpwl_terms))
            obj_terms.append(35 * ar_diff_g)
        else:
            # Global exact placement objective: balanced perimeter compactness + weighted HPWL + aspect balance
            perim_weight = max(120, 45 * max(1, len(weighted_hpwl_terms)))
            obj_terms.append(perim_weight * (w_box_g + h_box_g))
            if weighted_hpwl_terms:
                obj_terms.append(sum(weighted_hpwl_terms))
            obj_terms.append(max(40, perim_weight // 4) * ar_diff_g)
            if spine_bias_terms:
                obj_terms.append(120 * sum(spine_bias_terms))
            if rot_penalty_terms:
                obj_terms.append(40 * sum(rot_penalty_terms))

        model.Minimize(sum(obj_terms))

        # Optional warm-start hints from current `db` placement
        if warm_start and any(inst.x != 0 or inst.y != 0 for inst in self.insts):
            min_cur_x = min(inst.x for inst in self.insts)
            min_cur_y = min(inst.y for inst in self.insts)
            shift_hint_x = max(0, -min_cur_x)
            shift_hint_y = max(0, -min_cur_y)
            for inst in self.insts:
                model.AddHint(x_vars[inst.instance_name], max(0, (inst.x + shift_hint_x) // self.grid_nm))
                model.AddHint(y_vars[inst.instance_name], max(0, (inst.y + shift_hint_y) // self.grid_nm))
            if self.db.symmetry_axis_x > 0:
                model.AddHint(axis_x_g, max(0, (self.db.symmetry_axis_x + shift_hint_x) // self.grid_nm))
            for lname, _, pairs_b in unit_option_records:
                li = self.db.instances[lname]
                for bv, opt in pairs_b:
                    match = (
                        opt.variant_idx == li.variant_idx
                        and opt.rot_left == li.rotate_time
                        and opt.mir_left == li.mirror_flag
                    )
                    model.AddHint(bv, 1 if match else 0)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = max(0.2, float(max_time_sec))
        solver.parameters.num_search_workers = 4
        status_code = solver.Solve(model)
        elapsed = time.perf_counter() - t0
        status_name = solver.StatusName(status_code)

        if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return (
                CPSATPlacementReport(
                    status=status_name,
                    solve_time_sec=round(elapsed, 4),
                    num_instances=len(self.insts),
                    num_options=total_options,
                    objective_value=float("inf"),
                    hpwl_nm=int(round(self.db.compute_hpwl())),
                    weighted_hpwl_nm=round(self.db.compute_weighted_hpwl(), 2),
                    area_um2=round(self.db.compute_core_bbox().area / 1e6, 4),
                    is_optimal=False,
                    mode=mode,
                ),
                None,
            )

        coords_g: Dict[str, Tuple[int, int]] = {
            inst.instance_name: (int(solver.Value(x_vars[inst.instance_name])), int(solver.Value(y_vars[inst.instance_name])))
            for inst in self.insts
        }
        chosen_opts: Dict[str, Tuple[int, int, int]] = {}
        for lname, rname, pairs_b in unit_option_records:
            for bv, opt in pairs_b:
                if solver.Value(bv) == 1:
                    chosen_opts[lname] = (opt.variant_idx, opt.rot_left, opt.mir_left)
                    if rname is not None:
                        chosen_opts[rname] = (opt.variant_idx, opt.rot_right, opt.mir_right)
                    break

        bb = self._apply_solution_and_shift(coords_g, chosen_opts, int(solver.Value(axis_x_g)))
        hpwl_nm = int(round(self.db.compute_hpwl()))
        whpwl_nm = round(self.db.compute_weighted_hpwl(), 2)
        report = CPSATPlacementReport(
            status=status_name,
            solve_time_sec=round(elapsed, 4),
            num_instances=len(self.insts),
            num_options=total_options,
            objective_value=float(solver.ObjectiveValue()),
            hpwl_nm=hpwl_nm,
            weighted_hpwl_nm=whpwl_nm,
            area_um2=round(bb.area / 1e6, 4),
            is_optimal=(status_code == cp_model.OPTIMAL),
            mode=mode,
        )
        return report, bb

    def run(
        self,
        max_time_sec: float = 5.0,
        allow_rotation: bool = True,
        warm_start: bool = True,
    ) -> CPSATPlacementReport:
        """Solve exact analog placement using OR-Tools CP-SAT."""
        report, _ = self._solve_cp_model(
            mode="exact_global",
            max_time_sec=max_time_sec,
            allow_rotation=allow_rotation,
            warm_start=warm_start,
            fixed_current=False,
        )
        assert report is not None
        return report

    def legalize(
        self,
        cx_target: Sequence[float] | np.ndarray,
        cy_target: Sequence[float] | np.ndarray,
        axis_x_target: float,
        max_time_sec: float = 3.0,
    ) -> Optional[Box]:
        """Minimum-displacement CP-SAT legalization preserving continuous global topology."""
        report, bb = self._solve_cp_model(
            mode="legalize",
            max_time_sec=max_time_sec,
            allow_rotation=False,
            warm_start=False,
            fixed_current=True,
            cx_target=np.asarray(cx_target, dtype=np.float64),
            cy_target=np.asarray(cy_target, dtype=np.float64),
            axis_x_target=float(axis_x_target),
        )
        if report is None or bb is None:
            return None
        return bb
