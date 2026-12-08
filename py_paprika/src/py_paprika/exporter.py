"""Exporters for `gp.json`, `<top>.gp.gds`, `db_size_information.json`, `pp.json`, `<top>.pp.gds`, and `placement_summary.json`."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from .analytical_placer import AnalyticalPlacementReport
from .cpsat_placer import CPSATPlacementReport
from .db import Box, PlaceHierDB
from .gds_io import GdsCell, GdsLibrary, GdsPolygon, GdsText, write_gds
from .post_place import PostPlaceSummary
from .sa_placer import CompactPlacementReport, SAPlacementReport
from .verifier import PlacementVerificationReport


def build_gp_gds_library(db: PlaceHierDB) -> GdsLibrary:
    """Build `<top>.gp.gds` library containing placed, transformed device + dummy polygons."""
    polys: List[GdsPolygon] = []
    texts: List[GdsText] = []
    for inst in db.ordered_instances():
        polys.extend(inst.transformed_polygons())
        texts.extend(inst.transformed_texts())
    for dum in db.dummy_instances:
        polys.extend(dum.transformed_polygons())
        if db.dummy_lvs_marker is not None:
            m_lay, m_dt = db.dummy_lvs_marker
            dbb = dum.bbox
            polys.append(GdsPolygon.from_box(m_lay, m_dt, dbb.xmin, dbb.ymin, dbb.xmax, dbb.ymax))
    cell = GdsCell(name=db.top_cell, polygons=polys, texts=texts)
    return GdsLibrary(
        name=f"{db.top_cell}_LIB",
        user_units_per_dbu=db.rules.unit_r,
        meters_per_dbu=1e-9,
        cells={db.top_cell: cell},
    )


def build_pp_gds_library(db: PlaceHierDB) -> GdsLibrary:
    """Build `<top>.pp.gds` library: exact placed device + dummy polygons FIRST, followed by `post_place_polygons`."""
    polys: List[GdsPolygon] = []
    texts: List[GdsText] = []
    for inst in db.ordered_instances():
        polys.extend(inst.transformed_polygons())
        texts.extend(inst.transformed_texts())
    for dum in db.dummy_instances:
        polys.extend(dum.transformed_polygons())
        if db.dummy_lvs_marker is not None:
            m_lay, m_dt = db.dummy_lvs_marker
            dbb = dum.bbox
            polys.append(GdsPolygon.from_box(m_lay, m_dt, dbb.xmin, dbb.ymin, dbb.xmax, dbb.ymax))
    polys.extend(db.post_place_polygons)
    cell = GdsCell(name=db.top_cell, polygons=polys, texts=texts)
    return GdsLibrary(
        name=f"{db.top_cell}_LIB",
        user_units_per_dbu=db.rules.unit_r,
        meters_per_dbu=1e-9,
        cells={db.top_cell: cell},
    )


def export_db_size_information(db: PlaceHierDB, out_path: str | Path) -> Dict[str, Any]:
    """Write `db_size_information.json` fully compatible with BOTH `py_sageroute` and `PANDA/route.py`."""
    top_map: Dict[str, Dict[str, int]] = {}
    cells_list: List[Dict[str, Any]] = []
    for inst in db.ordered_instances():
        rec = {
            "x": int(inst.x),
            "y": int(inst.y),
            "width": int(inst.width),
            "height": int(inst.height),
            "rotate_time": int(inst.rotate_time),
            "mirror_flag": int(inst.mirror_flag),
        }
        top_map[inst.instance_name] = rec
        cells_list.append(
            {
                "idx": inst.idx,
                "inst_name": inst.instance_name,
                "hier_name": inst.hier_name,
                "model_name": inst.model_name,
                **rec,
            }
        )

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    eff_dir = str((p.parent / "cluster_pcells").resolve()) if (db.cluster_pcell_dir and (p.parent / "cluster_pcells").exists()) else db.cluster_pcell_dir

    payload: Dict[str, Any] = {
        "top_cell": db.top_cell,
        "symmetry_axis_x": int(db.symmetry_axis_x),
        "cluster_mode": db.cluster_mode,
        "cluster_pcell_dir": db.cluster_pcell_dir,
        "effective_cell_gds_dir": eff_dir,
        "abutment_pairs": [list(pair) for pair in db.abutment_pairs],
        "pair_transforms": dict(db.pair_transforms),
        "net_weights": {
            net_name: {
                "w_c": float(net.weight_c),
                "w_r": float(net.weight_r),
                "is_aggressor": bool(net.is_aggressor),
                "role": str(net.weight_role),
            }
            for net_name, net in sorted(db.nets.items())
        },
        "forced_shield_nets": sorted(db.forced_shield_nets),
        db.top_cell: top_map,
        "cells": cells_list,
        "dummy_instances": [
            {
                "name": d.name,
                "model_name": d.model_name,
                "polarity": "PMOS" if d.polarity > 0 else "NMOS",
                "tie_net": d.tie_net,
                "role": d.role,
                "x": int(d.x),
                "y": int(d.y),
                "width": int(d.width),
                "height": int(d.height),
                "rotate_time": int(d.rotate_time),
                "mirror_flag": int(d.mirror_flag),
            }
            for d in db.dummy_instances
        ],
    }
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def export_gp_json(db: PlaceHierDB, hpwl_nm: int, out_path: str | Path) -> Dict[str, Any]:
    """Write `gp.json` recording global-placed & legalized device coordinates."""
    core_bb = db.compute_core_bbox()
    payload: Dict[str, Any] = {
        "top_cell": db.top_cell,
        "symmetry_axis_x": int(db.symmetry_axis_x),
        "core_bbox_nm": [core_bb.xmin, core_bb.ymin, core_bb.xmax, core_bb.ymax],
        "core_width_nm": core_bb.width,
        "core_height_nm": core_bb.height,
        "core_area_um2": round(core_bb.area / 1e6, 4),
        "hpwl_nm": int(hpwl_nm),
        "instances": {
            inst.instance_name: {
                "x": inst.x,
                "y": inst.y,
                "width": inst.width,
                "height": inst.height,
                "rotate_time": inst.rotate_time,
                "mirror_flag": inst.mirror_flag,
                "model": inst.model_name,
            }
            for inst in db.ordered_instances()
        },
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def export_pp_json(db: PlaceHierDB, pp_summary: PostPlaceSummary, out_path: str | Path) -> Dict[str, Any]:
    """Write `pp.json` recording synthesized NWELLs, Guard Ring, and Power Stripes."""
    def _b(box: Box) -> List[int]:
        return [box.xmin, box.ymin, box.xmax, box.ymax]

    payload: Dict[str, Any] = {
        "top_cell": db.top_cell,
        "nwell_boxes_nm": [_b(b) for b in pp_summary.nwell_boxes],
        "nwell_pickup_boxes_nm": [_b(b) for b in pp_summary.nwell_pickup_boxes],
        "pickup_contact_count": pp_summary.pickup_contact_count,
        "latchup_max_tap_distance_nm": pp_summary.latchup_max_tap_distance_nm,
        "guard_ring_inner_bbox_nm": _b(pp_summary.guard_ring_inner_bbox),
        "guard_ring_outer_bbox_nm": _b(pp_summary.guard_ring_outer_bbox),
        "guard_ring_contact_count": pp_summary.guard_ring_contact_count,
        "vdd_stripe_bbox_nm": _b(pp_summary.vdd_stripe_bbox),
        "vss_stripe_bbox_nm": _b(pp_summary.vss_stripe_bbox),
        "total_post_polygons": pp_summary.total_post_polygons,
        "tagged_post_metals": list(db.post_metals_tagged),
        "tagged_post_vias": list(db.post_vias_tagged),
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def export_llm_net_weights(db: PlaceHierDB, out_path: str | Path) -> Dict[str, Any]:
    """Write `<output_dir>/llm_net_weights.json` capturing resolved net weights and metadata."""
    payload: Dict[str, Any] = {
        "meta": dict(db.llm_weights_meta),
        "forced_shield_nets": sorted(db.forced_shield_nets),
        "nets": {
            net_name: {
                "net_name": net_name,
                "w_c": float(net.weight_c),
                "w_r": float(net.weight_r),
                "is_aggressor": bool(net.is_aggressor),
                "role": str(net.weight_role),
                "reason": str(net.weight_reason),
                "forced_shield": bool(net.forced_shield),
            }
            for net_name, net in sorted(db.nets.items())
        },
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _infer_dummy_lvs_params(db: PlaceHierDB, dum: Any) -> Tuple[str, str, int]:
    l_nm = 65
    w_nm = 200
    nf = 1
    tmpl = getattr(dum, "template", None)
    if tmpl is not None:
        if tmpl.od_boxes_raw:
            w_nm = max(65, min(b.height for b in tmpl.od_boxes_raw))
            od_y0 = min(b.ymin for b in tmpl.od_boxes_raw)
            od_y1 = max(b.ymax for b in tmpl.od_boxes_raw)
        else:
            od_y0, od_y1 = 0, w_nm
        po_lay = db.rules.get_layer_id("PO", 17)
        gate_xs: set[int] = set()
        gate_ws: List[int] = []
        for poly in tmpl.polygons:
            if poly.layer != po_lay:
                continue
            bx0, by0, bx1, by1 = poly.bbox
            if by0 <= od_y1 and by1 >= od_y0 and (bx1 - bx0) <= 150:
                gate_xs.add(bx0)
                gate_ws.append(bx1 - bx0)
        if gate_xs:
            nf = max(1, len(gate_xs))
        if gate_ws:
            l_nm = max(65, min(gate_ws))
    return f"{l_nm}n", f"{w_nm}n", nf


def export_lvs_netlist(db: PlaceHierDB, out_path: str | Path) -> Path:
    """Write LVS SPICE netlist containing all active MOS and all static dummy MOS 1:1 with GDS."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    top_sub = db.subckts.get(db.top_cell)
    top_ports = " ".join(top_sub.ports) if (top_sub and top_sub.ports) else " ".join(db.shared_cfg.io_nets)
    top_port_set = set(top_sub.ports) if top_sub else set(db.shared_cfg.io_nets)
    prefix = f"{db.top_cell}_"

    lines = [
        f"* LVS netlist exported by py_paprika ({db.top_cell}): active={len(db.instances)} dummies={len(db.dummy_instances)}",
        f".subckt {db.top_cell} {top_ports}".strip(),
    ]
    for inst in db.ordered_instances():
        raw_nets: List[str] = []
        for _, hnet in inst.ports_by_index:
            if hnet.startswith(prefix) and hnet not in top_port_set:
                raw_nets.append(hnet[len(prefix) :])
            else:
                raw_nets.append(hnet)
        param_str = " ".join(f"{k}={v}" for k, v in inst.params.items())
        lines.append(f"{inst.instance_name} {' '.join(raw_nets)} {inst.model_name} {param_str}".strip())

    for dum in db.dummy_instances:
        l_str, w_str, nf_val = _infer_dummy_lvs_params(db, dum)
        lines.append(
            f"{dum.name} {dum.tie_net} {dum.tie_net} {dum.tie_net} {dum.tie_net} "
            f"{dum.model_name} l={l_str} w={w_str} nf={nf_val} m=1"
        )
    lines.append(f".ends {db.top_cell}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def export_all_artifacts(
    *,
    db: PlaceHierDB,
    output_dir: str | Path,
    mode: str,
    channel_spacing_nm: int,
    hpwl_nm: int,
    pp_summary: PostPlaceSummary,
    sa_report: Optional[SAPlacementReport],
    analytical_report: Optional[AnalyticalPlacementReport],
    runtime_sec: float,
    verify_fn: Any,
    cpsat_report: Optional[CPSATPlacementReport] = None,
    compact_report: Optional[CompactPlacementReport] = None,
) -> Dict[str, Any]:
    """Write all GDSII and JSON placement artifacts, run independent verification, and emit `placement_summary.json`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if db.cluster_mode == "parametric" and db.cluster_pcell_dir:
        cdir = Path(db.cluster_pcell_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        for inst in db.ordered_instances():
            tmpl = inst.active_template()
            if tmpl is None:
                continue
            gds_path = cdir / f"{db.top_cell}__{inst.instance_name}.gds"
            cell = GdsCell(
                name=f"{db.top_cell}__{inst.instance_name}",
                polygons=tmpl.polygons,
                texts=tmpl.texts,
            )
            lib = GdsLibrary(
                name=f"{db.top_cell}_CLUSTER_LIB",
                user_units_per_dbu=db.rules.unit_r,
                meters_per_dbu=1e-9,
                cells={cell.name: cell},
            )
            write_gds(lib, gds_path)

    gp_gds_path = out / f"{db.top_cell}.gp.gds"
    pp_gds_path = out / f"{db.top_cell}.pp.gds"
    gp_json_path = out / "gp.json"
    pp_json_path = out / "pp.json"
    db_size_path = out / "db_size_information.json"
    llm_weights_path = out / "llm_net_weights.json"
    lvs_sp_path = out / f"{db.top_cell}.lvs.sp"
    summary_path = out / "placement_summary.json"

    write_gds(build_gp_gds_library(db), gp_gds_path)
    write_gds(build_pp_gds_library(db), pp_gds_path)
    export_gp_json(db, hpwl_nm, gp_json_path)
    export_pp_json(db, pp_summary, pp_json_path)
    export_llm_net_weights(db, llm_weights_path)
    export_db_size_information(db, db_size_path)
    export_lvs_netlist(db, lvs_sp_path)
    if db.neighbor_completion == "split_parallel_fingers":
        export_lvs_netlist(db, out / f"{db.top_cell}.lvs_updated.sp")

    ver_report: PlacementVerificationReport = verify_fn(db, gp_gds_path, pp_gds_path)
    core_bb = db.compute_core_bbox()

    summary: Dict[str, Any] = {
        "engine": "py_paprika",
        "version": "0.2.0" if db.cluster_mode != "legacy" else "0.1.0",
        "top_cell": db.top_cell,
        "mode": mode,
        "cluster_mode": db.cluster_mode,
        "neighbor_completion": db.neighbor_completion,
        "channel_spacing_nm": channel_spacing_nm,
        "total_instances": ver_report.total_instances,
        "placed_instances": ver_report.placed_instances,
        "symmetry_axis_x_nm": db.symmetry_axis_x,
        "core_bbox_nm": [core_bb.xmin, core_bb.ymin, core_bb.xmax, core_bb.ymax],
        "core_width_nm": core_bb.width,
        "core_height_nm": core_bb.height,
        "core_area_um2": round(core_bb.area / 1e6, 4),
        "total_area_with_ring_um2": round(pp_summary.guard_ring_outer_bbox.area / 1e6, 4),
        "hpwl_nm": int(hpwl_nm),
        "hpwl_um": round(hpwl_nm / 1e3, 3),
        "weighted_hpwl_nm": round(db.compute_weighted_hpwl(), 2),
        "pr_validation": db.pr_validation,
        "sa_report": asdict(sa_report) if sa_report is not None else None,
        "analytical_report": asdict(analytical_report) if analytical_report is not None else None,
        "cpsat_report": asdict(cpsat_report) if cpsat_report is not None else None,
        "compact_report": asdict(compact_report) if compact_report is not None else None,
        "chain_metadata": dict(db.chain_metadata),
        "post_placement": {
            "nwell_count": len(pp_summary.nwell_boxes),
            "pickup_contacts": pp_summary.pickup_contact_count,
            "latchup_max_tap_distance_nm": pp_summary.latchup_max_tap_distance_nm,
            "guard_ring_contacts": pp_summary.guard_ring_contact_count,
            "total_post_polygons": pp_summary.total_post_polygons,
        },
        "verification": ver_report.to_dict(),
        "artifacts": {
            "gp_gds": str(gp_gds_path),
            "pp_gds": str(pp_gds_path),
            "gp_json": str(gp_json_path),
            "pp_json": str(pp_json_path),
            "db_size_information_json": str(db_size_path),
            "llm_net_weights_json": str(llm_weights_path),
            "lvs_sp": str(lvs_sp_path),
        },
        "runtime_sec": round(runtime_sec, 4),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
