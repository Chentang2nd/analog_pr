"""Command-line interface and programmatic pipeline runner for `py_paprika`."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .analytical_placer import AnalyticalPlacementReport, AnalyticalPlacer
from .chain_builder import apply_split_parallel_fingers
from .cluster_macro import prepare_cluster_pcells
from .cpsat_placer import CPSATPlacementReport, CPSATPlacer
from .db import PlaceHierDB
from .exporter import export_all_artifacts
from .hb_tree import HBStarTree
from .parsers import build_place_hierdb
from .post_place import run_post_placement
from .sa_placer import CompactPlacementReport, CompactSAPlacer, SAPlacementReport, SAPlacer
from .verifier import verify_placement_gds


def _capture_db_state(db: PlaceHierDB) -> Dict[str, Any]:
    return {
        "axis_x": int(db.symmetry_axis_x),
        "insts": {
            name: (inst.x, inst.y, inst.rotate_time, inst.mirror_flag, inst.variant_idx)
            for name, inst in db.instances.items()
        },
    }


def _restore_db_state(db: PlaceHierDB, state: Dict[str, Any]) -> None:
    db.symmetry_axis_x = int(state["axis_x"])
    for name, (x, y, rot, mir, vidx) in state["insts"].items():
        inst = db.instances[name]
        if inst.variants and 0 <= vidx < len(inst.variants) and inst.variant_idx != vidx:
            inst.set_variant(vidx, db.pins)
        inst.x = int(x)
        inst.y = int(y)
        inst.rotate_time = int(rot)
        inst.mirror_flag = int(mir)


def run_placement_pipeline(
    *,
    tech_json: str | Path,
    config_json: str | Path,
    netlist: str | Path,
    cell_gds_dir: str | Path,
    output_dir: str | Path,
    top_cell: Optional[str] = None,
    placepr_json: Optional[str | Path] = None,
    multi_sym_json: Optional[str | Path] = None,
    symmetry_json: Optional[str | Path] = None,
    sym_net_json: Optional[str | Path] = None,
    stdcell_json: Optional[str | Path] = None,
    mode: str = "compact",
    cluster_mode: str = "parametric",
    neighbor_completion: str = "od_break_dummy",
    channel_spacing_nm: int = 800,
    seed: Optional[int] = None,
    llm_cli: str = "auto",
    net_weights_json: Optional[str | Path] = None,
    refresh_llm_weights: bool = False,
    shield_nets: Optional[Sequence[str] | str] = None,
    dummy_lvs_marker: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute full `py_paprika` placement + legalization + post-placement + GDSII verification pipeline."""
    t0 = time.perf_counter()

    mode_norm = mode.strip().lower()
    if mode_norm not in ("compact", "hybrid", "cpsat", "sa", "analytical"):
        raise ValueError(
            f"Unsupported placement mode '{mode}'; choose from 'compact', 'hybrid', 'cpsat', 'sa', 'analytical'"
        )

    eff_cluster_mode = cluster_mode.strip().lower() if mode_norm == "compact" else "legacy"
    if eff_cluster_mode not in ("parametric", "fixed-pcell-tight", "legacy"):
        raise ValueError(
            f"Unsupported cluster_mode '{cluster_mode}'; choose from 'parametric', 'fixed-pcell-tight', 'legacy'"
        )
    eff_neighbor = neighbor_completion.strip().lower()
    if eff_neighbor not in ("od_break_dummy", "split_parallel_fingers"):
        raise ValueError(
            f"Unsupported neighbor_completion '{neighbor_completion}'; choose from 'od_break_dummy', 'split_parallel_fingers'"
        )

    sensitivity_mode = "calibrated" if mode_norm == "compact" else "legacy"
    db = build_place_hierdb(
        tech_json=tech_json,
        config_json=config_json,
        netlist=netlist,
        cell_gds_dir=cell_gds_dir,
        top_cell=top_cell,
        placepr_json=placepr_json,
        multi_sym_json=multi_sym_json,
        symmetry_json=symmetry_json,
        sym_net_json=sym_net_json,
        stdcell_json=stdcell_json,
        sensitivity_mode=sensitivity_mode,
        llm_cli=llm_cli,
        net_weights_json=net_weights_json,
        refresh_llm_weights=refresh_llm_weights,
        shield_nets=shield_nets,
        dummy_lvs_marker=dummy_lvs_marker,
    )

    sa_report: Optional[SAPlacementReport] = None
    analytical_report: Optional[AnalyticalPlacementReport] = None
    cpsat_report: Optional[CPSATPlacementReport] = None
    compact_report: Optional[CompactPlacementReport] = None

    if mode_norm == "compact" and eff_cluster_mode != "legacy":
        db.cluster_mode = eff_cluster_mode
        db.neighbor_completion = eff_neighbor
        if eff_neighbor == "split_parallel_fingers":
            apply_split_parallel_fingers(db, output_dir)
        prepare_cluster_pcells(db, output_dir, cluster_mode=eff_cluster_mode)

        compact_placer = CompactSAPlacer(
            db,
            origin_nm=1000,
            seed=seed,
            neighbor_completion=eff_neighbor,
        )
        compact_report = compact_placer.run()
        final_hpwl = compact_report.best_hpwl_nm
    else:
        db.cluster_mode = "legacy"
        hb_tree = HBStarTree(db, channel_spacing_nm=channel_spacing_nm, origin_nm=1000)
        sa_helper = SAPlacer(db, hb_tree, seed=seed)
        candidates: List[Tuple[float, float, Dict[str, Any]]] = []

        if mode_norm in ("sa", "hybrid", "compact"):
            sa_report = sa_helper.run()
            if sa_helper.compute_well_violation_nm2() == 0:
                sa_bb = db.compute_core_bbox()
                candidates.append(
                    (float(sa_helper.compute_weighted_hpwl_nm()), float(max(1, sa_bb.area)), _capture_db_state(db))
                )

        if mode_norm in ("analytical", "hybrid"):
            an_placer = AnalyticalPlacer(db, channel_spacing_nm=channel_spacing_nm, origin_nm=1000)
            analytical_report = an_placer.run(initialize_spread=(mode_norm == "analytical"))
            if sa_helper.compute_well_violation_nm2() == 0:
                an_bb = db.compute_core_bbox()
                candidates.append(
                    (float(sa_helper.compute_weighted_hpwl_nm()), float(max(1, an_bb.area)), _capture_db_state(db))
                )

        if mode_norm == "cpsat" or (mode_norm == "hybrid" and len(db.instances) <= 40):
            if candidates:
                ref_w = max(1.0, min(c[0] for c in candidates))
                ref_a = max(1.0, min(c[1] for c in candidates))
                best_cand = min(candidates, key=lambda c: 0.50 * (c[0] / ref_w) + 0.50 * (c[1] / ref_a))
                _restore_db_state(db, best_cand[2])

            cp_placer = CPSATPlacer(db, channel_spacing_nm=channel_spacing_nm, origin_nm=1000)
            cpsat_report = cp_placer.run(
                max_time_sec=5.0 if mode_norm == "cpsat" else 3.5,
                allow_rotation=True,
                warm_start=(mode_norm == "hybrid"),
            )
            if cpsat_report.status in ("OPTIMAL", "FEASIBLE") and sa_helper.compute_well_violation_nm2() == 0:
                cp_bb = db.compute_core_bbox()
                candidates.append(
                    (float(sa_helper.compute_weighted_hpwl_nm()), float(max(1, cp_bb.area)), _capture_db_state(db))
                )

        if mode_norm == "hybrid" and candidates:
            ref_w = max(1.0, min(c[0] for c in candidates))
            ref_a = max(1.0, min(c[1] for c in candidates))
            best_cand = min(candidates, key=lambda c: 0.45 * (c[0] / ref_w) + 0.55 * (c[1] / ref_a))
            _restore_db_state(db, best_cand[2])

        final_hpwl = sa_helper.compute_hpwl_nm() if db.instances else 0

    pp_summary = run_post_placement(db)
    runtime_sec = time.perf_counter() - t0

    summary = export_all_artifacts(
        db=db,
        output_dir=output_dir,
        mode=mode_norm,
        channel_spacing_nm=channel_spacing_nm,
        hpwl_nm=final_hpwl,
        pp_summary=pp_summary,
        sa_report=sa_report,
        analytical_report=analytical_report,
        cpsat_report=cpsat_report,
        compact_report=compact_report,
        runtime_sec=runtime_sec,
        verify_fn=verify_placement_gds,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="py-paprika",
        description="Standalone Python analog placement backend with compact parasitic-aware & legacy modes.",
    )
    parser.add_argument("--techfile", "--tech_json", dest="tech_json", required=True, help="Path to lef.json")
    parser.add_argument("--paramfile", "--config_json", dest="config_json", required=True, help="Path to allconfig.json")
    parser.add_argument("--netlist", dest="netlist", required=True, help="Path to SPICE netlist (.sp)")
    parser.add_argument("--pcelldir", "--cell_gds_dir", dest="cell_gds_dir", required=True, help="Directory of PCell .gds files")
    parser.add_argument("--result", "--output_dir", dest="output_dir", required=True, help="Output directory for GDS/JSON artifacts")
    parser.add_argument("--top_cell", "--top-cell", dest="top_cell", default=None, help="Top subcircuit name (auto-inferred if omitted)")
    parser.add_argument("--placepr", "--placepr_json", dest="placepr_json", default=None, help="Path to placepr.json")
    parser.add_argument("--multi_sym", "--multi_sym_json", dest="multi_sym_json", default=None, help="Path to multi_symmetric_group.json")
    parser.add_argument("--sym", "--symmetry_json", dest="symmetry_json", default=None, help="Optional path to symmetry.json")
    parser.add_argument("--sym_net", "--sym_net_json", dest="sym_net_json", default=None, help="Optional path to symmetric_net.json")
    parser.add_argument("--stdcell", "--stdcell_json", dest="stdcell_json", default=None, help="Optional path to stdcell.json")
    parser.add_argument(
        "--mode",
        choices=["compact", "hybrid", "cpsat", "sa", "analytical"],
        default="compact",
        help="Placement algorithm mode (default: compact)",
    )
    parser.add_argument(
        "--cluster-mode",
        "--cluster_mode",
        dest="cluster_mode",
        choices=["parametric", "fixed-pcell-tight", "legacy"],
        default="parametric",
        help="Compact PCell clustering mode (default: parametric)",
    )
    parser.add_argument(
        "--neighbor-completion",
        "--neighbor_completion",
        dest="neighbor_completion",
        choices=["od_break_dummy", "split_parallel_fingers"],
        default="od_break_dummy",
        help="Asymmetric single-ended neighbor completion policy (default: od_break_dummy)",
    )
    parser.add_argument(
        "--split-asymmetric-fingers",
        dest="split_asymmetric_fingers",
        action="store_true",
        help="Convenience flag enabling neighbor_completion=split_parallel_fingers",
    )
    parser.add_argument(
        "--channel-spacing-nm",
        "--channel_spacing_nm",
        dest="channel_spacing_nm",
        type=int,
        default=800,
        help="Minimum inter-device routing channel spacing in nm for legacy modes (default: 800)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override SA random seed")
    parser.add_argument(
        "--llm-cli",
        dest="llm_cli",
        choices=["auto", "agy", "claude", "gemini", "qwen", "off"],
        default="auto",
        help="Local LLM CLI used to resolve per-net routing weights (default: auto)",
    )
    parser.add_argument(
        "--net-weights-json",
        dest="net_weights_json",
        default=None,
        help="Optional pre-computed LLM net weights JSON override",
    )
    parser.add_argument(
        "--refresh-llm-weights",
        dest="refresh_llm_weights",
        action="store_true",
        help="Bypass LLM weight cache and re-query local CLI",
    )
    parser.add_argument(
        "--shield-nets",
        dest="shield_nets",
        default="",
        help="Comma-separated net names to explicitly force shielding tracks (default: empty)",
    )
    parser.add_argument(
        "--dummy-lvs-marker",
        dest="dummy_lvs_marker",
        default=None,
        help="Optional GDS layer:datatype (e.g. '63:0') marker polygon drawn over dummy MOS",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    neighbor_completion = "split_parallel_fingers" if args.split_asymmetric_fingers else args.neighbor_completion

    summary = run_placement_pipeline(
        tech_json=args.tech_json,
        config_json=args.config_json,
        netlist=args.netlist,
        cell_gds_dir=args.cell_gds_dir,
        output_dir=args.output_dir,
        top_cell=args.top_cell,
        placepr_json=args.placepr_json,
        multi_sym_json=args.multi_sym_json,
        symmetry_json=args.symmetry_json,
        sym_net_json=args.sym_net_json,
        stdcell_json=args.stdcell_json,
        mode=args.mode,
        cluster_mode=args.cluster_mode,
        neighbor_completion=neighbor_completion,
        channel_spacing_nm=args.channel_spacing_nm,
        seed=args.seed,
        llm_cli=args.llm_cli,
        net_weights_json=args.net_weights_json,
        refresh_llm_weights=args.refresh_llm_weights,
        shield_nets=args.shield_nets,
        dummy_lvs_marker=args.dummy_lvs_marker,
    )

    ver = summary["verification"]
    print(
        f"[py-paprika] top={summary['top_cell']} mode={summary['mode']} "
        f"cluster={summary.get('cluster_mode', 'legacy')} "
        f"placed={summary['placed_instances']}/{summary['total_instances']} "
        f"bbox={summary['core_width_nm']}x{summary['core_height_nm']}nm "
        f"core_area={summary['core_area_um2']}um^2 "
        f"ring_area={summary.get('total_area_with_ring_um2', summary['core_area_um2'])}um^2 "
        f"hpwl={summary['hpwl_um']}um time={summary['runtime_sec']}s"
    )
    print(
        f"[py-paprika] verify: zero_overlaps={ver['zero_device_overlaps']} "
        f"sym_mirrored={ver['all_sym_pairs_mirrored']} "
        f"(pairs={ver['symmetric_pairs_passed']}/{ver['symmetric_pairs_checked']}, "
        f"max_port_err={ver['max_sym_port_error_nm']}nm) "
        f"well_legal={ver['well_separation_legal']} "
        f"pickup={ver.get('nwell_pickup_legal', True)} "
        f"no_sb_short={ver.get('no_sb_mismatch_shorts', True)} "
        f"dummies_tied={ver.get('dummies_tied_legal', True)} "
        f"vert_gates={ver.get('vertical_gates_only', True)} "
        f"d_env={ver.get('max_d_env', 0.0)} "
        f"zero_shorts_drc={ver['zero_pin_shorts_or_drc']} "
        f"endlib={ver['gp_gds_audit']['valid_endlib']}/{ver['pp_gds_audit']['valid_endlib']}"
    )
    ok = (
        ver["placed_instances"] == ver["total_instances"]
        and ver["zero_device_overlaps"]
        and ver["all_sym_pairs_mirrored"]
        and ver["well_separation_legal"]
        and ver["zero_pin_shorts_or_drc"]
        and ver.get("nwell_pickup_legal", True)
        and ver.get("no_sb_mismatch_shorts", True)
        and ver.get("dummies_tied_legal", True)
        and ver.get("vertical_gates_only", True)
        and ver.get("d_env_zero_legal", True)
        and ver.get("m6_via5_drc_legal", True)
        and ver["gp_gds_audit"]["valid_endlib"]
        and ver["pp_gds_audit"]["valid_endlib"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
