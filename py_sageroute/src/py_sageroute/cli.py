"""PANDA / SAGERoute compatible CLI entrypoint (`py-sageroute` & `python -m py_sageroute.cli`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .astar_router import DetailedRouter
from .exporter import export_routing_artifacts
from .parsers import build_hierdb
from .post_place import prepare_post_placement


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="py-sageroute",
        description="Modular Python reproduction of PANDA / SAGERoute (DATE 2023) & SAGERoute 2.0 (DATE 2024)",
    )
    p.add_argument("--tech_json", required=True, help="Path to technology LEF JSON (lef.json)")
    p.add_argument("--config_json", required=True, help="Path to router config JSON (allconfig.json)")
    p.add_argument("--netlist", required=True, help="Path to clean SPICE subcircuit netlist (.sp)")
    p.add_argument("--cell_gds_dir", required=True, help="Directory containing device PCell GDSII files")
    p.add_argument("--sym_group_json", default=None, help="Path to multi_symmetric_group.json")
    p.add_argument("--sym_net_json", default=None, help="Path to symmetric_net.json")
    p.add_argument("--stdcell_json", default=None, help="Path to stdcell.json")
    p.add_argument("--symmetry_json", default=None, help="Path to symmetry.json")
    p.add_argument("--output_dir", required=True, help="Output directory for routed GDSII & JSON artifacts")
    p.add_argument("--top_cell", required=True, help="Top subcircuit name")

    # Extended SAGERoute / verification flags
    p.add_argument("--pp_gds", default=None, help="Optional existing post-processed placement GDS (<top>.pp.gds)")
    p.add_argument("--gp_gds", default=None, help="Optional global placement GDS (<top>.gp.gds)")
    p.add_argument("--placement_json", default=None, help="Optional placement JSON file")
    p.add_argument("--pp_json", default=None, help="Optional post-placement metadata JSON (pp.json)")
    p.add_argument("--elec", default=None, help="Optional electrical constraints JSON (elec.json)")
    p.add_argument(
        "--rule-mode",
        choices=["pdk-accurate", "panda-compat"],
        default="pdk-accurate",
        help="Design rule evaluation mode: realistic per-layer N65 PDK rules vs literal PANDA allconfig scalars",
    )
    p.add_argument(
        "--match-mode",
        choices=["electrical-coupled", "strict-mirror", "none"],
        default="electrical-coupled",
        help="Matched routing mode: parasitic-aware electrical+coupling matching, strict mirror, or unconstrained",
    )
    p.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Override max_iterations for negotiated-congestion rip-up & reroute",
    )
    p.add_argument(
        "--pin-access-mode",
        choices=["all_shapes", "unified_pin"],
        default=None,
        help="Pin finger connection mode (default: all_shapes in pdk-accurate, unified_pin in panda-compat)",
    )
    p.add_argument("--steiner-k", type=int, default=2, help="k-ary Steiner tree arity k >= 2")
    p.add_argument(
        "--sensitive-keepout",
        action="store_true",
        help="Enable sensitive differential-core M2/M3 keepout regions",
    )
    p.add_argument(
        "--net-weights-json",
        default=None,
        help="Optional pre-computed net weights JSON file overriding LLM/placement weights",
    )
    p.add_argument(
        "--llm-cli",
        choices=["auto", "agy", "claude", "gemini", "qwen", "off"],
        default="auto",
        help="Local LLM CLI used to resolve per-net (w_c, w_r, is_aggressor) weights when absent",
    )
    p.add_argument(
        "--shield-nets",
        nargs="*",
        default=None,
        help="Explicitly list nets requiring VSS shielding (default: none)",
    )
    return p


def run_pipeline(argv: Optional[Sequence[str]] = None) -> dict:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Default rip-up iterations: 8 in pdk-accurate or electrical-coupled if not explicitly overridden
    max_iters = args.max_iterations
    if max_iters is None and (args.rule_mode == "pdk-accurate" or args.match_mode == "electrical-coupled"):
        max_iters = 8

    pin_mode = args.pin_access_mode
    if pin_mode is None:
        pin_mode = "all_shapes" if args.rule_mode == "pdk-accurate" else "unified_pin"

    parsed_shield_nets = []
    if args.shield_nets:
        for tok in args.shield_nets:
            for part in str(tok).split(","):
                s = part.strip()
                if s:
                    parsed_shield_nets.append(s)

    db = build_hierdb(
        tech_json=args.tech_json,
        config_json=args.config_json,
        netlist=args.netlist,
        cell_gds_dir=args.cell_gds_dir,
        top_cell=args.top_cell,
        sym_group_json=args.sym_group_json,
        sym_net_json=args.sym_net_json,
        symmetry_json=args.symmetry_json,
        stdcell_json=args.stdcell_json,
        elec_json=args.elec,
        pp_gds=args.pp_gds,
        gp_gds=args.gp_gds,
        placement_json=args.placement_json,
        pp_json=args.pp_json,
        rule_mode=args.rule_mode,
        max_iterations_override=max_iters,
        net_weights_json=args.net_weights_json,
        llm_cli=args.llm_cli,
        shield_nets=parsed_shield_nets if parsed_shield_nets else None,
    )

    prepare_post_placement(db, enable_sensitive_keepout=bool(args.sensitive_keepout))

    router = DetailedRouter(
        db,
        pin_access_mode=pin_mode,
        steiner_k=max(2, int(args.steiner_k)),
        match_mode=args.match_mode,
    )
    summary = router.route_all()
    report = export_routing_artifacts(
        db,
        summary,
        output_dir=args.output_dir,
        check_all_pin_shapes=(pin_mode == "all_shapes"),
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    report = run_pipeline(argv)
    iv = report["independent_geometric_verification"]
    print(
        json.dumps(
            {
                "top_cell": report["top_cell"],
                "rule_mode": report["rule_mode"],
                "multi_pin_nets_routed": f"{report['multi_pin_nets_routed']}/{report['multi_pin_nets_total']}",
                "single_pin_ports_labeled": report["single_pin_ports_labeled"],
                "total_wires": report["total_wires"],
                "total_vias": report["total_vias"],
                "all_connected": iv["all_multi_pin_nets_connected"],
                "zero_shorts": iv["zero_inter_net_shorts"],
                "all_ports_labeled": iv["all_lvs_ports_labeled"],
                "route_gds_bytes": report["files"]["route_gds_bytes"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
