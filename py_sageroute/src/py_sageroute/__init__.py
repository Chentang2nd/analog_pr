"""py_sageroute: Modular Python reproduction of PANDA / SAGERoute & SAGERoute 2.0."""

from .astar_router import DetailedRouter, RoutingRunSummary
from .db import Box, DesignRules, ElectricalConstraints, HierDB, Net, PairTransform, Pin, RouterConfig, TaggedPostShape
from .drc import DrcEngine, DrcViolation
from .exporter import export_routing_artifacts
from .gds_io import GdsCell, GdsLibrary, GdsPolygon, GdsText, audit_gds_file, read_gds, write_gds
from .grid_graph import Grid3D, build_grid_3d
from .hierarchical import FakePinRequest, detect_bus_groups, route_bundled_bus, solve_qp_boundary_fake_pins
from .parasitic_model import GridParasiticField, NetParasitics, extract_layout_parasitics
from .parsers import build_hierdb, parse_elec_json, parse_lef_json, parse_router_config, parse_spice_netlist
from .pin_access import PinAccessPlan, solve_cpsat_pin_access
from .post_place import prepare_post_placement
from .steiner import SteinerTree, build_current_weighted_steiner_tree
from .symmetry import SymmetryAxis, SymmetryPlan, build_symmetry_plan, detect_symmetry_axis
from .verifier import (
    DrcVerificationReport,
    ElectricalMatchingReport,
    GeometricVerificationReport,
    PairMatchingRecord,
    verify_electrical_and_matching,
    verify_gds_drc,
    verify_routed_gds,
)
from .wire_sizing import WireSizingResult, solve_lp_wire_sizing

__all__ = [
    "Box",
    "DesignRules",
    "DetailedRouter",
    "DrcEngine",
    "DrcVerificationReport",
    "DrcViolation",
    "ElectricalConstraints",
    "ElectricalMatchingReport",
    "FakePinRequest",
    "GeometricVerificationReport",
    "GdsCell",
    "GdsLibrary",
    "GdsPolygon",
    "GdsText",
    "Grid3D",
    "GridParasiticField",
    "HierDB",
    "Net",
    "NetParasitics",
    "PairMatchingRecord",
    "PairTransform",
    "Pin",
    "PinAccessPlan",
    "RouterConfig",
    "RoutingRunSummary",
    "SteinerTree",
    "SymmetryAxis",
    "SymmetryPlan",
    "TaggedPostShape",
    "WireSizingResult",
    "audit_gds_file",
    "build_current_weighted_steiner_tree",
    "build_grid_3d",
    "build_hierdb",
    "build_symmetry_plan",
    "detect_bus_groups",
    "detect_symmetry_axis",
    "export_routing_artifacts",
    "extract_layout_parasitics",
    "parse_elec_json",
    "parse_lef_json",
    "parse_router_config",
    "parse_spice_netlist",
    "prepare_post_placement",
    "read_gds",
    "route_bundled_bus",
    "solve_cpsat_pin_access",
    "solve_lp_wire_sizing",
    "solve_qp_boundary_fake_pins",
    "verify_electrical_and_matching",
    "verify_gds_drc",
    "verify_routed_gds",
    "write_gds",
]
