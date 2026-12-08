"""`py_paprika`: Standalone Python reproduction of PANDA's `Paprika` analog placement backend."""

from .analytical_placer import AnalyticalPlacementReport, AnalyticalPlacer
from .chain_builder import ChainPlan, ChainRow, ChainSlot, apply_split_parallel_fingers, generate_candidate_chain_plans
from .cli import main, run_placement_pipeline
from .cluster_macro import (
    DeviceEnvSignature,
    PairTransform,
    build_dummy_template,
    build_generic_n65_active_template,
    compute_all_env_signatures,
    compute_bsim4_net_junction_cap_ff,
    compute_drc_row_step_nm,
    compute_pair_env_distance,
    infer_pair_transform,
    prepare_cluster_pcells,
    strip_private_bulk_tap_template,
)
from .cpsat_placer import CPSATPlacementReport, CPSATPlacer
from .db import (
    Box,
    DummyInstance,
    PCellTemplate,
    PlaceHierDB,
    PlaceInstance,
    PlaceNet,
    PlacePRConfig,
    PlacePin,
    PlacementRules,
    SharedConfig,
    SymmetryGroupSpec,
    compute_net_sensitivity_weights,
    mirror_partner_orientation,
    synthesize_aspect_variants,
    transform_box_panda,
    transform_point_panda,
    transform_polygon_panda,
)
from .exporter import export_llm_net_weights, export_lvs_netlist
from .gds_io import GdsCell, GdsLibrary, GdsPolygon, GdsText, audit_gds_file, read_gds, write_gds
from .hb_tree import ASFNode, HBStarTree, SymmetryIsland
from .parsers import apply_llm_net_weights, build_place_hierdb, validate_placement_pr
from .pdk_rules import (
    UnifiedTechRules,
    ViaRule,
    check_box_min_width,
    check_via_enclosure_in_metals,
    compute_required_metal_spacing,
    extract_via_rules,
    get_front_end_drc_rules,
    get_pdk_metal_spacing_nm,
    parse_unified_tech_rules,
)
from .post_place import PostPlaceSummary, run_post_placement, synthesize_nwells
from .sa_placer import ACTION_NAMES, CompactPlacementReport, CompactSAPlacer, SAPlacementReport, SAPlacer
from .verifier import PlacementVerificationReport, verify_placement_gds

__version__ = "0.1.0"

__all__ = [
    "ACTION_NAMES",
    "ASFNode",
    "AnalyticalPlacementReport",
    "AnalyticalPlacer",
    "Box",
    "CPSATPlacementReport",
    "CPSATPlacer",
    "GdsCell",
    "GdsLibrary",
    "GdsPolygon",
    "GdsText",
    "HBStarTree",
    "PCellTemplate",
    "PlaceHierDB",
    "PlaceInstance",
    "PlaceNet",
    "PlacePRConfig",
    "PlacePin",
    "PlacementRules",
    "PlacementVerificationReport",
    "PostPlaceSummary",
    "SAPlacementReport",
    "SAPlacer",
    "SharedConfig",
    "SymmetryGroupSpec",
    "SymmetryIsland",
    "__version__",
    "audit_gds_file",
    "build_place_hierdb",
    "compute_net_sensitivity_weights",
    "main",
    "mirror_partner_orientation",
    "read_gds",
    "run_placement_pipeline",
    "run_post_placement",
    "synthesize_aspect_variants",
    "synthesize_nwells",
    "transform_box_panda",
    "transform_point_panda",
    "transform_polygon_panda",
    "validate_placement_pr",
    "verify_placement_gds",
    "write_gds",
]

