"""Comprehensive verification suite for `py_paprika` (Paprika placement backend reproduction)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from py_paprika import (
    ACTION_NAMES,
    AnalyticalPlacer,
    Box,
    CPSATPlacer,
    GdsCell,
    GdsLibrary,
    GdsPolygon,
    GdsText,
    HBStarTree,
    PlaceInstance,
    PlaceNet,
    PlacePin,
    SAPlacer,
    SymmetryGroupSpec,
    audit_gds_file,
    build_place_hierdb,
    compute_net_sensitivity_weights,
    main,
    mirror_partner_orientation,
    read_gds,
    run_placement_pipeline,
    run_post_placement,
    synthesize_aspect_variants,
    synthesize_nwells,
    transform_point_panda,
    validate_placement_pr,
    verify_placement_gds,
    write_gds,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
INPUTS_DIR = REPO_ROOT.parent / "inputs"


def _build_n65_db():
    return build_place_hierdb(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=INPUTS_DIR / "topology_clean.sp",
        cell_gds_dir=INPUTS_DIR / "pcells",
        top_cell="double_tail_comparator",
        placepr_json=INPUTS_DIR / "placepr.json",
        multi_sym_json=INPUTS_DIR / "multi_symmetric_group.json",
        symmetry_json=INPUTS_DIR / "symmetry.json",
        sym_net_json=INPUTS_DIR / "symmetric_net.json",
        stdcell_json=INPUTS_DIR / "stdcell.json",
    )


def test_gds_roundtrip_and_panda_mirror_d4_algebra(tmp_path: Path) -> None:
    """Verify binary GDSII round-trip and exact 0-nm D4 reflection symmetry across all 8 orientations."""
    poly = GdsPolygon.from_box(layer=31, datatype=0, xmin=100, ymin=200, xmax=900, ymax=700)
    txt = GdsText(layer=131, texttype=0, position=(500, 450), string="D")
    cell = GdsCell(name="UNIT_MOS", polygons=[poly], texts=[txt])
    lib = GdsLibrary(name="TEST_LIB", cells={"UNIT_MOS": cell})

    gds_path = tmp_path / "unit_mos.gds"
    write_gds(lib, gds_path)

    audit = audit_gds_file(gds_path)
    assert audit["valid_endlib"] is True
    assert audit["boundary_count"] == 1
    assert audit["text_count"] == 1

    loaded = read_gds(gds_path)
    assert "UNIT_MOS" in loaded.cells
    assert loaded.cells["UNIT_MOS"].polygons[0].bbox == (100, 200, 900, 700)
    assert loaded.cells["UNIT_MOS"].texts[0].string == "D"

    # Asymmetric raw bounding box & test point to verify exact D4 reflection identities
    raw_bbox = Box(-130, -95, 1520, 885)  # W=1650, H=980
    sample_pts = [(-130, -95), (0, 0), (315, 240), (1180, 775), (1520, 885)]
    axis_x = 4830
    axis_y = 5200

    for rot_l in (0, 90, 180, 270):
        for mir_l in (0, 1):
            # 1. Vertical symmetry axis `x = axis_x`
            rot_r, mir_r = mirror_partner_orientation(rot_l, mir_l, vertical_axis=True)
            if rot_l == 90:
                assert rot_r == 270 and mir_r == (1 - mir_l)
            w_phys = raw_bbox.height if rot_l in (90, 270) else raw_bbox.width
            x_right = axis_x + 400
            x_left = 2 * axis_x - x_right - w_phys
            y_pair = 2780
            for rx, ry in sample_pts:
                xl, yl = transform_point_panda(rx, ry, raw_bbox, x_left, y_pair, rot_l, mir_l)
                xr, yr = transform_point_panda(rx, ry, raw_bbox, x_right, y_pair, rot_r, mir_r)
                assert xl + xr == 2 * axis_x
                assert yl == yr

            # 2. Horizontal symmetry axis `y = axis_y`
            rot_t, mir_t = mirror_partner_orientation(rot_l, mir_l, vertical_axis=False)
            h_phys = raw_bbox.width if rot_l in (90, 270) else raw_bbox.height
            y_top = axis_y + 350
            y_bot = 2 * axis_y - y_top - h_phys
            x_pair = 1800
            for rx, ry in sample_pts:
                xb, yb = transform_point_panda(rx, ry, raw_bbox, x_pair, y_bot, rot_l, mir_l)
                xt, yt = transform_point_panda(rx, ry, raw_bbox, x_pair, y_top, rot_t, mir_t)
                assert xb == xt
                assert yb + yt == 2 * axis_y


def test_hb_star_tree_and_all_9_sa_actions_including_empty_external_guard(tmp_path: Path) -> None:
    """Verify all 9 native `SAPlace` actions (`0..8`), including safe handling when `external_nodes_index_` is empty."""
    assert set(ACTION_NAMES.keys()) == set(range(9))

    # Case A: All 12 devices grouped -> `external_nodes_index_` is empty; actions 0 & 1 must safely no-op (not crash!)
    db_all_grouped = _build_n65_db()
    hb = HBStarTree(db_all_grouped, channel_spacing_nm=800)
    assert hb.external_nodes_index_ == []

    sa = SAPlacer(db_all_grouped, hb, seed=42, actions=list(range(9)))
    assert sa.apply_action(0) is False  # swap_external safe no-op
    assert sa.apply_action(1) is False  # move_external safe no-op
    for act_id in (2, 3, 4, 6, 7, 8):
        assert sa.apply_action(act_id) is True
        hb.pack()
        for isl in hb.islands:
            assert isl.validate_tree() is True

    rep_sa = sa.run()
    assert rep_sa.best_cost <= rep_sa.initial_cost + 1e-9
    assert rep_sa.total_moves > 0

    # Case B: Leave two NMOS devices (`MT1`, `MT2`) ungrouped as external nodes AND attach synthetic resize variants
    partial_sym = {
        "double_tail_comparator": {
            "group1": {
                "symmetric_gruop": {
                    "M5": "M6",
                    "M3": "M4",
                    "M7": "M8",
                    "M9": "M10",
                    "M1": "M2",
                },
                "normal": [],
            }
        }
    }
    partial_sym_path = tmp_path / "partial_sym.json"
    partial_sym_path.write_text(json.dumps(partial_sym, indent=2), encoding="utf-8")

    db_ext = build_place_hierdb(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=INPUTS_DIR / "topology_clean.sp",
        cell_gds_dir=INPUTS_DIR / "pcells",
        top_cell="double_tail_comparator",
        placepr_json=INPUTS_DIR / "placepr.json",
        multi_sym_json=partial_sym_path,
    )
    # Add a second aspect-ratio variant to M1 & M2 so Action 5 (`resize`) also exercises multi-variant switching
    for iname in ("M1", "M2"):
        inst = db_ext.instances[iname]
        assert inst.template is not None
        alt_tmpl = copy.deepcopy(inst.template)
        inst.variants = [inst.template, alt_tmpl]

    hb_ext = HBStarTree(db_ext, channel_spacing_nm=800)
    assert set(hb_ext.external_nodes_index_) == {"MT1", "MT2"}
    sa_ext = SAPlacer(db_ext, hb_ext, seed=7, actions=list(range(9)))
    assert sa_ext.apply_action(0) is True  # swap_external active!
    assert sa_ext.apply_action(1) is True  # move_external active!
    assert sa_ext.apply_action(5) is True  # resize active!
    hb_ext.pack()
    assert db_ext.compute_core_bbox().area > 0


def test_analytical_placer_gradients_adam_armijo_and_legalizer() -> None:
    """Check analytical LSEWL/Overlap/Symmetry gradients against finite differences and verify Adam + Armijo modes."""
    db = _build_n65_db()
    hb = HBStarTree(db, channel_spacing_nm=800)
    hb.pack()

    ap = AnalyticalPlacer(db, channel_spacing_nm=800)
    rng = np.random.default_rng(123)
    x = np.array([float(inst.x) for inst in ap.insts]) + rng.normal(0.0, 180.0, size=ap.n)
    y = np.array([float(inst.y) for inst in ap.insts]) + rng.normal(0.0, 180.0, size=ap.n)
    axis_x = float(db.symmetry_axis_x) + 35.0
    eps = 1e-3

    # 1. Finite-difference gradient verification for LSEWL, Overlap, and Symmetry
    wl0, gwx, gwy = ap._compute_lsewl_and_grad(x, y, gamma_nm=250.0)
    ov0, gox, goy = ap._compute_overlap_and_grad(x, y)
    sy0, gsx, gsy, gsax = ap._compute_sym_and_grad(x, y, axis_x)
    assert wl0 > 0.0 and ov0 >= 0.0 and sy0 > 0.0

    for idx in (0, 5, ap.n - 1):
        xp = x.copy()
        xm = x.copy()
        xp[idx] += eps
        xm[idx] -= eps
        fd_wx = (ap._compute_lsewl_and_grad(xp, y, 250.0)[0] - ap._compute_lsewl_and_grad(xm, y, 250.0)[0]) / (2 * eps)
        fd_ox = (ap._compute_overlap_and_grad(xp, y)[0] - ap._compute_overlap_and_grad(xm, y)[0]) / (2 * eps)
        fd_sx = (ap._compute_sym_and_grad(xp, y, axis_x)[0] - ap._compute_sym_and_grad(xm, y, axis_x)[0]) / (2 * eps)
        assert abs(gwx[idx] - fd_wx) < 1e-4
        assert abs(gox[idx] - fd_ox) < 1e-2
        assert abs(gsx[idx] - fd_sx) < 1e-3

    fd_ax = (ap._compute_sym_and_grad(x, y, axis_x + eps)[0] - ap._compute_sym_and_grad(x, y, axis_x - eps)[0]) / (
        2 * eps
    )
    assert abs(gsax - fd_ax) < 1e-3

    # 2. Run Adam optimizer + legalizer
    db.place_cfg.maxIters = 45
    db.place_cfg.optimAlg = "Adam"
    rep_adam = ap.run(initialize_spread=True)
    assert rep_adam.iterations_run >= 1
    assert rep_adam.legalized_hpwl_nm > 0

    # 3. Run Armijo backtracking line-search optimizer + legalizer
    db_ls = _build_n65_db()
    db_ls.place_cfg.maxIters = 30
    db_ls.place_cfg.optimAlg = "LineSearch"
    ap_ls = AnalyticalPlacer(db_ls, channel_spacing_nm=800)
    rep_ls = ap_ls.run(initialize_spread=True)
    assert rep_ls.iterations_run >= 1
    assert rep_ls.legalized_hpwl_nm > 0


def test_pr_validation_and_post_placement_synthesis() -> None:
    """Verify `placement_pr_check.py` PMOS grouping rule and post-placement NWELL/Guard-Ring/M6 synthesis."""
    sp_text = (INPUTS_DIR / "topology_clean.sp").read_text(encoding="utf-8")
    sym_good = json.loads((INPUTS_DIR / "multi_symmetric_group.json").read_text(encoding="utf-8"))
    res_good = validate_placement_pr(sym_good, sp_text)
    assert res_good["pass"] is True
    assert res_good["missing_pch"] == []

    # Dropping a PMOS (`M5`) must fail PR check
    sym_bad = copy.deepcopy(sym_good)
    del sym_bad["double_tail_comparator"]["group1"]["symmetric_gruop"]["M5"]
    res_bad = validate_placement_pr(sym_bad, sp_text)
    assert res_bad["pass"] is False
    assert "M5" in res_bad["missing_pch"]

    # Synthesize NWELL + Guard Ring + VDD/VSS M6 stripes
    db = _build_n65_db()
    HBStarTree(db, channel_spacing_nm=800).pack()
    nwells = synthesize_nwells(db)
    assert len(nwells) >= 1
    pp = run_post_placement(db)
    assert pp.guard_ring_contact_count > 50
    assert pp.vdd_stripe_bbox.ymin > pp.guard_ring_outer_bbox.ymax
    assert pp.vss_stripe_bbox.ymax < pp.guard_ring_outer_bbox.ymin


@pytest.mark.parametrize("mode", ["hybrid", "cpsat", "sa", "analytical"])
def test_end_to_end_n65_placement_modes(tmp_path: Path, mode: str) -> None:
    """Run full placement + post-placement + independent GDSII verification across all 3 placement modes."""
    out_dir = tmp_path / f"out_{mode}"
    summary = run_placement_pipeline(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        placepr_json=INPUTS_DIR / "placepr.json",
        netlist=INPUTS_DIR / "topology_clean.sp",
        cell_gds_dir=INPUTS_DIR / "pcells",
        multi_sym_json=INPUTS_DIR / "multi_symmetric_group.json",
        symmetry_json=INPUTS_DIR / "symmetry.json",
        sym_net_json=INPUTS_DIR / "symmetric_net.json",
        stdcell_json=INPUTS_DIR / "stdcell.json",
        top_cell="double_tail_comparator",
        output_dir=out_dir,
        mode=mode,
        channel_spacing_nm=800,
        seed=20,
    )
    ver = summary["verification"]
    assert ver["placed_instances"] == 12
    assert ver["all_instances_on_mfg_grid"] is True
    assert ver["zero_device_overlaps"] is True
    assert ver["all_sym_pairs_mirrored"] is True
    assert ver["max_sym_port_error_nm"] == 0
    assert ver["well_separation_legal"] is True
    assert ver["zero_pin_shorts_or_drc"] is True
    assert ver["gp_gds_audit"]["valid_endlib"] is True
    assert ver["pp_gds_audit"]["valid_endlib"] is True

    for fname in (
        "double_tail_comparator.gp.gds",
        "double_tail_comparator.pp.gds",
        "gp.json",
        "pp.json",
        "db_size_information.json",
        "placement_summary.json",
    ):
        assert (out_dir / fname).is_file()


def test_cli_exit_code_and_closed_loop_full_pr_artifacts(tmp_path: Path) -> None:
    """Verify CLI native flags (`--techfile`, `--paramfile`, `--result`) and closed-loop P&R artifact integrity."""
    cli_out = tmp_path / "cli_native"
    rc = main(
        [
            "--techfile",
            str(INPUTS_DIR / "lef.json"),
            "--paramfile",
            str(INPUTS_DIR / "allconfig.json"),
            "--placepr",
            str(INPUTS_DIR / "placepr.json"),
            "--netlist",
            str(INPUTS_DIR / "topology_clean.sp"),
            "--pcelldir",
            str(INPUTS_DIR / "pcells"),
            "--multi_sym",
            str(INPUTS_DIR / "multi_symmetric_group.json"),
            "--sym",
            str(INPUTS_DIR / "symmetry.json"),
            "--sym_net",
            str(INPUTS_DIR / "symmetric_net.json"),
            "--stdcell",
            str(INPUTS_DIR / "stdcell.json"),
            "--top_cell",
            "double_tail_comparator",
            "--result",
            str(cli_out),
        ]
    )
    assert rc == 0

    # Verify generated N65 placement & full P&R closed-loop artifacts
    place_summary_path = REPO_ROOT / "artifacts" / "n65_placement" / "placement_summary.json"
    route_summary_path = REPO_ROOT / "artifacts" / "n65_full_pr_flow" / "routing_summary.json"
    assert place_summary_path.is_file()
    assert route_summary_path.is_file()

    ps = json.loads(place_summary_path.read_text(encoding="utf-8"))
    rs = json.loads(route_summary_path.read_text(encoding="utf-8"))

    assert ps["verification"]["zero_device_overlaps"] is True
    assert ps["verification"]["all_sym_pairs_mirrored"] is True
    assert ps["verification"]["max_sym_port_error_nm"] == 0
    assert ps["verification"]["well_separation_legal"] is True
    assert ps["verification"]["zero_pin_shorts_or_drc"] is True

    iv = rs["independent_geometric_verification"]
    assert rs["multi_pin_nets_routed"] == rs["multi_pin_nets_total"] == 9
    assert iv["all_multi_pin_nets_connected"] is True
    assert iv["zero_inter_net_shorts"] is True
    assert iv["all_lvs_ports_labeled"] is True
    assert rs["gds_audit"]["route_gds"]["endlib"] is True


def test_net_sensitivity_weights_and_soft_macro_cpsat(tmp_path: Path) -> None:
    """Verify sensitivity weights, CP-SAT exact compactness, and soft-macro variant co-optimization."""
    db = _build_n65_db()
    weights = compute_net_sensitivity_weights(db)
    assert weights["VDD"] == 0.0 and weights["VSS"] == 0.0
    assert weights["voutp"] == weights["voutn"] == 2.5
    assert weights["double_tail_comparator_net1"] == weights["double_tail_comparator_net3"] >= 1.8
    assert weights["clk"] >= 1.4

    # Inject synthesized soft-macro aspect variants on M1/M2 & M5/M6 and solve jointly with CP-SAT
    for iname in ("M1", "M2", "M5", "M6"):
        inst = db.instances[iname]
        assert inst.template is not None
        inst.variants = synthesize_aspect_variants(inst.template, db.rules, scales=((0.8, 1.25), (1.25, 0.8)))

    cp = CPSATPlacer(db, channel_spacing_nm=800)
    rep = cp.run(max_time_sec=4.0, allow_rotation=True, warm_start=False)
    assert rep.status in ("OPTIMAL", "FEASIBLE")
    assert rep.area_um2 < 60.0

    run_post_placement(db)
    from py_paprika.exporter import build_gp_gds_library, build_pp_gds_library

    gp_p = tmp_path / "soft.gp.gds"
    pp_p = tmp_path / "soft.pp.gds"
    write_gds(build_gp_gds_library(db), gp_p)
    write_gds(build_pp_gds_library(db), pp_p)
    ver = verify_placement_gds(db, gp_p, pp_p)
    assert ver.zero_device_overlaps is True
    assert ver.all_sym_pairs_mirrored is True
    assert ver.max_sym_port_error_nm == 0
    assert ver.well_separation_legal is True


def test_analytical_symmetry_projection_and_large_scale_legalization() -> None:
    """Verify 0-nm proximal symmetry projection and fast >40-cell analytical + CP-SAT legalization."""
    db = _build_n65_db()
    db.place_cfg.maxIters = 60
    ap = AnalyticalPlacer(db, channel_spacing_nm=800)
    rep = ap.run(initialize_spread=True)
    assert rep.final_sym_err == pytest.approx(0.0, abs=1e-6)
    assert rep.legalized_area_um2 < 68.0

    # Construct a synthetic 60-cell (>40) symmetric analog array reusing real N65 templates
    base_db = _build_n65_db()
    nch_tmpl = base_db.instances["M1"].template
    pch_tmpl = base_db.instances["M3"].template
    assert nch_tmpl is not None and pch_tmpl is not None

    large_db = _build_n65_db()
    large_db.instances.clear()
    large_db.pins.clear()
    large_db.nets.clear()
    large_db.symmetry_groups.clear()

    pairs = []
    pin_id = 1
    for k in range(30):  # 30 pairs = 60 devices (> 40 threshold)
        is_p = k >= 18
        tmpl = pch_tmpl if is_p else nch_tmpl
        model = "pch" if is_p else "nch"
        lname = f"ML{k}"
        rname = f"MR{k}"
        pairs.append((lname, rname))
        for offset, name in ((0, lname), (1, rname)):
            inst = PlaceInstance(
                idx=2 * k + offset + 1,
                hier_name=f"large_{name}",
                instance_name=name,
                subckt_name="large_top",
                model_name=model,
                ports_by_index=[("D", f"n_{k}_{offset}"), ("G", f"g_{k % 6}"), ("S", "VSS"), ("B", "VSS")],
                template=tmpl,
                variants=[tmpl],
            )
            for ti, (pl, nn) in enumerate(inst.ports_by_index):
                pin = PlacePin(
                    idx=pin_id,
                    name=f"{inst.hier_name}_{ti}",
                    net_name=nn,
                    instance_name=name,
                    port_name=pl,
                    term_index=ti,
                    raw_boxes=list(tmpl.port_shapes_raw.get(pl, [])),
                )
                large_db.pins[pin_id] = pin
                inst.pin_indices.append(pin_id)
                if nn not in large_db.nets:
                    large_db.nets[nn] = PlaceNet(name=nn, is_ground=(nn == "VSS"), is_io=(nn == "VSS"))
                large_db.nets[nn].pin_indices.append(pin_id)
                pin_id += 1
            large_db.instances[name] = inst

    large_db.symmetry_groups.append(SymmetryGroupSpec(group_name="g_large", pairs=pairs, normals=[]))
    compute_net_sensitivity_weights(large_db)
    large_db.place_cfg.maxIters = 50
    ap_large = AnalyticalPlacer(large_db, channel_spacing_nm=800)
    rep_large = ap_large.run(initialize_spread=True)
    assert rep_large.final_sym_err == pytest.approx(0.0, abs=1e-6)
    assert rep_large.legalized_area_um2 > 0.0

    # Verify 0 overlaps and 0 nm symmetry across all 30 pairs
    insts = large_db.ordered_instances()
    for i in range(len(insts)):
        for j in range(i + 1, len(insts)):
            assert insts[i].bbox.overlap_area(insts[j].bbox) == 0
    two_ax = 2 * large_db.symmetry_axis_x
    for lname, rname in pairs:
        lb = large_db.instances[lname].bbox
        rb = large_db.instances[rname].bbox
        assert lb.xmin + rb.xmax == two_ax
        assert lb.ymin == rb.ymin
