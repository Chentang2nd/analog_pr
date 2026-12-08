"""Comprehensive tests for py_sageroute v2: Phase 0 fixes, parasitic model, 4-col & shield routing,
generalized PairTransform (including pure translation), RCSP, and tagged_post_metals contract."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from py_sageroute import (
    Box,
    DetailedRouter,
    GdsCell,
    GdsLibrary,
    GdsPolygon,
    GdsText,
    GridParasiticField,
    PairTransform,
    build_grid_3d,
    build_hierdb,
    build_symmetry_plan,
    export_routing_artifacts,
    parse_lef_json,
    prepare_post_placement,
    verify_electrical_and_matching,
    verify_gds_drc,
    verify_routed_gds,
    write_gds,
)
from py_sageroute.cli import run_pipeline
from py_sageroute.ds_helpers import make_segment_box

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUTS_DIR = PROJECT_ROOT.parent / "inputs"
PAP_DIR = PROJECT_ROOT.parent / "py_paprika" / "artifacts" / "n65_placement"


def test_phase0_lef_sp_rules_and_datatypes() -> None:
    rules_pdk = parse_lef_json(INPUTS_DIR / "lef.json", rule_mode="pdk-accurate")
    rules_compat = parse_lef_json(INPUTS_DIR / "lef.json", rule_mode="panda-compat")

    # sp_rules faithfully parsed (key-insensitive)
    assert rules_pdk.spacing_nm["M6"]["M6"] == 400
    assert rules_pdk.spacing_nm["NW"]["NW"] == 470
    assert rules_pdk.spacing_nm["OD"]["OD"] == 140
    assert rules_pdk.spacing_nm["PO"]["PO"] == 180
    assert rules_pdk.spacing_nm["CO"]["CO"] == 150
    assert rules_pdk.spacing_nm["VIA5"]["VIA5"] == 560
    assert rules_pdk.spacing_nm["M1"]["M1"] == 1500

    # Normalized PDK spacing in pdk-accurate vs synthetic 1500 nm preserved in panda-compat
    assert rules_pdk.metal_spacing("M1", 1500) == 90
    assert rules_pdk.metal_spacing("M2", 1500) == 100
    assert rules_pdk.metal_spacing("M5", 1500) == 100
    assert rules_pdk.metal_spacing("M6", 1500) == 400
    assert rules_compat.metal_spacing("M1", 1500) == 1500
    assert rules_compat.metal_spacing("M2", 1500) == 1500

    # VIA5 & M6 datatypes + lowercase model keys
    assert rules_pdk.via_rules["VIA5"].cut_w == 360
    assert rules_pdk.via_rules["VIA5"].cut_spacing == 560
    assert rules_pdk.via_rules["VIA5"].datatype == 40
    assert rules_pdk.metal_datatype("M6") == 40
    assert rules_compat.via_rules["VIA5"].datatype == 0
    assert rules_compat.metal_datatype("M6") == 0
    assert rules_pdk.pmos_models == ["pch"]
    assert rules_pdk.nmos_models == ["nch"]
    assert rules_pdk.nw_od_nm == 160


def test_phase0_astar_heuristic_admissibility() -> None:
    """Verify _heuristic <= actual optimal Dijkstra path cost across random obstacle grids."""
    db = build_hierdb(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=INPUTS_DIR / "topology_clean.sp",
        cell_gds_dir=INPUTS_DIR / "pcells",
        top_cell="double_tail_comparator",
        sym_group_json=INPUTS_DIR / "multi_symmetric_group.json",
        sym_net_json=INPUTS_DIR / "symmetric_net.json",
        symmetry_json=INPUTS_DIR / "symmetry.json",
        pp_gds=PAP_DIR / "double_tail_comparator.pp.gds",
        gp_gds=PAP_DIR / "double_tail_comparator.gp.gds",
        placement_json=PAP_DIR / "db_size_information.json",
        rule_mode="pdk-accurate",
    )
    prepare_post_placement(db)
    router = DetailedRouter(db, match_mode="electrical-coupled")

    # Inject random static M2/M3 obstacles to exercise detour paths
    rng = random.Random(42)
    for k in range(18):
        ox = rng.randrange(1400, 6800, 400)
        oy = rng.randrange(1400, 8200, 400)
        layer = "M2" if (k % 2 == 0) else "M3"
        router.drc.metal_indices[layer].insert("__OBS__", Box(ox, oy, ox + 160, oy + 160), is_static=True)

    # Check admissibility & optimality against exact Dijkstra (h=0) on multi-layer node sets
    iz_m2 = router.grid.layer_to_iz["M2"]
    iz_m3 = router.grid.layer_to_iz["M3"]

    def _path_cost(net_name: str, moves) -> float:
        total = 0.0
        prev_dir = 0
        for (ux, uy, uz), (vx, vy, vz) in moves:
            x0, y0 = router.grid.xs[ux], router.grid.ys[uy]
            x1, y1 = router.grid.xs[vx], router.grid.ys[vy]
            if uz == vz:
                lname = router.grid.layers[uz]
                ndir = (1 if vx > ux else 2) if vx != ux else (3 if vy > uy else 4)
                w_nm = router._layer_wire_width(net_name, uz, 100)
                sbox = make_segment_box(x0, y0, x1, y1, w_nm)
                dist = abs(x1 - x0) + abs(y1 - y0)
                dir_c = router.config.cost_h if ndir in (1, 2) else router.config.cost_v
                pref = router.grid.preferred_dir.get(uz, "H")
                mult = 3.5 if lname == "M1" else (1.15 if ((pref == "H" and ndir in (3, 4)) or (pref == "V" and ndir in (1, 2))) else 1.0)
                total += router.parasitic_field.evaluate_planar_step(
                    net_name=net_name, layer_name=lname, seg_box=sbox, length_nm=dist, width_nm=w_nm, dir_cost=dir_c, layer_mult=mult
                ).total_cost
                if (prev_dir in (1, 2) and ndir in (3, 4)) or (prev_dir in (3, 4) and ndir in (1, 2)):
                    total += router.config.cost_bend
                prev_dir = ndir
            else:
                vname = f"VIA{min(uz, vz) + 1}"
                base_v = router.config.cost_via
                if vname == "VIA1" and (net_name, x0, y0) in router.pin_access_plan.preferred_via_by_coord:
                    base_v = max(100.0, base_v - 120.0)
                total += router.parasitic_field.evaluate_via_step(vname, base_v).total_cost
                prev_dir = 5 if vz > uz else 6
        return total

    tested = 0
    for trial in range(40):
        if tested >= 12:
            break
        sx_pick = rng.randrange(1800, 4400, 200)
        sy_pick = rng.randrange(2000, 5600, 200)
        tx1_pick = sx_pick + rng.choice([-1200, -800, 800, 1200])
        ty1_pick = sy_pick + rng.choice([-1200, -800, 800, 1200])
        tx2_pick = sx_pick + rng.choice([-1000, -600, 600, 1000])
        ty2_pick = sy_pick + rng.choice([-1000, -600, 600, 1000])
        six = router.grid.nearest_ix(sx_pick)
        siy = router.grid.nearest_iy(sy_pick)
        tix1 = router.grid.nearest_ix(tx1_pick)
        tiy1 = router.grid.nearest_iy(ty1_pick)
        tix2 = router.grid.nearest_ix(tx2_pick)
        tiy2 = router.grid.nearest_iy(ty2_pick)
        sx_nm, sy_nm = router.grid.xs[six], router.grid.ys[siy]
        tx1_nm, ty1_nm = router.grid.xs[tix1], router.grid.ys[tiy1]
        tx2_nm, ty2_nm = router.grid.xs[tix2], router.grid.ys[tiy2]
        if not router.drc.check_metal_box("double_tail_comparator_net0", "M2", Box(sx_nm - 50, sy_nm - 50, sx_nm + 50, sy_nm + 50))[0]:
            continue
        ok_t1 = router.drc.check_metal_box("double_tail_comparator_net0", "M2", Box(tx1_nm - 50, ty1_nm - 50, tx1_nm + 50, ty1_nm + 50))[0]
        ok_t2 = router.drc.check_metal_box("double_tail_comparator_net0", "M3", Box(tx2_nm - 50, ty2_nm - 50, tx2_nm + 50, ty2_nm + 50))[0]
        if not (ok_t1 and ok_t2):
            continue
        t_nodes = {(tix1, tiy1, iz_m2), (tix2, tiy2, iz_m3)}
        src_nodes = {(six, siy, iz_m2)}
        moves_astar, _, _ = router._search_two_subset_astar(
            net_name="double_tail_comparator_net0",
            source_nodes=src_nodes,
            target_nodes=t_nodes,
            base_width_nm=100,
            max_expansions=15000,
        )
        orig_h = router._heuristic
        try:
            router._heuristic = lambda *args, **kwargs: 0.0  # type: ignore[assignment]
            moves_dijk, _, _ = router._search_two_subset_astar(
                net_name="double_tail_comparator_net0",
                source_nodes=src_nodes,
                target_nodes=t_nodes,
                base_width_nm=100,
                max_expansions=20000,
            )
        finally:
            router._heuristic = orig_h  # type: ignore[method-assign]

        if moves_astar is not None and moves_dijk is not None:
            tested += 1
            tbboxes = router._target_node_bboxes(t_nodes)
            h_val = router._heuristic(six, siy, iz_m2, tbboxes)
            c_astar = _path_cost("double_tail_comparator_net0", moves_astar)
            c_dijk = _path_cost("double_tail_comparator_net0", moves_dijk)
            assert h_val <= c_dijk + 1e-6
            assert c_astar <= c_dijk + 1e-3
    assert tested >= 10


def test_phase0_sensitive_keepout_allows_own_pair_blocks_aggressor() -> None:
    db = build_hierdb(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=INPUTS_DIR / "topology_clean.sp",
        cell_gds_dir=INPUTS_DIR / "pcells",
        top_cell="double_tail_comparator",
        sym_group_json=INPUTS_DIR / "multi_symmetric_group.json",
        sym_net_json=INPUTS_DIR / "symmetric_net.json",
        symmetry_json=INPUTS_DIR / "symmetry.json",
        pp_gds=PAP_DIR / "double_tail_comparator.pp.gds",
        gp_gds=PAP_DIR / "double_tail_comparator.gp.gds",
        placement_json=PAP_DIR / "db_size_information.json",
        rule_mode="pdk-accurate",
    )
    prepare_post_placement(db, enable_sensitive_keepout=True)
    router = DetailedRouter(db, match_mode="electrical-coupled")

    iz_m2 = router.grid.layer_to_iz["M2"]
    m1_bb = db.instances["M1"].physical_bbox()
    cx, cy = m1_bb.center
    # Own net (`vinp`) & differential internal net (`net3` / partner `net1`) are allowed over M1
    assert router._is_in_sensitive_keepout(cx - 100, cy, cx + 100, cy, iz_m2, net_name="vinp") is False
    assert (
        router._is_in_sensitive_keepout(
            cx - 100,
            cy,
            cx + 100,
            cy,
            iz_m2,
            net_name="double_tail_comparator_net3",
            partner_net="double_tail_comparator_net1",
        )
        is False
    )
    # Unrelated aggressor clock (`clk`) is blocked from crossing over M1 active differential core on M2/M3
    assert router._is_in_sensitive_keepout(cx - 100, cy, cx + 100, cy, iz_m2, net_name="clk") is True


def test_phase2_parasitic_model_nonnegative_miller_and_exemption() -> None:
    db = build_hierdb(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=INPUTS_DIR / "topology_clean.sp",
        cell_gds_dir=INPUTS_DIR / "pcells",
        top_cell="double_tail_comparator",
        sym_group_json=INPUTS_DIR / "multi_symmetric_group.json",
        sym_net_json=INPUTS_DIR / "symmetric_net.json",
        symmetry_json=INPUTS_DIR / "symmetry.json",
        pp_gds=PAP_DIR / "double_tail_comparator.pp.gds",
        gp_gds=PAP_DIR / "double_tail_comparator.gp.gds",
        placement_json=PAP_DIR / "db_size_information.json",
        rule_mode="pdk-accurate",
    )
    prepare_post_placement(db)
    pf = GridParasiticField(db)

    # Anti-phase Miller coefficient = 2.0 vs VSS = 1.0
    assert pf.miller_factor("voutp", "voutn") == 2.0
    assert pf.miller_factor("voutp", "VSS") == 1.0

    # No-double-decay monotonic Sakurai sidewall cap
    c_near = pf.sidewall_cap_per_um("M2", 100.0)
    c_mid = pf.sidewall_cap_per_um("M2", 250.0)
    c_far = pf.sidewall_cap_per_um("M2", 500.0)
    assert c_near > c_mid > c_far > 0.0

    # Strictly non-negative step cost & NO default VSS shield discount
    seg = Box(2000, 3000, 3000, 3100)
    bd_unshielded = pf.evaluate_planar_step(
        net_name="voutp", layer_name="M2", seg_box=seg, length_nm=1000, width_nm=100, dir_cost=1.0
    )
    assert bd_unshielded.total_cost >= pf.min_planar_cost_per_nm("voutp") * 1000.0 - 1e-6

    # Default mode (forced_shield_nets=empty): parallel VSS increases c_couple_ff and strictly INCREASES total_cost
    pf.commit_wire("VSS", "M2", Box(2000, 3250, 3000, 3350))
    bd_near_vss = pf.evaluate_planar_step(
        net_name="voutp", layer_name="M2", seg_box=seg, length_nm=1000, width_nm=100, dir_cost=1.0
    )
    assert bd_near_vss.total_cost >= pf.min_planar_cost_per_nm("voutp") * 1000.0 - 1e-6
    assert bd_near_vss.c_couple_ff > 0.0
    assert bd_near_vss.shield_coverage > 0.9
    assert bd_near_vss.total_cost > bd_unshielded.total_cost

    # Explicit forced_shield_nets={"voutp"} enables unshielded exposure penalty reduction when VSS shield is present
    pf_forced = GridParasiticField(db, forced_shield_nets={"voutp"})
    bd_forced_unshielded = pf_forced.evaluate_planar_step(
        net_name="voutp", layer_name="M2", seg_box=seg, length_nm=1000, width_nm=100, dir_cost=1.0
    )
    pf_forced.commit_wire("VSS", "M2", Box(2000, 3300, 3000, 3400))
    bd_forced_shielded = pf_forced.evaluate_planar_step(
        net_name="voutp", layer_name="M2", seg_box=seg, length_nm=1000, width_nm=100, dir_cost=1.0
    )
    assert bd_forced_shielded.shield_coverage > 0.9
    assert bd_forced_shielded.total_cost < bd_forced_unshielded.total_cost

    # Aggressor 350 nm pin-access exemption vs channel coupling (<= 600 nm)
    clk_pin_box = db.net_pins("clk")[0].shapes[0].box
    pf.commit_wire("clk", "M2", Box(1000, 1000, 2000, 1100))
    # Far from clk device pin (channel wire at y=1250): full aggressor coupling
    bd_chan = pf.evaluate_planar_step(
        net_name="voutp", layer_name="M2", seg_box=Box(1000, 1250, 2000, 1350), length_nm=1000, width_nm=100, dir_cost=1.0
    )
    assert bd_chan.k_agg_ff > 0.0
    # Right inside clk device pin's 350 nm exemption window
    pf.commit_wire("clk", "M2", clk_pin_box)
    bd_near_pin = pf.evaluate_planar_step(
        net_name="voutp",
        layer_name="M2",
        seg_box=Box(clk_pin_box.xmin, clk_pin_box.ymax + 120, clk_pin_box.xmax, clk_pin_box.ymax + 220),
        length_nm=max(100, clk_pin_box.width),
        width_nm=100,
        dir_cost=1.0,
    )
    assert bd_near_pin.k_agg_ff == 0.0


def test_phase2_four_column_cross_coupled_and_matching(tmp_path: Path) -> None:
    out_dir = tmp_path / "v2_e2e"
    report = run_pipeline(
        [
            "--tech_json",
            str(INPUTS_DIR / "lef.json"),
            "--config_json",
            str(INPUTS_DIR / "allconfig.json"),
            "--netlist",
            str(INPUTS_DIR / "topology_clean.sp"),
            "--cell_gds_dir",
            str(INPUTS_DIR / "pcells"),
            "--sym_group_json",
            str(INPUTS_DIR / "multi_symmetric_group.json"),
            "--sym_net_json",
            str(INPUTS_DIR / "symmetric_net.json"),
            "--symmetry_json",
            str(INPUTS_DIR / "symmetry.json"),
            "--stdcell_json",
            str(INPUTS_DIR / "stdcell.json"),
            "--pp_gds",
            str(PAP_DIR / "double_tail_comparator.pp.gds"),
            "--gp_gds",
            str(PAP_DIR / "double_tail_comparator.gp.gds"),
            "--placement_json",
            str(PAP_DIR / "db_size_information.json"),
            "--top_cell",
            "double_tail_comparator",
            "--rule-mode",
            "pdk-accurate",
            "--match-mode",
            "electrical-coupled",
            "--sensitive-keepout",
            "--output_dir",
            str(out_dir),
        ]
    )

    assert report["multi_pin_nets_routed"] == report["multi_pin_nets_total"] == 9
    iv = report["independent_geometric_verification"]
    assert iv["all_multi_pin_nets_connected"] is True
    assert iv["zero_inter_net_shorts"] is True
    assert iv["all_lvs_ports_labeled"] is True

    drc_v = report["drc_verification"]
    assert drc_v["drc_clean"] is True
    assert drc_v["violation_count"] == 0

    em = report["electrical_and_matching_verification"]
    assert em["all_pairs_matched"] is True
    for pm in em["pair_matching"]:
        assert pm["delta_c_ff"] <= 0.10
        assert pm["delta_r_ohm"] <= 5.0
        assert pm["delta_k_clk_ff"] <= 0.05
        assert all(d == 0 for d in pm["via_diff_by_layer"].values())
        assert pm["passed"] is True

    # voutp / voutn 10-terminal cross-coupled pair has identical via count, high symmetry, and exported LLM weights
    recs = report["net_records"]
    assert recs["voutp"]["via_count"] == recs["voutn"]["via_count"]
    assert recs["voutp"]["symmetry_ratio"] >= 0.80
    assert recs["voutp"]["weight_c"] > recs["double_tail_comparator_net0"]["weight_c"]
    assert recs["clk"]["is_aggressor"] is True


def _make_simple_nmos_pcell(out_path: Path) -> None:
    """Create a minimal DRC-clean 4-pin NMOS PCell GDS with separate D, G, S, B M1 pads."""
    cell = GdsCell(
        name="STAGE_N",
        polygons=[
            GdsPolygon.from_box(6, 0, 0, 0, 600, 300),  # OD
            GdsPolygon.from_box(17, 0, 250, -100, 350, 460),  # PO
            GdsPolygon.from_box(31, 0, 420, 0, 520, 260),  # D
            GdsPolygon.from_box(31, 0, 200, 380, 420, 470),  # G
            GdsPolygon.from_box(31, 0, 40, 0, 140, 260),  # S
            GdsPolygon.from_box(31, 0, -240, 0, -140, 260),  # B
        ],
        texts=[
            GdsText(layer=131, texttype=0, position=(470, 130), string="D"),
            GdsText(layer=131, texttype=0, position=(310, 425), string="G"),
            GdsText(layer=131, texttype=0, position=(90, 130), string="S"),
            GdsText(layer=131, texttype=0, position=(-190, 130), string="B"),
        ],
    )
    write_gds(GdsLibrary(name="PCELL_LIB", cells={"STAGE_N": cell}), out_path)


def test_phase2_pure_translation_pair_transform_routing(tmp_path: Path) -> None:
    """Verify pure translation (`dx=3600, dy=0`, no mirror axis) symmetry + effective_cell_gds_dir."""
    eff_pcells = tmp_path / "cluster_pcells"
    fallback_pcells = tmp_path / "fallback_pcells"
    eff_pcells.mkdir()
    fallback_pcells.mkdir()

    for inst in ("M1", "M2", "M3", "M4"):
        _make_simple_nmos_pcell(eff_pcells / f"trans_amp__{inst}.gds")

    sp_path = tmp_path / "trans_amp.sp"
    sp_path.write_text(
        "\n".join(
            [
                ".subckt trans_amp VDD VSS in_a in_b out_a out_b",
                "M1 mid_a in_a VSS VSS nch l=65n w=200n nf=1 m=1",
                "M2 mid_b in_b VSS VSS nch l=65n w=200n nf=1 m=1",
                "M3 out_a mid_a VSS VSS nch l=65n w=200n nf=1 m=1",
                "M4 out_b mid_b VSS VSS nch l=65n w=200n nf=1 m=1",
                ".ends trans_amp",
            ]
        ),
        encoding="utf-8",
    )

    sym_grp_path = tmp_path / "sym_group.json"
    sym_grp_path.write_text(
        json.dumps({"trans_amp": {"group1": {"symmetric_group": {"M1": "M2", "M3": "M4"}, "normal": []}}}),
        encoding="utf-8",
    )
    sym_net_path = tmp_path / "sym_net.json"
    sym_net_path.write_text(json.dumps({"symmetry_nets": [["mid_a", "mid_b"]]}), encoding="utf-8")

    dx = 3600
    place_path = tmp_path / "db_size_information.json"
    place_path.write_text(
        json.dumps(
            {
                "top_cell": "trans_amp",
                "cluster_mode": "parametric",
                "effective_cell_gds_dir": str(eff_pcells),
                "pair_transforms": [
                    {"inst_a": "M1", "inst_b": "M2", "kind": "translation", "axis_x_2": 0, "axis_y_2": 0, "dx": dx, "dy": 0},
                    {"inst_a": "M3", "inst_b": "M4", "kind": "translation", "axis_x_2": 0, "axis_y_2": 0, "dx": dx, "dy": 0},
                ],
                "trans_amp": {
                    "M1": {"x": 1000, "y": 1000, "rotate_time": 0, "mirror_flag": 0},
                    "M2": {"x": 1000 + dx, "y": 1000, "rotate_time": 0, "mirror_flag": 0},
                    "M3": {"x": 1000, "y": 2400, "rotate_time": 0, "mirror_flag": 0},
                    "M4": {"x": 1000 + dx, "y": 2400, "rotate_time": 0, "mirror_flag": 0},
                },
            }
        ),
        encoding="utf-8",
    )

    db = build_hierdb(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=sp_path,
        cell_gds_dir=fallback_pcells,
        top_cell="trans_amp",
        sym_group_json=sym_grp_path,
        sym_net_json=sym_net_path,
        placement_json=place_path,
        rule_mode="pdk-accurate",
        llm_cli="off",
    )
    assert db.cluster_mode == "parametric"
    assert db.instances["M1"].template is not None

    prepare_post_placement(db)
    sym_plan = build_symmetry_plan(db)
    assert sym_plan.axis is None
    assert len(sym_plan.pair_transforms) >= 1
    assert sym_plan.pair_transforms[0].kind == "translation"
    assert sym_plan.pair_transforms[0].dx == dx

    router = DetailedRouter(db, match_mode="electrical-coupled")
    summary = router.route_all()
    assert summary.multi_pin_nets_routed == summary.multi_pin_nets_total
    assert summary.net_records["trans_amp_mid_a"].symmetry_ratio >= 0.99
    assert summary.net_records["trans_amp_mid_b"].symmetry_ratio >= 0.99

    out_dir = tmp_path / "trans_out"
    report = export_routing_artifacts(db, summary, out_dir)
    assert report["independent_geometric_verification"]["all_multi_pin_nets_connected"] is True
    assert report["independent_geometric_verification"]["zero_inter_net_shorts"] is True
    assert report["drc_verification"]["drc_clean"] is True
    em = report["electrical_and_matching_verification"]
    assert em["all_pairs_matched"] is True
    assert em["pair_matching"][0]["delta_c_ff"] <= 0.08
    assert em["pair_matching"][0]["delta_r_ohm"] == 0.0


def test_tagged_post_metals_no_vdd_vss_short(tmp_path: Path) -> None:
    """Verify `tagged_post_metals` binds VDD N+ Well Pickup & PMOS Dummy to VDD (never blindly to VSS)."""
    pcells = tmp_path / "pcells"
    pcells.mkdir()
    for inst in ("MN1", "MP1"):
        _make_simple_nmos_pcell(pcells / f"inv__{inst}.gds")

    sp_path = tmp_path / "inv.sp"
    sp_path.write_text(
        "\n".join(
            [
                ".subckt inv VDD VSS in out",
                "MN1 out in VSS VSS nch l=65n w=200n nf=1 m=1",
                "MP1 out in VDD VDD pch l=65n w=200n nf=1 m=1",
                ".ends inv",
            ]
        ),
        encoding="utf-8",
    )

    place_path = tmp_path / "db_size_information.json"
    place_path.write_text(
        json.dumps(
            {
                "top_cell": "inv",
                "cluster_mode": "parametric",
                "inv": {
                    "MN1": {"x": 1000, "y": 1000, "rotate_time": 0, "mirror_flag": 0},
                    "MP1": {"x": 1000, "y": 3000, "rotate_time": 0, "mirror_flag": 0},
                },
            }
        ),
        encoding="utf-8",
    )

    # Tagged post metals: VDD N+ Well Pickup & PMOS Dummy inside NW, VSS Guard Ring outside NW,
    # PLUS an untagged dummy M1 inside NW that must NOT be blindly bound to VSS.
    nw_box = [600, 2700, 2500, 4400]
    vdd_pickup = [800, 3900, 1200, 4050]
    pmos_dummy = [1960, 3200, 2080, 3460]
    untagged_nw_m1 = [2180, 3900, 2340, 4050]
    vss_gr_bot = [200, 200, 2800, 400]
    vss_gr_top = [200, 4800, 2800, 5000]
    vss_gr_left = [200, 200, 400, 5000]
    vss_gr_right = [2600, 200, 2800, 5000]
    vdd_stripe = [200, 5600, 2800, 7400]
    vss_stripe = [200, -1800, 2800, 0]

    pp_json_path = tmp_path / "pp.json"
    pp_json_path.write_text(
        json.dumps(
            {
                "top_cell": "inv",
                "nwell_boxes_nm": [nw_box],
                "tagged_post_metals": [
                    {"net": "VDD", "layer": "M1", "gds_layer": 31, "datatype": 0, "bbox": vdd_pickup, "role": "nwell_pickup"},
                    {"net": "VDD", "layer": "M1", "gds_layer": 31, "datatype": 0, "bbox": pmos_dummy, "role": "pmos_dummy"},
                    {"net": "VSS", "layer": "M1", "gds_layer": 31, "datatype": 0, "bbox": vss_gr_bot, "role": "guard_ring"},
                    {"net": "VSS", "layer": "M1", "gds_layer": 31, "datatype": 0, "bbox": vss_gr_top, "role": "guard_ring"},
                    {"net": "VSS", "layer": "M1", "gds_layer": 31, "datatype": 0, "bbox": vss_gr_left, "role": "guard_ring"},
                    {"net": "VSS", "layer": "M1", "gds_layer": 31, "datatype": 0, "bbox": vss_gr_right, "role": "guard_ring"},
                    {"net": "VDD", "layer": "M6", "gds_layer": 36, "datatype": 40, "bbox": vdd_stripe, "role": "power_stripe"},
                    {"net": "VSS", "layer": "M6", "gds_layer": 36, "datatype": 40, "bbox": vss_stripe, "role": "power_stripe"},
                ],
                "tagged_post_vias": [],
            }
        ),
        encoding="utf-8",
    )

    db = build_hierdb(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=sp_path,
        cell_gds_dir=pcells,
        top_cell="inv",
        placement_json=place_path,
        pp_json=pp_json_path,
        rule_mode="pdk-accurate",
        llm_cli="off",
    )
    # Inject untagged NW-interior M1 + NW polygon directly into post_place_polygons to test protective NW guard
    db.post_place_polygons.append(GdsPolygon.from_box(3, 0, *nw_box))
    db.post_place_polygons.append(GdsPolygon.from_box(31, 0, *untagged_nw_m1))

    prepare_post_placement(db)

    vss_boxes = [sh.box for p in db.net_pins("VSS") for sh in p.shapes]
    vdd_boxes = [sh.box for p in db.net_pins("VDD") for sh in p.shapes]
    assert Box(*vdd_pickup) in vdd_boxes
    assert Box(*pmos_dummy) in vdd_boxes
    assert Box(*vdd_pickup) not in vss_boxes
    assert Box(*pmos_dummy) not in vss_boxes
    assert Box(*untagged_nw_m1) not in vss_boxes

    router = DetailedRouter(db, match_mode="electrical-coupled")
    summary = router.route_all()
    assert summary.multi_pin_nets_routed == summary.multi_pin_nets_total

    out_dir = tmp_path / "inv_out"
    report = export_routing_artifacts(db, summary, out_dir)
    iv = report["independent_geometric_verification"]
    assert iv["all_multi_pin_nets_connected"] is True
    assert iv["zero_inter_net_shorts"] is True
    assert iv["shorted_net_pairs"] == []
    assert report["drc_verification"]["drc_clean"] is True


def test_unified_pdk_rules_min_width_and_via5_enclosure_drc(tmp_path: Path) -> None:
    """Verify unified VIA1..VIA5 rules and min_width / VIA5 80nm 4-way enclosure DRC interception."""
    from py_sageroute.drc import DrcEngine
    from py_sageroute.parsers import parse_router_config

    rules = parse_lef_json(INPUTS_DIR / "lef.json", rule_mode="pdk-accurate")
    for vname in ("VIA1", "VIA2", "VIA3", "VIA4"):
        assert rules.via_rules[vname].cut_w == 100
        assert rules.via_rules[vname].cut_spacing == 140
    assert rules.via_rules["VIA5"].cut_w == 360
    assert rules.via_rules["VIA5"].cut_spacing == 560
    assert rules.via_rules["VIA5"].datatype == 40
    assert rules.via_rules["VIA5"].enc_lower_x == 80
    assert rules.via_rules["VIA5"].enc_upper_y == 80

    cfg = parse_router_config(INPUTS_DIR / "allconfig.json")
    drc = DrcEngine(rules, cfg)

    # DrcEngine.check_metal_box must intercept min_width violations
    ok_m1, _, viol_m1 = drc.check_metal_box("SIG", "M1", Box(0, 0, 50, 500))
    assert ok_m1 is False
    assert any(v.rule_type == "min_width" for v in viol_m1)

    ok_m6, _, viol_m6 = drc.check_metal_box("VDD", "M6", Box(0, 0, 200, 1000))
    assert ok_m6 is False
    assert any(v.rule_type == "min_width" for v in viol_m6)

    # Build a synthetic GDS violating M6 min_width (300 < 400) AND VIA5 80nm enclosure (40nm on M5 & M6)
    pcells = tmp_path / "pcells"
    pcells.mkdir()
    _make_simple_nmos_pcell(pcells / "drc_test__M1.gds")
    sp_path = tmp_path / "drc_test.sp"
    sp_path.write_text(".subckt drc_test VDD VSS in out\nM1 out in VSS VSS nch l=65n w=200n nf=1 m=1\n.ends drc_test\n", encoding="utf-8")
    place_path = tmp_path / "db_size_information.json"
    place_path.write_text(
        json.dumps({"top_cell": "drc_test", "drc_test": {"M1": {"x": 1000, "y": 1000, "rotate_time": 0, "mirror_flag": 0}}}),
        encoding="utf-8",
    )
    db = build_hierdb(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=sp_path,
        cell_gds_dir=pcells,
        top_cell="drc_test",
        placement_json=place_path,
        rule_mode="pdk-accurate",
        llm_cli="off",
    )

    bad_gds = tmp_path / "bad_via5.gds"
    polys = list(db.base_polygons) + [
        GdsPolygon.from_box(35, 0, 2000, 2000, 2440, 2440),  # M5: only 40nm around VIA5
        GdsPolygon.from_box(55, 40, 2040, 2040, 2400, 2400),  # VIA5: 360x360
        GdsPolygon.from_box(36, 40, 2000, 2000, 2440, 2440),  # M6: only 40nm around VIA5
        GdsPolygon.from_box(36, 40, 4000, 2000, 4300, 3000),  # M6: width 300nm < 400nm
    ]
    write_gds(GdsLibrary(name="BAD_LIB", cells={"drc_test": GdsCell(name="drc_test", polygons=polys)}), bad_gds)

    rep = verify_gds_drc(bad_gds, db)
    assert rep.drc_clean is False
    rule_types = {v["rule"] for v in rep.violations}
    assert "via_enclosure" in rule_types
    assert "min_width" in rule_types


def test_llm_net_weights_order_bidirectional_aggressor_and_admissible_h(tmp_path: Path) -> None:
    """Verify (w_c, w_r, is_aggressor) routing order, bidirectional aggressor detour, and h(n) <= Dijkstra."""
    pcells = tmp_path / "pcells"
    pcells.mkdir()
    for inst in ("M1", "M2", "M3", "M4"):
        _make_simple_nmos_pcell(pcells / f"wt_test__M{inst[1:]}.gds")

    sp_path = tmp_path / "wt_test.sp"
    sp_path.write_text(
        "\n".join(
            [
                ".subckt wt_test VDD VSS n_low n_high clk",
                "M1 n_low n_low VSS VSS nch l=65n w=200n nf=1 m=1",
                "M2 n_low clk VSS VSS nch l=65n w=200n nf=1 m=1",
                "M3 n_high n_high VDD VDD nch l=65n w=200n nf=1 m=1",
                "M4 n_high clk VDD VDD nch l=65n w=200n nf=1 m=1",
                ".ends wt_test",
            ]
        ),
        encoding="utf-8",
    )

    weights_path = tmp_path / "net_weights.json"
    weights_path.write_text(
        json.dumps(
            {
                "meta": {"top_cell": "wt_test"},
                "nets": {
                    "VDD": {"net_name": "VDD", "w_c": 0.0, "w_r": 0.0, "is_aggressor": False, "role": "power"},
                    "VSS": {"net_name": "VSS", "w_c": 0.0, "w_r": 0.0, "is_aggressor": False, "role": "ground"},
                    "n_high": {"net_name": "n_high", "w_c": 9.8, "w_r": 8.5, "is_aggressor": False, "role": "regen"},
                    "n_low": {"net_name": "n_low", "w_c": 1.0, "w_r": 1.0, "is_aggressor": False, "role": "bias"},
                    "clk": {"net_name": "clk", "w_c": 4.0, "w_r": 7.5, "is_aggressor": True, "role": "clock"},
                },
            }
        ),
        encoding="utf-8",
    )

    place_path = tmp_path / "db_size_information.json"
    place_path.write_text(
        json.dumps(
            {
                "top_cell": "wt_test",
                "wt_test": {
                    "M1": {"x": 1000, "y": 1000, "rotate_time": 0, "mirror_flag": 0},
                    "M2": {"x": 3600, "y": 1000, "rotate_time": 0, "mirror_flag": 0},
                    "M3": {"x": 1000, "y": 2600, "rotate_time": 0, "mirror_flag": 0},
                    "M4": {"x": 3600, "y": 2600, "rotate_time": 0, "mirror_flag": 0},
                },
            }
        ),
        encoding="utf-8",
    )

    db = build_hierdb(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=sp_path,
        cell_gds_dir=pcells,
        top_cell="wt_test",
        placement_json=place_path,
        net_weights_json=weights_path,
        rule_mode="pdk-accurate",
        llm_cli="off",
    )
    prepare_post_placement(db)
    assert db.forced_shield_nets == set()
    assert db.nets["n_high"].weight_c == pytest.approx(9.8)
    assert db.nets["n_low"].weight_c == pytest.approx(1.0)
    assert db.nets["clk"].is_aggressor is True

    pf = GridParasiticField(db)
    assert pf.net_beta_c("n_high") == pytest.approx(pf.beta_c * 4.9)
    assert pf.net_beta_c("n_low") == pytest.approx(pf.beta_c * 0.5)
    assert pf.net_beta_c("VSS") == pytest.approx(pf.beta_c * 0.25)

    # Bidirectional aggressor & victim penalty:
    # Commit high-weight victim n_high first, then evaluate clk (aggressor) parallel to n_high vs n_low
    bd_clk_clean = pf.evaluate_planar_step(
        net_name="clk", layer_name="M2", seg_box=Box(1000, 6250, 2400, 6350), length_nm=1400, width_nm=100, dir_cost=1.0
    )
    pf.commit_wire("n_high", "M2", Box(1000, 2000, 2400, 2100))
    pf.commit_wire("n_low", "M2", Box(1000, 4000, 2400, 4100))
    bd_clk_near_high = pf.evaluate_planar_step(
        net_name="clk", layer_name="M2", seg_box=Box(1000, 2250, 2400, 2350), length_nm=1400, width_nm=100, dir_cost=1.0
    )
    bd_clk_near_low = pf.evaluate_planar_step(
        net_name="clk", layer_name="M2", seg_box=Box(1000, 4250, 2400, 4350), length_nm=1400, width_nm=100, dir_cost=1.0
    )
    pen_near_high = bd_clk_near_high.total_cost - bd_clk_clean.total_cost
    pen_near_low = bd_clk_near_low.total_cost - bd_clk_clean.total_cost
    assert bd_clk_near_high.total_cost > bd_clk_near_low.total_cost
    assert pen_near_high > pen_near_low * 5.0

    # Verify h(n) admissibility for high-weight net n_high (w_c=9.8, w_r=8.5)
    router = DetailedRouter(db, match_mode="electrical-coupled")
    iz_m2 = router.grid.layer_to_iz["M2"]
    iz_m3 = router.grid.layer_to_iz["M3"]
    six, siy = router.grid.nearest_ix(1600), router.grid.nearest_iy(1600)
    tix, tiy = router.grid.nearest_ix(2600), router.grid.nearest_iy(2200)
    src = {(six, siy, iz_m2)}
    tgt = {(tix, tiy, iz_m3)}
    tbboxes = router._target_node_bboxes(tgt)
    h_high = router._heuristic(six, siy, iz_m2, tbboxes, net_name="n_high")
    h_low = router._heuristic(six, siy, iz_m2, tbboxes, net_name="n_low")
    assert h_high > h_low
    assert (pf.min_planar_cost_per_nm("n_high") - 1.0) > (pf.min_planar_cost_per_nm("n_low") - 1.0) * 5.0

    moves_a, _, _ = router._search_two_subset_astar(
        net_name="n_high", source_nodes=src, target_nodes=tgt, base_width_nm=100, max_expansions=30000
    )
    orig_h = router._heuristic
    try:
        router._heuristic = lambda *args, **kwargs: 0.0  # type: ignore[assignment]
        moves_d, _, _ = router._search_two_subset_astar(
            net_name="n_high", source_nodes=src, target_nodes=tgt, base_width_nm=100, max_expansions=80000
        )
    finally:
        router._heuristic = orig_h  # type: ignore[method-assign]
    assert moves_a is not None and moves_d is not None

    def _calc_path_cost(moves) -> float:
        tot = 0.0
        pdir = 0
        for (ux, uy, uz), (vx, vy, vz) in moves:
            x0, y0 = router.grid.xs[ux], router.grid.ys[uy]
            x1, y1 = router.grid.xs[vx], router.grid.ys[vy]
            if uz == vz:
                lname = router.grid.layers[uz]
                ndir = (1 if vx > ux else 2) if vx != ux else (3 if vy > uy else 4)
                w_nm = router._layer_wire_width("n_high", uz, 100)
                sbox = make_segment_box(x0, y0, x1, y1, w_nm)
                dist = abs(x1 - x0) + abs(y1 - y0)
                dir_c = router.config.cost_h if ndir in (1, 2) else router.config.cost_v
                pref = router.grid.preferred_dir.get(uz, "H")
                mult = 3.5 if lname == "M1" else (1.15 if ((pref == "H" and ndir in (3, 4)) or (pref == "V" and ndir in (1, 2))) else 1.0)
                tot += router.parasitic_field.evaluate_planar_step(
                    net_name="n_high", layer_name=lname, seg_box=sbox, length_nm=dist, width_nm=w_nm, dir_cost=dir_c, layer_mult=mult
                ).total_cost
                if (pdir in (1, 2) and ndir in (3, 4)) or (pdir in (3, 4) and ndir in (1, 2)):
                    tot += router.config.cost_bend
                pdir = ndir
            else:
                vname = f"VIA{min(uz, vz) + 1}"
                tot += router.parasitic_field.evaluate_via_step(vname, router.config.cost_via, net_name="n_high").total_cost
                pdir = 5 if vz > uz else 6
        return tot

    c_astar = _calc_path_cost(moves_a)
    c_dijk = _calc_path_cost(moves_d)
    assert h_high <= c_dijk + 1e-6
    assert c_astar <= c_dijk + 1e-3

    # Verify routing order tracks weight_c/weight_r: route_all succeeds and exports weights
    summary = router.route_all()
    assert summary.multi_pin_nets_routed == summary.multi_pin_nets_total
    assert summary.net_records["n_high"].weight_c == pytest.approx(9.8)
    assert summary.net_records["clk"].is_aggressor is True


def test_operator3_central_and_translation_self_symmetric_and_res_tol(tmp_path: Path) -> None:
    """Verify Operator 3 central & translation self-symmetric spines and delta_r_ohm signoff."""
    pcells = tmp_path / "pcells"
    pcells.mkdir()
    for inst in ("M1", "M2"):
        _make_simple_nmos_pcell(pcells / f"cent_self__M{inst[1:]}.gds")

    sp_path = tmp_path / "cent_self.sp"
    sp_path.write_text(
        "\n".join(
            [
                ".subckt cent_self VDD VSS clk_self out_a out_b",
                "M1 out_a clk_self VSS VSS nch l=65n w=200n nf=1 m=1",
                "M2 out_b clk_self VSS VSS nch l=65n w=200n nf=1 m=1",
                ".ends cent_self",
            ]
        ),
        encoding="utf-8",
    )
    sym_grp = tmp_path / "sym_group.json"
    sym_grp.write_text(
        json.dumps({"cent_self": {"group1": {"symmetric_group": {"M1": "M2"}, "normal": []}}}),
        encoding="utf-8",
    )
    sym_net = tmp_path / "sym_net.json"
    sym_net.write_text(json.dumps({"symmetry_nets": [["out_a", "out_b"]]}), encoding="utf-8")

    # 1. Central symmetry self-symmetric net (180-deg point inversion around (3000, 2600))
    place_cent = tmp_path / "place_cent.json"
    place_cent.write_text(
        json.dumps(
            {
                "top_cell": "cent_self",
                "cluster_mode": "parametric",
                "pair_transforms": [
                    {"inst_a": "M1", "inst_b": "M2", "kind": "central", "axis_x_2": 6000, "axis_y_2": 5200, "dx": 0, "dy": 0}
                ],
                "cent_self": {
                    "M1": {"x": 1400, "y": 1400, "rotate_time": 0, "mirror_flag": 0},
                    "M2": {"x": 4600 - 840, "y": 3800 - 570, "rotate_time": 180, "mirror_flag": 0},
                },
            }
        ),
        encoding="utf-8",
    )
    db_c = build_hierdb(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=sp_path,
        cell_gds_dir=pcells,
        top_cell="cent_self",
        sym_group_json=sym_grp,
        sym_net_json=sym_net,
        placement_json=place_cent,
        rule_mode="pdk-accurate",
        llm_cli="off",
    )
    prepare_post_placement(db_c)
    router_c = DetailedRouter(db_c, match_mode="electrical-coupled")
    sum_c = router_c.route_all()
    assert sum_c.net_records["clk_self"].routed is True
    assert sum_c.net_records["clk_self"].symmetry_ratio >= 0.80

    # 2. Translation self-symmetric net (`dx=3600, dy=0`)
    for inst in ("M1", "M2"):
        _make_simple_nmos_pcell(pcells / f"trans_self__M{inst[1:]}.gds")
    sp_t = tmp_path / "trans_self.sp"
    sp_t.write_text(
        "\n".join(
            [
                ".subckt trans_self VDD VSS clk_self out_a out_b",
                "M1 out_a clk_self VSS VSS nch l=65n w=200n nf=1 m=1",
                "M2 out_b clk_self VSS VSS nch l=65n w=200n nf=1 m=1",
                ".ends trans_self",
            ]
        ),
        encoding="utf-8",
    )
    sym_grp_t = tmp_path / "sym_group_t.json"
    sym_grp_t.write_text(
        json.dumps({"trans_self": {"group1": {"symmetric_group": {"M1": "M2"}, "normal": []}}}),
        encoding="utf-8",
    )
    place_t = tmp_path / "place_trans.json"
    place_t.write_text(
        json.dumps(
            {
                "top_cell": "trans_self",
                "cluster_mode": "parametric",
                "pair_transforms": [
                    {"inst_a": "M1", "inst_b": "M2", "kind": "translation", "axis_x_2": 0, "axis_y_2": 0, "dx": 3600, "dy": 0}
                ],
                "trans_self": {
                    "M1": {"x": 1000, "y": 1000, "rotate_time": 0, "mirror_flag": 0},
                    "M2": {"x": 4600, "y": 1000, "rotate_time": 0, "mirror_flag": 0},
                },
            }
        ),
        encoding="utf-8",
    )
    db_t = build_hierdb(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=sp_t,
        cell_gds_dir=pcells,
        top_cell="trans_self",
        sym_group_json=sym_grp_t,
        sym_net_json=sym_net,
        placement_json=place_t,
        rule_mode="pdk-accurate",
        llm_cli="off",
    )
    prepare_post_placement(db_t)
    router_t = DetailedRouter(db_t, match_mode="electrical-coupled")
    sum_t = router_t.route_all()
    assert sum_t.net_records["clk_self"].routed is True

    # 3. Verify delta_r_ohm signoff in verify_electrical_and_matching
    from py_sageroute.db import RoutedWire

    db_t.routed_wires["out_a"] = [RoutedWire("out_a", "M2", 32, 0, Box(1000, 2000, 2000, 2100))]
    db_t.routed_wires["out_b"] = [RoutedWire("out_b", "M2", 32, 0, Box(4600, 2000, 9600, 2100))]
    em_fail = verify_electrical_and_matching(db_t, cap_tol_ff=5.0, res_tol_ohm=5.0)
    assert len(em_fail.pair_matching) == 1
    assert em_fail.pair_matching[0].delta_r_ohm > 5.0
    assert em_fail.pair_matching[0].passed is False
    assert em_fail.all_pairs_matched is False
