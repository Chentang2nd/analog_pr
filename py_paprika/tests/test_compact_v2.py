"""Verification suite for py_paprika v2 compact parasitic-aware & micro-env consistent engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from py_paprika import (
    GdsPolygon,
    HBStarTree,
    PlaceHierDB,
    build_place_hierdb,
    compute_all_env_signatures,
    compute_bsim4_net_junction_cap_ff,
    compute_drc_row_step_nm,
    compute_net_sensitivity_weights,
    compute_pair_env_distance,
    extract_via_rules,
    get_pdk_metal_spacing_nm,
    infer_pair_transform,
    main,
    run_placement_pipeline,
    verify_placement_gds,
    write_gds,
)
from py_paprika.exporter import build_gp_gds_library, build_pp_gds_library
from py_paprika.parsers import parse_lef_json

REPO_ROOT = Path(__file__).resolve().parents[1]
INPUTS_DIR = REPO_ROOT.parent / "inputs"


def test_pdk_rules_case_insensitive_and_via5_m6_extraction(tmp_path: Path) -> None:
    """Verify case-insensitive PDK queries, VIA1..VIA5 extraction, and true metal spacing."""
    rules = parse_lef_json(INPUTS_DIR / "lef.json")
    assert rules.get_datatype("M6") == 40
    assert rules.get_datatype("m6") == 40
    assert rules.get_datatype("VIA5") == 40
    assert rules.get_min_width_nm("M6") == 400
    assert rules.get_spacing_nm("M6", "M6") == 400
    assert get_pdk_metal_spacing_nm(rules, "M1") == 90
    assert get_pdk_metal_spacing_nm(rules, "M2") == 100
    assert get_pdk_metal_spacing_nm(rules, "M5") == 100
    assert get_pdk_metal_spacing_nm(rules, "M6") == 400

    vias = extract_via_rules(rules)
    assert set(vias.keys()) == {"VIA1", "VIA2", "VIA3", "VIA4", "VIA5"}
    v5 = vias["VIA5"]
    assert v5.cut_w_nm == 360
    assert v5.cut_sp_nm == 560
    assert v5.datatype == 40
    assert v5.min_w_top_nm == 400
    assert v5.sp_top_nm == 400

    # Verify spacing_rules alias + mixed-case keys
    alt_lef = json.loads((INPUTS_DIR / "lef.json").read_text(encoding="utf-8"))
    alt_lef["spacing_rules"] = alt_lef.pop("sp_rules")
    alt_lef["spacing_rules"]["via5"] = {"VIA5": 0.56}
    alt_path = tmp_path / "alt_lef.json"
    alt_path.write_text(json.dumps(alt_lef), encoding="utf-8")
    alt_rules = parse_lef_json(alt_path)
    assert alt_rules.get_spacing_nm("VIA5", "via5") == 560


def test_calibrated_sensitivity_weights_and_compact_hb_spacing() -> None:
    """Verify P0-6 calibrated sensitivity hierarchy and P0-5 compact HB*-Tree spacing."""
    db_leg = build_place_hierdb(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=INPUTS_DIR / "topology_clean.sp",
        cell_gds_dir=INPUTS_DIR / "pcells",
        top_cell="double_tail_comparator",
        multi_sym_json=INPUTS_DIR / "multi_symmetric_group.json",
        sym_net_json=INPUTS_DIR / "symmetric_net.json",
    )
    w_leg = compute_net_sensitivity_weights(db_leg)
    assert w_leg["voutp"] == w_leg["voutn"] == 2.5

    w_cal = compute_net_sensitivity_weights(db_leg, sensitivity_mode="calibrated")
    assert w_cal["VDD"] == 0.0 and w_cal["VSS"] == 0.0
    assert w_cal["voutp"] == w_cal["voutn"] == 8.0
    assert w_cal["double_tail_comparator_net1"] == w_cal["double_tail_comparator_net3"] == 6.0
    assert w_cal["vinp"] == w_cal["vinn"] == 4.5
    assert w_cal["double_tail_comparator_net0"] == 2.5
    assert w_cal["double_tail_comparator_net2"] == 2.5
    assert w_cal["clk"] == 1.5 and w_cal["clkb"] == 1.5
    assert db_leg.nets["clk"].is_aggressor is True
    assert db_leg.nets["clkb"].is_aggressor is True
    assert db_leg.nets["voutp"].is_aggressor is False

    # Compact HB*-Tree spacing allows < 400 nm when enabled
    hb_leg = HBStarTree(db_leg, channel_spacing_nm=200)
    assert hb_leg.channel_spacing_nm == 400
    hb_cmp = HBStarTree(db_leg, channel_spacing_nm=200, allow_compact_spacing=True)
    assert hb_cmp.channel_spacing_nm == 200


def test_pcell_stripping_drc_pitches_and_bsim4_cjunc(tmp_path: Path) -> None:
    """Verify Mode A PCell stripping, 530nm/840nm steps, and BSIM4 C_junc abutment savings."""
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
        output_dir=tmp_path / "mode_a",
        mode="compact",
        cluster_mode="parametric",
        seed=20,
    )
    cdir = tmp_path / "mode_a" / "cluster_pcells"
    assert cdir.is_dir()
    assert (cdir / "double_tail_comparator__M1.gds").is_file()

    # Check exact Mode A 530nm / 840nm pitches directly on stripped template
    db = build_place_hierdb(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=INPUTS_DIR / "topology_clean.sp",
        cell_gds_dir=cdir,
        top_cell="double_tail_comparator",
        multi_sym_json=INPUTS_DIR / "multi_symmetric_group.json",
        sym_net_json=INPUTS_DIR / "symmetric_net.json",
        sensitivity_mode="calibrated",
    )
    m1_t = db.instances["M1"].template
    m2_t = db.instances["M2"].template
    assert m1_t is not None and m2_t is not None
    assert m1_t.raw_bbox.to_list() == [-305, -340, 635, 640]
    assert "B" not in [t.string for t in m1_t.texts]
    assert compute_drc_row_step_nm(m1_t, 0, 0, m2_t, 1, 0, db.rules, same_net_outer=True) == 530
    assert compute_drc_row_step_nm(m1_t, 0, 0, m2_t, 1, 0, db.rules, same_net_outer=False) == 840

    # BSIM4 C_junc strictly non-negative and strictly lower with abutment
    cj_no_abut = compute_bsim4_net_junction_cap_ff(db)
    db.abutment_pairs = [("M1", "M2")]
    cj_with_abut = compute_bsim4_net_junction_cap_ff(db)
    assert all(v >= 0.0 for v in cj_with_abut.values())
    assert cj_with_abut["double_tail_comparator_net0"] < cj_no_abut["double_tail_comparator_net0"]
    assert summary["total_area_with_ring_um2"] < 36.0


def test_compact_mode_a_mode_b_and_split_parallel_fingers(tmp_path: Path) -> None:
    """Verify Mode A, Mode B, and split_parallel_fingers end-to-end with LVS netlist export."""
    # Mode A (< 36 um^2)
    out_a = tmp_path / "comp_a"
    sum_a = run_placement_pipeline(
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
        output_dir=out_a,
        mode="compact",
        cluster_mode="parametric",
        seed=20,
    )
    va = sum_a["verification"]
    assert sum_a["total_instances"] == 12
    assert sum_a["total_area_with_ring_um2"] < 36.0
    assert va["zero_device_overlaps"] is True
    assert va["all_sym_pairs_mirrored"] is True
    assert va["nwell_pickup_legal"] is True
    assert va["no_sb_mismatch_shorts"] is True
    assert va["dummies_tied_legal"] is True
    assert va["vertical_gates_only"] is True
    assert va["d_env_zero_legal"] is True and va["max_d_env"] == 0.0
    assert va["m6_via5_drc_legal"] is True
    assert va["zero_pin_shorts_or_drc"] is True

    pp_a = json.loads((out_a / "pp.json").read_text(encoding="utf-8"))
    db_sz_a = json.loads((out_a / "db_size_information.json").read_text(encoding="utf-8"))
    assert len(pp_a["tagged_post_metals"]) > 0
    assert len(pp_a["tagged_post_vias"]) > 0
    assert any(m["role"] == "nwell_pickup" and m["net"] == "VDD" for m in pp_a["tagged_post_metals"])
    assert any(m["role"] == "guard_ring" and m["net"] == "VSS" for m in pp_a["tagged_post_metals"])
    assert "abutment_pairs" in db_sz_a and len(db_sz_a["abutment_pairs"]) > 0
    assert "pair_transforms" in db_sz_a and len(db_sz_a["pair_transforms"]) == 5

    # Mode B (< 75 um^2)
    out_b = tmp_path / "comp_b"
    sum_b = run_placement_pipeline(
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
        output_dir=out_b,
        mode="compact",
        cluster_mode="fixed-pcell-tight",
        seed=20,
    )
    vb = sum_b["verification"]
    assert sum_b["total_instances"] == 12
    assert sum_b["total_area_with_ring_um2"] < 75.0
    assert vb["zero_device_overlaps"] is True
    assert vb["all_sym_pairs_mirrored"] is True
    assert vb["d_env_zero_legal"] is True and vb["max_d_env"] == 0.0
    assert vb["m6_via5_drc_legal"] is True
    assert vb["zero_pin_shorts_or_drc"] is True

    # Split asymmetric fingers mode via CLI flag
    out_split = tmp_path / "comp_split"
    rc = main(
        [
            "--techfile", str(INPUTS_DIR / "lef.json"),
            "--paramfile", str(INPUTS_DIR / "allconfig.json"),
            "--netlist", str(INPUTS_DIR / "topology_clean.sp"),
            "--pcelldir", str(INPUTS_DIR / "pcells"),
            "--multi_sym", str(INPUTS_DIR / "multi_symmetric_group.json"),
            "--sym_net", str(INPUTS_DIR / "symmetric_net.json"),
            "--top_cell", "double_tail_comparator",
            "--result", str(out_split),
            "--mode", "compact",
            "--cluster-mode", "parametric",
            "--split-asymmetric-fingers",
            "--seed", "20",
        ]
    )
    assert rc == 0
    lvs_sp = out_split / "double_tail_comparator.lvs_updated.sp"
    assert lvs_sp.is_file()
    lvs_txt = lvs_sp.read_text(encoding="utf-8")
    assert "MT1_a" in lvs_txt and "MT1_b" in lvs_txt
    assert "MT2_a" in lvs_txt and "MT2_b" in lvs_txt
    sum_sp = json.loads((out_split / "placement_summary.json").read_text(encoding="utf-8"))
    assert sum_sp["total_instances"] == 14
    assert sum_sp["verification"]["d_env_zero_legal"] is True


def test_compact_generalization_five_t_ota_and_ring_oscillator(tmp_path: Path) -> None:
    """Verify generic Euler diffusion chaining & verification on 5T-OTA and 3-stage Ring Oscillator."""
    # 1. 5-Transistor OTA
    ota_sp = tmp_path / "ota5t.sp"
    ota_sp.write_text(
        "\n".join(
            [
                ".subckt ota5t VDD VSS inp inn vout vbias",
                "M1 n_mir inp n_tail VSS nch l=65n w=200n nf=2 m=1",
                "M2 vout inn n_tail VSS nch l=65n w=200n nf=2 m=1",
                "M3 n_mir n_mir VDD VDD pch l=65n w=200n nf=2 m=1",
                "M4 vout n_mir VDD VDD pch l=65n w=200n nf=2 m=1",
                "M5 n_tail vbias VSS VSS nch l=65n w=200n nf=2 m=1",
                ".ends ota5t",
            ]
        ),
        encoding="utf-8",
    )
    ota_sym = tmp_path / "ota_sym.json"
    ota_sym.write_text(
        json.dumps({"ota5t": {"group1": {"symmetric_gruop": {"M1": "M2", "M3": "M4"}, "normal": ["M5"]}}}),
        encoding="utf-8",
    )
    ota_snet = tmp_path / "ota_snet.json"
    ota_snet.write_text(json.dumps({"symmetry_nets": [["inp", "inn"]]}), encoding="utf-8")

    sum_ota = run_placement_pipeline(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=ota_sp,
        cell_gds_dir=tmp_path / "empty_pcells",  # triggers generic N65 PCell generator!
        multi_sym_json=ota_sym,
        sym_net_json=ota_snet,
        top_cell="ota5t",
        output_dir=tmp_path / "out_ota",
        mode="compact",
        cluster_mode="parametric",
        seed=11,
    )
    v_ota = sum_ota["verification"]
    assert v_ota["placed_instances"] == 5
    assert v_ota["zero_device_overlaps"] is True
    assert v_ota["all_sym_pairs_mirrored"] is True
    assert v_ota["nwell_pickup_legal"] is True
    assert v_ota["no_sb_mismatch_shorts"] is True
    assert v_ota["dummies_tied_legal"] is True
    assert v_ota["d_env_zero_legal"] is True
    assert v_ota["zero_pin_shorts_or_drc"] is True

    # 2. 3-Stage Ring Oscillator (no symmetry groups -> continuous Euler NMOS/PMOS chains)
    ro_sp = tmp_path / "ring_osc3.sp"
    ro_sp.write_text(
        "\n".join(
            [
                ".subckt ring_osc3 VDD VSS n0 n1 n2",
                "MN1 n1 n0 VSS VSS nch l=65n w=200n nf=2 m=1",
                "MN2 n2 n1 VSS VSS nch l=65n w=200n nf=2 m=1",
                "MN3 n0 n2 VSS VSS nch l=65n w=200n nf=2 m=1",
                "MP1 n1 n0 VDD VDD pch l=65n w=200n nf=2 m=1",
                "MP2 n2 n1 VDD VDD pch l=65n w=200n nf=2 m=1",
                "MP3 n0 n2 VDD VDD pch l=65n w=200n nf=2 m=1",
                ".ends ring_osc3",
            ]
        ),
        encoding="utf-8",
    )
    sum_ro = run_placement_pipeline(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=ro_sp,
        cell_gds_dir=tmp_path / "empty_pcells_ro",
        top_cell="ring_osc3",
        output_dir=tmp_path / "out_ro",
        mode="compact",
        cluster_mode="parametric",
        seed=11,
    )
    v_ro = sum_ro["verification"]
    assert v_ro["placed_instances"] == 6
    assert v_ro["zero_device_overlaps"] is True
    assert v_ro["nwell_pickup_legal"] is True
    assert v_ro["dummies_tied_legal"] is True
    assert v_ro["vertical_gates_only"] is True
    assert v_ro["zero_pin_shorts_or_drc"] is True
    assert sum_ro["chain_metadata"]["total_abutments"] >= 4


def test_negative_fault_injections_pickup_sb_short_and_d_env(tmp_path: Path) -> None:
    """Negative tests: injected missing N+ Pickup, S!=B short, and D_env break must fail verifier."""
    from py_paprika.chain_builder import apply_split_parallel_fingers
    from py_paprika.cluster_macro import prepare_cluster_pcells
    from py_paprika.post_place import run_post_placement
    from py_paprika.sa_placer import CompactSAPlacer

    def _fresh_compact_db(subdir: str) -> PlaceHierDB:
        db = build_place_hierdb(
            tech_json=INPUTS_DIR / "lef.json",
            config_json=INPUTS_DIR / "allconfig.json",
            netlist=INPUTS_DIR / "topology_clean.sp",
            cell_gds_dir=INPUTS_DIR / "pcells",
            top_cell="double_tail_comparator",
            multi_sym_json=INPUTS_DIR / "multi_symmetric_group.json",
            sym_net_json=INPUTS_DIR / "symmetric_net.json",
            sensitivity_mode="calibrated",
        )
        db.cluster_mode = "parametric"
        prepare_cluster_pcells(db, tmp_path / subdir, cluster_mode="parametric")
        CompactSAPlacer(db, origin_nm=1000, seed=20).run()
        run_post_placement(db)
        return db

    # Fault 1: Remove N+ Well Pickup
    db1 = _fresh_compact_db("f1")
    db1.post_metals_tagged = [m for m in db1.post_metals_tagged if m.get("role") != "nwell_pickup"]
    gp1, pp1 = tmp_path / "f1.gp.gds", tmp_path / "f1.pp.gds"
    write_gds(build_gp_gds_library(db1), gp1)
    write_gds(build_pp_gds_library(db1), pp1)
    ver1 = verify_placement_gds(db1, gp1, pp1)
    assert ver1.nwell_pickup_legal is False

    # Fault 2: Inject S != B short on M1 (S = net0 != VSS shorted to VSS post metal)
    db2 = _fresh_compact_db("f2")
    m1_s_box = db2.instances["M1"].transformed_port_boxes()["S"][0][2]
    m1_lay = db2.rules.get_layer_id("M1", 31)
    db2.post_place_polygons.append(
        GdsPolygon.from_box(m1_lay, 0, m1_s_box.xmin, m1_s_box.ymin, m1_s_box.xmax, m1_s_box.ymax)
    )
    db2.post_metals_tagged.append(
        {"layer": "M1", "gds_layer": m1_lay, "datatype": 0, "net": "VSS", "role": "bad_tie", "bbox": m1_s_box.to_list()}
    )
    gp2, pp2 = tmp_path / "f2.gp.gds", tmp_path / "f2.pp.gds"
    write_gds(build_gp_gds_library(db2), gp2)
    write_gds(build_pp_gds_library(db2), pp2)
    ver2 = verify_placement_gds(db2, gp2, pp2)
    assert ver2.no_sb_mismatch_shorts is False
    assert ver2.inter_net_short_count > 0

    # Fault 3: Break vertical gate & D_env on M1
    db3 = _fresh_compact_db("f3")
    db3.instances["M1"].rotate_time = 90
    gp3, pp3 = tmp_path / "f3.gp.gds", tmp_path / "f3.pp.gds"
    write_gds(build_gp_gds_library(db3), gp3)
    write_gds(build_pp_gds_library(db3), pp3)
    ver3 = verify_placement_gds(db3, gp3, pp3)
    assert ver3.vertical_gates_only is False
    assert ver3.d_env_zero_legal is False
    assert ver3.max_d_env > 0.0


def test_unified_pdk_via5_enclosure_multi_nwell_and_drc_negatives(tmp_path: Path) -> None:
    """Verify UnifiedTechRules delegation, VIA5 80nm pad/M6>=520nm, multi-NWell pickup, NMOS->GR<15um, and negative DRC traps."""
    from py_paprika.cluster_macro import build_generic_n65_active_template
    from py_paprika.db import Box, PlaceInstance, PlaceNet, PlacePin
    from py_paprika.gds_io import read_gds
    from py_paprika.pdk_rules import UnifiedTechRules, check_via_enclosure_in_metals
    from py_paprika.post_place import run_post_placement

    rules = parse_lef_json(INPUTS_DIR / "lef.json")
    assert isinstance(rules, UnifiedTechRules)
    v5 = extract_via_rules(rules)["VIA5"]
    assert (v5.cut_w_nm, v5.cut_sp_nm, v5.datatype, v5.enc_bot_nm, v5.enc_top_nm) == (360, 560, 40, 80, 80)

    # Multi-N-Well islands separated by an NMOS row in the middle
    db_base = build_place_hierdb(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=INPUTS_DIR / "topology_clean.sp",
        cell_gds_dir=INPUTS_DIR / "pcells",
        top_cell="double_tail_comparator",
    )
    db = PlaceHierDB(top_cell="multi_nw_test", rules=db_base.rules, shared_cfg=db_base.shared_cfg, place_cfg=db_base.place_cfg)
    db.cluster_mode = "parametric"
    db.nets = {
        "VDD": PlaceNet(name="VDD", is_power=True, is_io=True),
        "VSS": PlaceNet(name="VSS", is_ground=True, is_io=True),
        "s1": PlaceNet(name="s1"),
        "s2": PlaceNet(name="s2"),
    }
    specs = [
        ("MP_BOT", "pch", True, [("D", "s1"), ("G", "s2"), ("S", "VDD"), ("B", "VDD")], 1000, 1000),
        ("MN_MID", "nch", False, [("D", "s1"), ("G", "s2"), ("S", "VSS"), ("B", "VSS")], 1000, 3200),
        ("MP_TOP", "pch", True, [("D", "s2"), ("G", "s1"), ("S", "VDD"), ("B", "VDD")], 1000, 5400),
    ]
    pidx = 1
    for idx, (nm, mod, is_p, ports, px, py) in enumerate(specs, start=1):
        tmpl = build_generic_n65_active_template(nm, mod, rules, is_pmos=is_p, nf=2, w_nm=200)
        inst = PlaceInstance(
            idx=idx,
            hier_name=f"multi_nw_test_{nm}",
            instance_name=nm,
            subckt_name="multi_nw_test",
            model_name=mod,
            ports_by_index=ports,
            params={"l": "65n", "w": "200n", "nf": "2", "m": "1"},
            x=px,
            y=py,
            template=tmpl,
            variants=[tmpl],
        )
        for ti, (pl, nn) in enumerate(ports):
            pin = PlacePin(idx=pidx, name=f"{inst.hier_name}_{ti}", net_name=nn, instance_name=nm, port_name=pl, term_index=ti, raw_boxes=list(tmpl.port_shapes_raw.get(pl, [])))
            db.pins[pidx] = pin
            inst.pin_indices.append(pidx)
            db.nets[nn].pin_indices.append(pidx)
            pidx += 1
        db.instances[nm] = inst

    pp_sum = run_post_placement(db)
    assert len(pp_sum.nwell_boxes) == 2
    assert len(pp_sum.nwell_pickup_boxes) == 2
    gp_p, pp_p = tmp_path / "mnw.gp.gds", tmp_path / "mnw.pp.gds"
    write_gds(build_gp_gds_library(db), gp_p)
    write_gds(build_pp_gds_library(db), pp_p)
    ver_ok = verify_placement_gds(db, gp_p, pp_p)
    assert ver_ok.well_separation_legal is True
    assert ver_ok.nwell_pickup_legal is True
    assert ver_ok.m6_via5_drc_legal is True
    assert ver_ok.zero_pin_shorts_or_drc is True

    # Verify M5 power pad height >= 520 and M6 stripe width >= 520 & 80nm 4-way enclosure
    m5_pads = [Box(*r["bbox"]) for r in db.post_metals_tagged if r["layer"] == "M5"]
    m6_stripes = [Box(*r["bbox"]) for r in db.post_metals_tagged if r["layer"] == "M6"]
    v5_cuts = [Box(*r["bbox"]) for r in db.post_vias_tagged if r["layer"] == "VIA5"]
    assert all(p.height >= 520 for p in m5_pads)
    assert all(min(s.width, s.height) >= 520 for s in m6_stripes)
    v5_spec = rules.via_rules["VIA5"]
    assert all(check_via_enclosure_in_metals(v5_spec, vc, m5_pads, m6_stripes)[0] for vc in v5_cuts)

    # Negative 1: Drop 2nd N-Well island's pickup -> must fail `all(...)` N-Well pickup check
    pu_indices = [idx for idx, r in enumerate(db.post_metals_tagged) if r.get("role") == "nwell_pickup"]
    assert len(pu_indices) == 2
    saved_tagged = list(db.post_metals_tagged)
    db.post_metals_tagged = [r for idx, r in enumerate(saved_tagged) if idx != pu_indices[1]]
    ver_no_pu2 = verify_placement_gds(db, gp_p, pp_p)
    assert ver_no_pu2.nwell_pickup_legal is False
    db.post_metals_tagged = saved_tagged

    # Negative 2: NMOS > 15 um from Guard Ring -> must fail nwell_pickup_legal
    saved_mn_x = db.instances["MN_MID"].x
    db.instances["MN_MID"].x = 30000
    gp_far, pp_far = tmp_path / "far.gp.gds", tmp_path / "far.pp.gds"
    write_gds(build_gp_gds_library(db), gp_far)
    write_gds(build_pp_gds_library(db), pp_far)
    ver_far = verify_placement_gds(db, gp_far, pp_far)
    assert ver_far.nwell_pickup_legal is False
    db.instances["MN_MID"].x = saved_mn_x

    # Negative 3: Narrow M6 polygon (< 400 nm) on .pp.gds -> must fail m6_via5_drc_legal & zero_pin_shorts_or_drc
    m6_lay = rules.get_layer_id("M6", 36)
    m5_lay = rules.get_layer_id("M5", 35)
    saved_polys = list(db.post_place_polygons)
    db.post_place_polygons.append(GdsPolygon.from_box(m6_lay, 40, 1000, 100, 3000, 450))
    pp_bad_m6 = tmp_path / "bad_m6.pp.gds"
    write_gds(build_pp_gds_library(db), pp_bad_m6)
    ver_bad_m6 = verify_placement_gds(db, gp_p, pp_bad_m6)
    assert ver_bad_m6.m6_via5_drc_legal is False
    assert ver_bad_m6.zero_pin_shorts_or_drc is False

    # Negative 4: Shrink M5 pad around VIA5 so enclosure < 80nm -> must fail m6_via5_drc_legal & zero_pin_shorts_or_drc
    vc0 = v5_cuts[0]
    shrunk_polys = []
    for poly in saved_polys:
        if poly.layer == m5_lay and Box(*poly.bbox).contains_box(vc0):
            shrunk_polys.append(GdsPolygon.from_box(m5_lay, 0, vc0.xmin - 40, vc0.ymin - 40, vc0.xmax + 40, vc0.ymax + 40))
        else:
            shrunk_polys.append(poly)
    db.post_place_polygons = shrunk_polys
    pp_bad_v5 = tmp_path / "bad_v5.pp.gds"
    write_gds(build_pp_gds_library(db), pp_bad_v5)
    ver_bad_v5 = verify_placement_gds(db, gp_p, pp_bad_v5)
    assert ver_bad_v5.m6_via5_drc_legal is False
    assert ver_bad_v5.zero_pin_shorts_or_drc is False


def test_llm_weights_shield_optin_dummy_marker_and_lvs_export(tmp_path: Path) -> None:
    """Verify LLM weights integration, vbias non-aggressor, opt-in shield_nets, 63:0 marker, and 1:1 LVS netlist."""
    from py_paprika.gds_io import read_gds

    out_def = tmp_path / "def_noshield"
    rc = main(
        [
            "--techfile", str(INPUTS_DIR / "lef.json"),
            "--paramfile", str(INPUTS_DIR / "allconfig.json"),
            "--netlist", str(INPUTS_DIR / "topology_clean.sp"),
            "--pcelldir", str(INPUTS_DIR / "pcells"),
            "--multi_sym", str(INPUTS_DIR / "multi_symmetric_group.json"),
            "--sym_net", str(INPUTS_DIR / "symmetric_net.json"),
            "--top_cell", "double_tail_comparator",
            "--result", str(out_def),
            "--mode", "compact",
            "--cluster-mode", "parametric",
            "--dummy-lvs-marker", "63:0",
            "--seed", "20",
        ]
    )
    assert rc == 0

    llm_json = json.loads((out_def / "llm_net_weights.json").read_text(encoding="utf-8"))
    db_sz = json.loads((out_def / "db_size_information.json").read_text(encoding="utf-8"))
    summary = json.loads((out_def / "placement_summary.json").read_text(encoding="utf-8"))

    assert llm_json["nets"]["voutp"]["w_c"] == pytest.approx(9.8)
    assert llm_json["nets"]["voutp"]["w_r"] == pytest.approx(8.0)
    assert llm_json["nets"]["clk"]["is_aggressor"] is True
    assert db_sz["forced_shield_nets"] == []
    assert db_sz["net_weights"]["voutp"]["w_c"] == pytest.approx(9.8)
    assert db_sz["net_weights"]["clk"]["is_aggressor"] is True

    # LVS netlist 1:1 MOS count == active + dummies
    lvs_path = out_def / "double_tail_comparator.lvs.sp"
    assert lvs_path.is_file()
    mos_lines = [ln for ln in lvs_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith(("*", "."))]
    n_dum = summary["chain_metadata"]["total_dummies"]
    assert len(mos_lines) == 12 + n_dum

    # Dummy LVS marker layer 63 in both .gp.gds and .pp.gds
    gp_cell = read_gds(out_def / "double_tail_comparator.gp.gds").flatten_cell("double_tail_comparator")
    pp_cell = read_gds(out_def / "double_tail_comparator.pp.gds").flatten_cell("double_tail_comparator")
    assert sum(1 for p in gp_cell.polygons if p.layer == 63) == n_dum
    assert sum(1 for p in pp_cell.polygons if p.layer == 63) == n_dum

    # Opt-in --shield-nets clk must record forced_shield_nets
    out_sh = tmp_path / "optin_shield"
    rc_sh = main(
        [
            "--techfile", str(INPUTS_DIR / "lef.json"),
            "--paramfile", str(INPUTS_DIR / "allconfig.json"),
            "--netlist", str(INPUTS_DIR / "topology_clean.sp"),
            "--pcelldir", str(INPUTS_DIR / "pcells"),
            "--multi_sym", str(INPUTS_DIR / "multi_symmetric_group.json"),
            "--sym_net", str(INPUTS_DIR / "symmetric_net.json"),
            "--top_cell", "double_tail_comparator",
            "--result", str(out_sh),
            "--mode", "compact",
            "--cluster-mode", "parametric",
            "--shield-nets", "clk",
            "--seed", "20",
        ]
    )
    assert rc_sh == 0
    db_sz_sh = json.loads((out_sh / "db_size_information.json").read_text(encoding="utf-8"))
    assert db_sz_sh["forced_shield_nets"] == ["clk"]

    # Check vbias is never marked as aggressor in calibrated fallback & LLM weights
    ota_sp = tmp_path / "ota_bias.sp"
    ota_sp.write_text(
        "\n".join([
            ".subckt ota_bias VDD VSS inp inn vout vbias",
            "M1 n_mir inp n_tail VSS nch l=65n w=200n nf=2 m=1",
            "M2 vout inn n_tail VSS nch l=65n w=200n nf=2 m=1",
            "M3 n_mir n_mir VDD VDD pch l=65n w=200n nf=2 m=1",
            "M4 vout n_mir VDD VDD pch l=65n w=200n nf=2 m=1",
            "M5 n_tail vbias VSS VSS nch l=65n w=200n nf=2 m=1",
            ".ends ota_bias",
        ]),
        encoding="utf-8",
    )
    db_ota = build_place_hierdb(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=ota_sp,
        cell_gds_dir=tmp_path / "no_pcells",
        top_cell="ota_bias",
        sensitivity_mode="calibrated",
        llm_cli="off",
    )
    assert db_ota.nets["vbias"].is_aggressor is False


def test_euler_no_clk_sandwich_sweep_channel_and_generalized_transforms(tmp_path: Path) -> None:
    """Verify no clk sandwich, OD-break dummies, sweep-line channel, full env sigs, generalized transforms, and physics formulas."""
    from py_paprika.chain_builder import ChainRow, ChainSlot, generate_candidate_chain_plans
    from py_paprika.cluster_macro import build_generic_n65_active_template, prepare_cluster_pcells
    from py_paprika.db import Box, PlaceInstance, PlaceNet, PlacePin, SymmetryGroupSpec
    from py_paprika.post_place import run_post_placement, synthesize_nwells
    from py_paprika.sa_placer import CompactSAPlacer

    db = build_place_hierdb(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=INPUTS_DIR / "allconfig.json",
        netlist=INPUTS_DIR / "topology_clean.sp",
        cell_gds_dir=INPUTS_DIR / "pcells",
        top_cell="double_tail_comparator",
        multi_sym_json=INPUTS_DIR / "multi_symmetric_group.json",
        sym_net_json=INPUTS_DIR / "symmetric_net.json",
        sensitivity_mode="calibrated",
    )
    db.cluster_mode = "parametric"
    prepare_cluster_pcells(db, tmp_path / "pcells_c", cluster_mode="parametric")
    plans = generate_candidate_chain_plans(db)
    assert len(plans) >= 2

    # 1. No aggressor single (MT1/MT2) sandwiched between ANY symmetric pair; OD breaks flanked by dummies
    for pl in plans:
        for row in pl.rows:
            names = [s.name for s in row.slots]
            assert "MT1" not in names or len([s for s in row.slots if not s.is_dummy]) == 1
            assert "MT2" not in names or len([s for s in row.slots if not s.is_dummy]) == 1
            for k in range(len(row.slots) - 1):
                sa, sb = row.slots[k], row.slots[k + 1]
                if (not sa.is_dummy) and (not sb.is_dummy):
                    assert row.abut_flags[k] is True

    # 2. Sweep-line channel gap counts same-side crossing nets and has no min(5, ...) cap
    placer = CompactSAPlacer(db, origin_nm=1000, seed=20)
    # Build two synthetic rows with 7 overlapping crossing nets (all on left side) -> must exceed 5 tracks
    n_dummy_tmpl = db.instances["M1"].template
    assert n_dummy_tmpl is not None
    r_bot = ChainRow(polarity=-1, slots=[ChainSlot("M1", False, -1, "a", "a", 0, 0, n_dummy_tmpl), ChainSlot("M2", False, -1, "a", "a", 0, 1, n_dummy_tmpl)])
    r_top = ChainRow(polarity=1, slots=[ChainSlot("M3", False, 1, "b", "b", 180, 0, n_dummy_tmpl), ChainSlot("M4", False, 1, "b", "b", 180, 1, n_dummy_tmpl)])
    # Temporarily add 6 extra overlapping crossing nets between M1/M2 and M3/M4
    m1_pins = [p for p in db.instances["M1"].pin_indices]
    m3_pins = [p for p in db.instances["M3"].pin_indices]
    for k in range(6):
        db.nets[f"__syn_cross_{k}"] = PlaceNet(name=f"__syn_cross_{k}", pin_indices=[m1_pins[0], m3_pins[0]], weight_c=8.0)
    gap_many = placer._compute_row_channel_gap([r_bot], [r_top], slot_cx_map={"M1": -1200, "M2": 1200, "M3": -800, "M4": 800})
    for k in range(6):
        del db.nets[f"__syn_cross_{k}"]
    # 7+ concurrent tracks * 220 + 120 - 200 >= 1460nm (> capped 5-track 700nm!)
    assert gap_many >= 1200

    # 3. Full DeviceEnvSignature fields & exact RUDY k_rudy_by_agg
    placer.run()
    run_post_placement(db)
    sigs = compute_all_env_signatures(db, well_bounds=synthesize_nwells(db))
    m1_sig = sigs["M1"]
    assert 0.0 <= m1_sig.m1_m2_coverage[0] <= 1.0 and 0.0 <= m1_sig.m1_m2_coverage[1] <= 1.0
    assert m1_sig.m1_m2_coverage[0] > 0.0
    assert sum(m1_sig.terminal_contacts) == m1_sig.contact_count and m1_sig.contact_count > 0
    assert all(0 <= d <= 3000 for d in m1_sig.wpe_distances)
    _, _, _, k_by_agg = placer._compute_net_parasitics_full()
    assert any(len(v) > 0 for v in k_by_agg.values())

    # 4. Dynamic BSIM4 w parsing & nf=1 symmetric S/D abutment savings
    db_w = PlaceHierDB(top_cell="w_test", rules=db.rules, shared_cfg=db.shared_cfg, place_cfg=db.place_cfg)
    db_w.nets = {"n_s": PlaceNet(name="n_s"), "n_d": PlaceNet(name="n_d"), "VSS": PlaceNet(name="VSS", is_ground=True)}
    t_nf1_200 = build_generic_n65_active_template("X1", "nch", db.rules, is_pmos=False, nf=1, w_nm=200)
    t_nf1_400 = build_generic_n65_active_template("X2", "nch", db.rules, is_pmos=False, nf=1, w_nm=400)
    db_w.instances["X1"] = PlaceInstance(idx=1, hier_name="w_test_X1", instance_name="X1", subckt_name="w_test", model_name="nch", ports_by_index=[("D", "n_d"), ("G", "VSS"), ("S", "n_s"), ("B", "VSS")], params={"w": "200n", "nf": "1"}, template=t_nf1_200)
    cj_200 = compute_bsim4_net_junction_cap_ff(db_w)
    db_w.instances["X1"].params["w"] = "0.4u"
    db_w.instances["X1"].template = t_nf1_400
    cj_400 = compute_bsim4_net_junction_cap_ff(db_w)
    assert cj_400["n_d"] > cj_200["n_d"] * 1.5
    # Abutting nf=1 on both S and D reduces BOTH n_s and n_d symmetrically!
    db_w.instances["XL"] = PlaceInstance(idx=2, hier_name="w_test_XL", instance_name="XL", subckt_name="w_test", model_name="nch", ports_by_index=[("D", "VSS"), ("G", "VSS"), ("S", "n_s"), ("B", "VSS")], params={"w": "400n", "nf": "2"}, template=t_nf1_400)
    db_w.instances["XR"] = PlaceInstance(idx=3, hier_name="w_test_XR", instance_name="XR", subckt_name="w_test", model_name="nch", ports_by_index=[("D", "VSS"), ("G", "VSS"), ("S", "n_d"), ("B", "VSS")], params={"w": "400n", "nf": "2"}, template=t_nf1_400)
    cj_nf1_no_abut = compute_bsim4_net_junction_cap_ff(db_w)
    db_w.abutment_pairs = [("XL", "X1"), ("X1", "XR")]
    cj_nf1_abut = compute_bsim4_net_junction_cap_ff(db_w)
    assert cj_nf1_abut["n_s"] < cj_nf1_no_abut["n_s"]
    assert cj_nf1_abut["n_d"] < cj_nf1_no_abut["n_d"]

    # 5. Generalized PairTransform (`translation` and `central`) 0-nm verification & D_env == 0
    for ttype in ("translation", "central"):
        db_t = PlaceHierDB(top_cell=f"tf_{ttype}", rules=db.rules, shared_cfg=db.shared_cfg, place_cfg=db.place_cfg)
        db_t.cluster_mode = "parametric"
        db_t.nets = {"VDD": PlaceNet(name="VDD", is_power=True, is_io=True), "VSS": PlaceNet(name="VSS", is_ground=True, is_io=True), "g1": PlaceNet(name="g1"), "g2": PlaceNet(name="g2"), "d1": PlaceNet(name="d1"), "d2": PlaceNet(name="d2")}
        t_n = build_generic_n65_active_template("MA", "nch", db.rules, is_pmos=False, nf=2, w_nm=200)
        ma = PlaceInstance(idx=1, hier_name="t_MA", instance_name="MA", subckt_name=db_t.top_cell, model_name="nch", ports_by_index=[("D", "d1"), ("G", "g1"), ("S", "VSS"), ("B", "VSS")], params={"w": "200n", "nf": "2"}, x=1000, y=1000, rotate_time=0, mirror_flag=0, template=t_n, variants=[t_n])
        mb = PlaceInstance(idx=2, hier_name="t_MB", instance_name="MB", subckt_name=db_t.top_cell, model_name="nch", ports_by_index=[("D", "d2"), ("G", "g2"), ("S", "VSS"), ("B", "VSS")], params={"w": "200n", "nf": "2"}, x=1000 if ttype == "translation" else 2200, y=2400, rotate_time=0 if ttype == "translation" else 180, mirror_flag=0, template=t_n, variants=[t_n])
        pidx = 1
        for inst in (ma, mb):
            for ti, (pl, nn) in enumerate(inst.ports_by_index):
                pin = PlacePin(idx=pidx, name=f"{inst.hier_name}_{ti}", net_name=nn, instance_name=inst.instance_name, port_name=pl, term_index=ti, raw_boxes=list(t_n.port_shapes_raw.get(pl, [])))
                db_t.pins[pidx] = pin
                inst.pin_indices.append(pidx)
                db_t.nets[nn].pin_indices.append(pidx)
                pidx += 1
            db_t.instances[inst.instance_name] = inst
        db_t.symmetry_groups = [SymmetryGroupSpec(group_name="g1", pairs=[("MA", "MB")], normals=[])]
        tf_obj = infer_pair_transform(ma, mb, axis_x=0)
        assert tf_obj.transform_type == ttype
        db_t.pair_transforms["MA:MB"] = {
            "left_inst": tf_obj.left_inst, "right_inst": tf_obj.right_inst,
            "transform_type": tf_obj.transform_type, "axis_x": tf_obj.axis_x,
            "axis_y": tf_obj.axis_y, "dx": tf_obj.dx, "dy": tf_obj.dy,
        }
        run_post_placement(db_t)
        gp_t, pp_t = tmp_path / f"{ttype}.gp.gds", tmp_path / f"{ttype}.pp.gds"
        write_gds(build_gp_gds_library(db_t), gp_t)
        write_gds(build_pp_gds_library(db_t), pp_t)
        ver_t = verify_placement_gds(db_t, gp_t, pp_t)
        assert ver_t.all_sym_pairs_mirrored is True
        assert ver_t.max_sym_port_error_nm == 0
        assert ver_t.d_env_zero_legal is True

