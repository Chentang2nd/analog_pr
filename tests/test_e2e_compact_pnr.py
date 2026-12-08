"""Full dual-engine (py_paprika + py_sageroute) end-to-end closed-loop & multi-topology tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
PAPRIKA_SRC = ROOT_DIR / "py_paprika" / "src"
SAGEROUTE_SRC = ROOT_DIR / "py_sageroute" / "src"
INPUTS_DIR = ROOT_DIR / "inputs"

for p in (str(PAPRIKA_SRC), str(SAGEROUTE_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from py_paprika import run_placement_pipeline  # noqa: E402
from py_sageroute.cli import run_pipeline as run_routing_pipeline  # noqa: E402


def _make_circuit_config(out_path: Path, ports: list[str]) -> Path:
    base_cfg = json.loads((INPUTS_DIR / "allconfig.json").read_text(encoding="utf-8"))
    base_cfg["lvs_pins"] = list(ports)
    out_path.write_text(json.dumps(base_cfg, indent=2), encoding="utf-8")
    return out_path


def _run_closed_loop(
    *,
    work_dir: Path,
    netlist: Path,
    top_cell: str,
    cell_gds_dir: Path,
    cluster_mode: str = "parametric",
    config_json: Optional[Path] = None,
    sym_group_json: Optional[Path] = None,
    sym_net_json: Optional[Path] = None,
    symmetry_json: Optional[Path] = None,
    stdcell_json: Optional[Path] = None,
    placepr_json: Optional[Path] = None,
    sensitive_keepout: bool = False,
    llm_cli: str = "auto",
    shield_nets: Optional[list[str]] = None,
) -> tuple[dict, dict]:
    place_dir = work_dir / "place"
    route_dir = work_dir / "route"
    cfg_path = config_json if config_json is not None else (INPUTS_DIR / "allconfig.json")

    place_sum = run_placement_pipeline(
        tech_json=INPUTS_DIR / "lef.json",
        config_json=cfg_path,
        placepr_json=placepr_json,
        netlist=netlist,
        cell_gds_dir=cell_gds_dir,
        multi_sym_json=sym_group_json,
        symmetry_json=symmetry_json,
        sym_net_json=sym_net_json,
        stdcell_json=stdcell_json,
        top_cell=top_cell,
        output_dir=place_dir,
        mode="compact",
        cluster_mode=cluster_mode,
        neighbor_completion="od_break_dummy",
        seed=20,
        llm_cli=llm_cli,
        shield_nets=shield_nets,
    )

    argv = [
        "--tech_json", str(INPUTS_DIR / "lef.json"),
        "--config_json", str(cfg_path),
        "--netlist", str(netlist),
        "--cell_gds_dir", str(cell_gds_dir),
        "--pp_gds", str(place_dir / f"{top_cell}.pp.gds"),
        "--gp_gds", str(place_dir / f"{top_cell}.gp.gds"),
        "--placement_json", str(place_dir / "db_size_information.json"),
        "--pp_json", str(place_dir / "pp.json"),
        "--top_cell", top_cell,
        "--rule-mode", "pdk-accurate",
        "--match-mode", "electrical-coupled",
        "--llm-cli", llm_cli,
        "--output_dir", str(route_dir),
    ]
    if sym_group_json is not None:
        argv.extend(["--sym_group_json", str(sym_group_json)])
    if sym_net_json is not None:
        argv.extend(["--sym_net_json", str(sym_net_json)])
    if symmetry_json is not None:
        argv.extend(["--symmetry_json", str(symmetry_json)])
    if stdcell_json is not None:
        argv.extend(["--stdcell_json", str(stdcell_json)])
    if sensitive_keepout:
        argv.append("--sensitive-keepout")
    if shield_nets:
        argv.extend(["--shield-nets", *shield_nets])

    route_sum = run_routing_pipeline(argv)
    return place_sum, route_sum


def _assert_dtc_v2_contracts(work_dir: Path, place_sum: dict, route_sum: dict) -> None:
    place_dir = work_dir / "place"
    route_dir = work_dir / "route"

    llm_weights_path = place_dir / "llm_net_weights.json"
    lvs_sp_path = place_dir / "double_tail_comparator.lvs.sp"
    db_size_path = place_dir / "db_size_information.json"
    wires_json_path = route_dir / "double_tail_comparator.route_wires.json"
    assert llm_weights_path.is_file()
    assert lvs_sp_path.is_file()
    assert db_size_path.is_file()
    assert wires_json_path.is_file()

    db_sz = json.loads(db_size_path.read_text(encoding="utf-8"))
    assert "net_weights" in db_sz and len(db_sz["net_weights"]) >= 12
    assert db_sz["forced_shield_nets"] == []
    assert route_sum["forced_shield_nets"] == []

    # LVS SPICE netlist must match 1:1 with active + dummy MOS count in layout
    mos_lines = [
        ln for ln in lvs_sp_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith(("*", "."))
    ]
    assert len(mos_lines) == place_sum["total_instances"] + len(db_sz["dummy_instances"])

    # LLM net weights propagated to route_sum["net_records"]
    nr = route_sum["net_records"]
    for out_net in ("voutp", "voutn"):
        assert nr[out_net]["weight_c"] >= 8.0
        assert nr[out_net]["weight_r"] >= 7.0
        assert nr[out_net]["is_aggressor"] is False
    for clk_net in ("clk", "clkb"):
        assert nr[clk_net]["is_aggressor"] is True
    assert nr["VSS"]["weight_c"] == 0.0
    assert nr["VSS"]["weight_r"] == 0.0
    assert nr["VSS"]["is_aggressor"] is False

    # Default unshielded mode must not inject gratuitous VSS M3 shielding corridors
    wires_json = json.loads(wires_json_path.read_text(encoding="utf-8"))
    vss_m3_wires = [w for w in wires_json["nets"]["VSS"]["wires"] if w["layer"] == "M3"]
    assert vss_m3_wires == []

    # DRC (including min_width & VIA5 >= 80nm enclosure)
    drc_ver = route_sum["drc_verification"]
    assert drc_ver["drc_clean"] is True
    assert drc_ver["violation_count"] == 0
    assert "M6" in drc_ver["checked_metals"]
    assert "VIA5" in drc_ver["checked_vias"]

    # Electrical & matching signoff
    em = route_sum["electrical_and_matching_verification"]
    assert em["all_pairs_matched"] is True
    assert len(em["pair_matching"]) >= 2
    for pm in em["pair_matching"]:
        assert pm["delta_r_ohm"] <= 5.0
        assert pm["delta_c_ff"] <= 0.10
        assert pm["delta_k_clk_ff"] <= 0.05
        assert all(v == 0 for v in pm["via_diff_by_layer"].values())
        assert pm["passed"] is True


def test_e2e_double_tail_comparator_mode_a(tmp_path: Path) -> None:
    """Mode A (parametric Euler chains) closed-loop: <36 um^2 (>7x compaction), 0 DRC, electrical matching."""
    work_dir = tmp_path / "dtc_mode_a"
    place_sum, route_sum = _run_closed_loop(
        work_dir=work_dir,
        netlist=INPUTS_DIR / "topology_clean.sp",
        top_cell="double_tail_comparator",
        cell_gds_dir=INPUTS_DIR / "pcells",
        cluster_mode="parametric",
        sym_group_json=INPUTS_DIR / "multi_symmetric_group.json",
        sym_net_json=INPUTS_DIR / "symmetric_net.json",
        symmetry_json=INPUTS_DIR / "symmetry.json",
        stdcell_json=INPUTS_DIR / "stdcell.json",
        placepr_json=INPUTS_DIR / "placepr.json",
        sensitive_keepout=True,
    )

    assert place_sum["total_area_with_ring_um2"] < 36.0
    assert 244.44 / place_sum["total_area_with_ring_um2"] > 6.5
    pv = place_sum["verification"]
    assert pv["max_d_env"] == 0.0
    assert pv["vertical_gates_only"] is True
    assert pv["nwell_pickup_legal"] is True
    assert pv["no_sb_mismatch_shorts"] is True
    assert pv["m6_via5_drc_legal"] is True

    assert route_sum["multi_pin_nets_routed"] == route_sum["multi_pin_nets_total"] == 9
    iv = route_sum["independent_geometric_verification"]
    assert iv["all_multi_pin_nets_connected"] is True
    assert iv["zero_inter_net_shorts"] is True
    assert iv["all_lvs_ports_labeled"] is True
    _assert_dtc_v2_contracts(work_dir, place_sum, route_sum)


def test_e2e_double_tail_comparator_mode_b(tmp_path: Path) -> None:
    """Mode B (fixed-pcell-tight) closed-loop: <75 um^2, 0 DRC, 0 shorts, matched pairs."""
    work_dir = tmp_path / "dtc_mode_b"
    place_sum, route_sum = _run_closed_loop(
        work_dir=work_dir,
        netlist=INPUTS_DIR / "topology_clean.sp",
        top_cell="double_tail_comparator",
        cell_gds_dir=INPUTS_DIR / "pcells",
        cluster_mode="fixed-pcell-tight",
        sym_group_json=INPUTS_DIR / "multi_symmetric_group.json",
        sym_net_json=INPUTS_DIR / "symmetric_net.json",
        symmetry_json=INPUTS_DIR / "symmetry.json",
        stdcell_json=INPUTS_DIR / "stdcell.json",
        placepr_json=INPUTS_DIR / "placepr.json",
        sensitive_keepout=True,
    )

    assert place_sum["total_area_with_ring_um2"] < 75.0
    assert place_sum["verification"]["max_d_env"] == 0.0
    assert route_sum["multi_pin_nets_routed"] == route_sum["multi_pin_nets_total"] == 9
    iv = route_sum["independent_geometric_verification"]
    assert iv["all_multi_pin_nets_connected"] is True
    assert iv["zero_inter_net_shorts"] is True
    assert iv["all_lvs_ports_labeled"] is True
    _assert_dtc_v2_contracts(work_dir, place_sum, route_sum)


def test_e2e_forced_shield_opt_in_vs_default(tmp_path: Path) -> None:
    """Verify forced VSS shielding only activates when explicitly requested via --shield-nets."""
    def_dir = tmp_path / "default_unshielded"
    sh_dir = tmp_path / "opt_in_shield_voutp"

    _, route_def = _run_closed_loop(
        work_dir=def_dir,
        netlist=INPUTS_DIR / "topology_clean.sp",
        top_cell="double_tail_comparator",
        cell_gds_dir=INPUTS_DIR / "pcells",
        cluster_mode="fixed-pcell-tight",
        sym_group_json=INPUTS_DIR / "multi_symmetric_group.json",
        sym_net_json=INPUTS_DIR / "symmetric_net.json",
        symmetry_json=INPUTS_DIR / "symmetry.json",
        stdcell_json=INPUTS_DIR / "stdcell.json",
        placepr_json=INPUTS_DIR / "placepr.json",
        sensitive_keepout=True,
        shield_nets=None,
    )
    _, route_sh = _run_closed_loop(
        work_dir=sh_dir,
        netlist=INPUTS_DIR / "topology_clean.sp",
        top_cell="double_tail_comparator",
        cell_gds_dir=INPUTS_DIR / "pcells",
        cluster_mode="fixed-pcell-tight",
        sym_group_json=INPUTS_DIR / "multi_symmetric_group.json",
        sym_net_json=INPUTS_DIR / "symmetric_net.json",
        symmetry_json=INPUTS_DIR / "symmetry.json",
        stdcell_json=INPUTS_DIR / "stdcell.json",
        placepr_json=INPUTS_DIR / "placepr.json",
        sensitive_keepout=True,
        shield_nets=["voutp"],
    )

    db_def = json.loads((def_dir / "place" / "db_size_information.json").read_text(encoding="utf-8"))
    db_sh = json.loads((sh_dir / "place" / "db_size_information.json").read_text(encoding="utf-8"))
    assert db_def["forced_shield_nets"] == []
    assert db_sh["forced_shield_nets"] == ["voutp"]

    wires_def = json.loads((def_dir / "route" / "double_tail_comparator.route_wires.json").read_text(encoding="utf-8"))
    wires_sh = json.loads((sh_dir / "route" / "double_tail_comparator.route_wires.json").read_text(encoding="utf-8"))
    vss_m3_def = [w for w in wires_def["nets"]["VSS"]["wires"] if w["layer"] == "M3"]
    vss_m3_sh = [w for w in wires_sh["nets"]["VSS"]["wires"] if w["layer"] == "M3"]
    assert len(vss_m3_def) == 0
    assert len(vss_m3_sh) > 0 or route_sh["net_records"]["VSS"]["wirelength_nm"] > route_def["net_records"]["VSS"]["wirelength_nm"]
    assert route_sh["drc_verification"]["drc_clean"] is True
    assert route_sh["independent_geometric_verification"]["zero_inter_net_shorts"] is True


def test_e2e_generalization_five_t_ota(tmp_path: Path) -> None:
    """Generalization 1: 5-Transistor Differential OTA (asymmetric current-mirror load)."""
    sp_path = tmp_path / "ota5t.sp"
    sp_path.write_text(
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
    sym_g = tmp_path / "ota_sym.json"
    sym_g.write_text(
        json.dumps({"ota5t": {"group1": {"symmetric_gruop": {"M1": "M2", "M3": "M4"}, "normal": ["M5"]}}}),
        encoding="utf-8",
    )
    sym_n = tmp_path / "ota_snet.json"
    sym_n.write_text(json.dumps({"symmetry_nets": [["inp", "inn"], ["n_mir", "vout"]]}), encoding="utf-8")
    cfg_ota = _make_circuit_config(tmp_path / "ota_cfg.json", ["VDD", "VSS", "inp", "inn", "vout", "vbias"])

    place_dir = tmp_path / "ota5t_run" / "place"
    place_sum, route_sum = _run_closed_loop(
        work_dir=tmp_path / "ota5t_run",
        netlist=sp_path,
        top_cell="ota5t",
        cell_gds_dir=tmp_path / "empty_pcells",
        cluster_mode="parametric",
        config_json=cfg_ota,
        sym_group_json=sym_g,
        sym_net_json=sym_n,
    )

    assert place_sum["verification"]["d_env_zero_legal"] is True
    assert place_sum["verification"]["nwell_pickup_legal"] is True
    assert route_sum["multi_pin_nets_routed"] == route_sum["multi_pin_nets_total"]
    iv = route_sum["independent_geometric_verification"]
    assert iv["all_multi_pin_nets_connected"] is True
    assert iv["zero_inter_net_shorts"] is True
    assert iv["all_lvs_ports_labeled"] is True
    assert route_sum["drc_verification"]["drc_clean"] is True
    # Static DC bias net `vbias` must NEVER be misclassified as a clock/switching aggressor
    assert route_sum["net_records"]["vbias"]["is_aggressor"] is False
    ota_llm = json.loads((place_dir / "llm_net_weights.json").read_text(encoding="utf-8"))
    assert ota_llm["nets"]["vbias"]["is_aggressor"] is False


def test_e2e_generalization_cross_coupled_latch(tmp_path: Path) -> None:
    """Generalization 2: Standalone Cross-Coupled Regenerative Latch."""
    sp_path = tmp_path / "regen_latch.sp"
    sp_path.write_text(
        "\n".join(
            [
                ".subckt regen_latch VDD VSS qp qn en",
                "MN1 qp qn tail VSS nch l=65n w=200n nf=2 m=1",
                "MN2 qn qp tail VSS nch l=65n w=200n nf=2 m=1",
                "MP1 qp qn VDD VDD pch l=65n w=200n nf=2 m=1",
                "MP2 qn qp VDD VDD pch l=65n w=200n nf=2 m=1",
                "MNT tail en VSS VSS nch l=65n w=200n nf=2 m=1",
                ".ends regen_latch",
            ]
        ),
        encoding="utf-8",
    )
    sym_g = tmp_path / "latch_sym.json"
    sym_g.write_text(
        json.dumps({"regen_latch": {"group1": {"symmetric_gruop": {"MN1": "MN2", "MP1": "MP2"}, "normal": ["MNT"]}}}),
        encoding="utf-8",
    )
    sym_n = tmp_path / "latch_snet.json"
    sym_n.write_text(json.dumps({"symmetry_nets": [["qp", "qn"]]}), encoding="utf-8")
    cfg_latch = _make_circuit_config(tmp_path / "latch_cfg.json", ["VDD", "VSS", "qp", "qn", "en"])

    place_sum, route_sum = _run_closed_loop(
        work_dir=tmp_path / "latch_run",
        netlist=sp_path,
        top_cell="regen_latch",
        cell_gds_dir=tmp_path / "empty_pcells",
        cluster_mode="parametric",
        config_json=cfg_latch,
        sym_group_json=sym_g,
        sym_net_json=sym_n,
    )

    assert place_sum["verification"]["d_env_zero_legal"] is True
    assert route_sum["multi_pin_nets_routed"] == route_sum["multi_pin_nets_total"]
    iv = route_sum["independent_geometric_verification"]
    assert iv["all_multi_pin_nets_connected"] is True
    assert iv["zero_inter_net_shorts"] is True
    assert route_sum["drc_verification"]["drc_clean"] is True
    em = route_sum["electrical_and_matching_verification"]
    assert em["all_pairs_matched"] is True
    assert route_sum["net_records"]["qp"]["via_count"] == route_sum["net_records"]["qn"]["via_count"]


def test_e2e_generalization_ring_oscillator_no_mirror_axis(tmp_path: Path) -> None:
    """Generalization 3: 3-Stage Ring Oscillator (no global mirror axis, continuous Euler chains)."""
    sp_path = tmp_path / "ring_osc3.sp"
    sp_path.write_text(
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

    cfg_ro = _make_circuit_config(tmp_path / "ro_cfg.json", ["VDD", "VSS", "n0", "n1", "n2"])

    place_sum, route_sum = _run_closed_loop(
        work_dir=tmp_path / "ro_run",
        netlist=sp_path,
        top_cell="ring_osc3",
        cell_gds_dir=tmp_path / "empty_pcells",
        cluster_mode="parametric",
        config_json=cfg_ro,
    )

    assert place_sum["verification"]["nwell_pickup_legal"] is True
    assert place_sum["verification"]["vertical_gates_only"] is True
    assert route_sum["multi_pin_nets_routed"] == route_sum["multi_pin_nets_total"]
    iv = route_sum["independent_geometric_verification"]
    assert iv["all_multi_pin_nets_connected"] is True
    assert iv["zero_inter_net_shorts"] is True
    assert iv["all_lvs_ports_labeled"] is True
    assert route_sum["drc_verification"]["drc_clean"] is True
