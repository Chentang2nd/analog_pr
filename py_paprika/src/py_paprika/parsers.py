"""Parsers for LEF/tech JSON, SA/router config, PlacePR config, SPICE netlists, symmetry specs, and PCells."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from .db import (
    Box,
    PCellTemplate,
    PlaceHierDB,
    PlaceInstance,
    PlaceNet,
    PlacePRConfig,
    PlacePin,
    PlacementRules,
    SharedConfig,
    SubCktSpec,
    SymmetryGroupSpec,
    compute_net_sensitivity_weights,
)
from .gds_io import read_gds
from .pdk_rules import parse_unified_tech_rules


def _get_ci(raw: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    """Case-tolerant multi-alias dictionary lookup."""
    for k in keys:
        if k in raw:
            return raw[k]
    lower_map = {str(k).lower(): v for k, v in raw.items()}
    for k in keys:
        if k.lower() in lower_map:
            return lower_map[k.lower()]
    return default


def parse_lef_json(path: str | Path) -> PlacementRules:
    """Parse `lef.json` via `shared_analog_pnr.pdk_rules.parse_unified_tech_rules` in 1-nm DBU."""
    u = parse_unified_tech_rules(path, rule_mode="pdk-accurate")
    return PlacementRules(
        unit_r=u.unit_r,
        unit_n=u.unit_n,
        mfg_grid_nm=u.mfg_grid_nm,
        nw_od_nm=u.nw_od_nm,
        np_od_nm=u.np_od_nm,
        od_w_nm=u.od_w_nm,
        w_via_nm=u.w_via_nm,
        sp_via_nm=u.sp_via_nm,
        en_via_nm=u.en_via_nm,
        layer_map=dict(u.layer_map),
        gds_to_layer=dict(u.gds_to_layer),
        layer_datatype=dict(u.layer_datatype),
        min_width_nm=dict(u.min_width_nm),
        spacing_nm={k: dict(v) for k, v in u.spacing_nm.items()},
        text_layers=list(u.text_layers),
        pmos_models=list(u.pmos_models) if u.pmos_models else ["pch"],
        nmos_models=list(u.nmos_models) if u.nmos_models else ["nch"],
        cap_models=list(u.cap_models),
        res_models=list(u.res_models),
        routing_metals=list(u.routing_metals),
        routing_vias=list(u.routing_vias),
        via_rules=dict(u.via_rules),
        prl_rules_nm={k: list(v) for k, v in u.prl_rules_nm.items()},
        prl_single_rules_nm=dict(u.prl_single_rules_nm),
        eol_rules_nm=dict(u.eol_rules_nm),
        rule_mode=u.rule_mode,
    )


def _parse_shield_nets_val(raw_val: Any) -> List[str]:
    if not raw_val:
        return []
    if isinstance(raw_val, str):
        return [x.strip() for x in raw_val.split(",") if x.strip()]
    if isinstance(raw_val, (list, tuple, set)):
        return [str(x).strip() for x in raw_val if str(x).strip()]
    return []


def parse_dummy_lvs_marker(raw_val: Any) -> Optional[Tuple[int, int]]:
    """Parse optional dummy LVS marker layer spec (`'63:0'`, `'63'`, or `[63, 0]`)."""
    if raw_val is None or raw_val == "":
        return None
    if isinstance(raw_val, (list, tuple)) and len(raw_val) >= 1:
        lay = int(raw_val[0])
        dt = int(raw_val[1]) if len(raw_val) >= 2 else 0
        return (lay, dt)
    s = str(raw_val).strip()
    if not s:
        return None
    if ":" in s:
        a, b = s.split(":", 1)
        return (int(a.strip()), int(b.strip()))
    return (int(s), 0)


def parse_allconfig_json(path: str | Path) -> SharedConfig:
    """Parse `allconfig.json` SA and shared layout parameters."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    sa_actions_raw = _get_ci(raw, "sa_actions", default=[2, 4, 6, 7])
    sa_actions = [int(a) for a in sa_actions_raw] if isinstance(sa_actions_raw, list) else [2, 4, 6, 7]
    return SharedConfig(
        sa_actions=sa_actions,
        sa_initial_T=float(_get_ci(raw, "sa_initial_T", default=100.0)),
        sa_min_T=float(_get_ci(raw, "sa_min_T", default=0.3)),
        sa_cooling_rate=float(_get_ci(raw, "sa_cooling_rate", default=0.3)),
        sa_moves_per_T_factor=int(_get_ci(raw, "sa_moves_per_T_factor", default=2)),
        sa_seed=int(_get_ci(raw, "sa_seed", default=20)),
        symisland_is_vertical=bool(_get_ci(raw, "symisland_is_Vertical", "symisland_is_vertical", default=True)),
        guard_ring_margin=int(_get_ci(raw, "guard_ring_margin", "guard_ring", default=2000)),
        route_magnitude=int(_get_ci(raw, "route_magnitude", default=200)),
        grid_step=int(_get_ci(raw, "gridStep", "grid_step", default=200)),
        big_grid_step=int(_get_ci(raw, "bigGridStep", "biggridStep", default=1000)),
        wire_width=int(_get_ci(raw, "wireWidth", "wire_width", default=240)),
        power_wire_width=int(_get_ci(raw, "powerwireWidth", "power_wire_width", default=240)),
        min_spacing=int(_get_ci(raw, "min_spacing", default=1500)),
        rlayer_min=str(_get_ci(raw, "rlayer_min", "rlayerMin", default="M1")),
        rlayer_max=str(_get_ci(raw, "rlayer_max", "rlayerMax", default="M6")),
        gnd_net=str(_get_ci(raw, "gnd", default="VSS")),
        io_nets=[str(x) for x in _get_ci(raw, "io", default=["VDD", "VSS"])],
        lvs_pins=[str(x) for x in _get_ci(raw, "lvs_pins", default=[])],
        technology_node=str(_get_ci(raw, "technology_node", default="T65")),
        min_x=int(_get_ci(raw, "min_x", "minx", default=-30000)),
        min_y=int(_get_ci(raw, "min_y", "miny", default=-30000)),
        max_x=int(_get_ci(raw, "max_x", "maxx", default=60000)),
        max_y=int(_get_ci(raw, "max_y", "maxy", default=60000)),
        shield_nets=_parse_shield_nets_val(_get_ci(raw, "shield_nets", default=[])),
        dummy_lvs_marker=parse_dummy_lvs_marker(_get_ci(raw, "dummy_lvs_marker", default=None)),
        vos_budget_mv=float(_get_ci(raw, "vos_budget_mv", default=2.0)),
        vov_mv=float(_get_ci(raw, "vov_mv", default=100.0)),
    )


def parse_placepr_json(path: Optional[str | Path]) -> PlacePRConfig:
    """Parse `placepr.json` analytical global placement config (gracefully defaulting if absent)."""
    if not path or str(path).strip() == "":
        return PlacePRConfig()
    p = Path(path)
    if not p.is_file():
        return PlacePRConfig()
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return PlacePRConfig()
    return PlacePRConfig(
        maxIters=int(raw.get("maxIters", 200)),
        optimAlg=str(raw.get("optimAlg", "Adam")),
        adamLR=float(raw.get("adamLR", 200.0)),
        adamBeta1=float(raw.get("adamBeta1", 0.9)),
        adamBeta2=float(raw.get("adamBeta2", 0.999)),
        useLSEWL=bool(raw.get("useLSEWL", True)),
        useOverlap=bool(raw.get("useOverlap", True)),
        useHier=bool(raw.get("useHier", False)),
        useSym=bool(raw.get("useSym", True)),
        useSSF=bool(raw.get("useSSF", False)),
        useCluster=bool(raw.get("useCluster", False)),
        useCollinear=bool(raw.get("useCollinear", False)),
        useBoundary=bool(raw.get("useBoundary", False)),
        useArray=bool(raw.get("useArray", False)),
        useHierOVL=bool(raw.get("useHierOVL", False)),
        maxLambda=float(raw.get("maxLambda", 30.0)),
        lambdaStrategy=str(raw.get("lambdaStrategy", "magical")),
        softZeta=float(raw.get("softZeta", 0.98)),
        hardEta=float(raw.get("hardEta", 0.05)),
        thresOBJ=float(raw.get("thresOBJ", 1.0)),
        thresOVL=float(raw.get("thresOVL", 0.05)),
        thresSYM=float(raw.get("thresSYM", 0.05)),
        updateInterval=max(1, int(raw.get("updateInterval", 3))),
        initWLGamma=float(raw.get("initWLGamma", 1.0)),
        initOVLGamma=float(raw.get("initOVLGamma", 1.0)),
        ssStrategy=str(raw.get("ssStrategy", "linesearch")),
        lsRule=str(raw.get("lsRule", "Armijo")),
        initAlpha=float(raw.get("initAlpha", 100.0)),
        multipAlpha=float(raw.get("multipAlpha", 0.5)),
        minAlpha=float(raw.get("minAlpha", 0.1)),
        lsConst1=float(raw.get("lsConst1", 0.8)),
        dspacing=int(raw.get("dspacing", 2000)),
        cspacing=int(raw.get("cspacing", 2000)),
        pmos_expansion=int(raw.get("pmos_expansion", 160)),
    )


def parse_spice_netlist(path: str | Path) -> Tuple[Dict[str, SubCktSpec], Dict[str, List[Dict[str, object]]]]:
    """Parse SPICE `.subckt ... .ends` blocks with `+` line continuations and prefix normalization."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    logical_lines: List[str] = []
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("*"):
            continue
        if stripped.startswith("+") and logical_lines:
            logical_lines[-1] = logical_lines[-1] + " " + stripped[1:].strip()
        else:
            logical_lines.append(stripped)

    subckts: Dict[str, SubCktSpec] = {}
    raw_insts: Dict[str, List[Dict[str, object]]] = {}
    cur_sub: Optional[SubCktSpec] = None

    for line in logical_lines:
        low = line.lower()
        if low.startswith(".subckt"):
            tokens = line.split()
            if len(tokens) < 2:
                continue
            name = tokens[1]
            ports = tokens[2:]
            cur_sub = SubCktSpec(name=name, ports=ports)
            subckts[name] = cur_sub
            raw_insts[name] = []
        elif low.startswith(".ends"):
            cur_sub = None
        elif cur_sub is not None:
            tokens = line.split()
            if not tokens:
                continue
            raw_dev_name = tokens[0]
            param_tokens = [t for t in tokens[1:] if "=" in t]
            conn_tokens = [t for t in tokens[1:] if "=" not in t]
            params: Dict[str, str] = {}
            for pt in param_tokens:
                k, v = pt.split("=", 1)
                params[k] = v
            if len(conn_tokens) < 2:
                continue
            model_name = conn_tokens[-1]
            net_conns = conn_tokens[:-1]

            if raw_dev_name.upper().startswith("MM") and len(raw_dev_name) > 2:
                inst_name = raw_dev_name[1:]
            elif raw_dev_name.upper().startswith("XX") and len(raw_dev_name) > 2:
                inst_name = raw_dev_name[1:]
            else:
                inst_name = raw_dev_name

            if len(net_conns) == 4:
                port_labels = ["D", "G", "S", "B"]
            elif len(net_conns) == 2:
                port_labels = ["PLUS", "MINUS"]
            elif model_name in subckts:
                port_labels = list(subckts[model_name].ports[: len(net_conns)])
            else:
                port_labels = [f"P{i}" for i in range(len(net_conns))]

            cur_sub.instance_names.append(inst_name)
            raw_insts[cur_sub.name].append(
                {
                    "inst_name": inst_name,
                    "model_name": model_name,
                    "nets": net_conns,
                    "port_labels": port_labels,
                    "params": params,
                }
            )
    return subckts, raw_insts


def validate_placement_pr(
    multi_symmetric_group: Dict[str, Any],
    netlist_text: str,
    pmos_models: Sequence[str] = ("pch",),
    nmos_models: Sequence[str] = ("nch",),
) -> Dict[str, Any]:
    """Validate PANDA placement PR constraint: all `pch` instances must be grouped (`placement_pr_check.py`)."""
    pch_set: Set[str] = set()
    nch_set: Set[str] = set()
    pmos_low = {m.lower() for m in pmos_models}
    nmos_low = {m.lower() for m in nmos_models}

    logical_lines: List[str] = []
    for raw_line in netlist_text.splitlines():
        s = raw_line.strip()
        if not s or s.startswith("*"):
            continue
        if s.startswith("+") and logical_lines:
            logical_lines[-1] = logical_lines[-1] + " " + s[1:].strip()
        else:
            logical_lines.append(s)

    for line in logical_lines:
        if line.startswith("."):
            continue
        tokens = line.split()
        if len(tokens) < 6:
            continue
        raw_inst = tokens[0]
        if not re.match(r"^[Mm]\S+", raw_inst):
            continue
        inst = raw_inst[1:] if raw_inst.upper().startswith("MM") and len(raw_inst) > 2 else raw_inst
        conn_tokens = [t for t in tokens[1:] if "=" not in t]
        model = conn_tokens[-1].lower() if conn_tokens else ""
        if model in pmos_low or any("pch" in tok.lower() for tok in tokens[1:]):
            pch_set.add(inst)
        elif model in nmos_low or any("nch" in tok.lower() for tok in tokens[1:]):
            nch_set.add(inst)

    grouped: Set[str] = set()
    if isinstance(multi_symmetric_group, dict):
        for top_payload in multi_symmetric_group.values():
            if not isinstance(top_payload, dict):
                continue
            blocks = (
                [top_payload]
                if ("symmetric_gruop" in top_payload or "symmetric_group" in top_payload)
                else [v for v in top_payload.values() if isinstance(v, dict)]
            )
            for grp_payload in blocks:
                sg = grp_payload.get("symmetric_gruop", grp_payload.get("symmetric_group", {}))
                if isinstance(sg, dict):
                    for left, right in sg.items():
                        grouped.add(str(left))
                        grouped.add(str(right))
                norm = grp_payload.get("normal", [])
                if isinstance(norm, list):
                    for item in norm:
                        grouped.add(str(item))

    missing_pch = sorted(inst for inst in pch_set if inst not in grouped)
    ungrouped_nch = sorted(inst for inst in nch_set if inst not in grouped)
    return {
        "rule": "all pch must be grouped; nch may be ungrouped",
        "pass": len(missing_pch) == 0,
        "missing_pch": missing_pch,
        "ungrouped_nch": ungrouped_nch,
        "pch_count": len(pch_set),
        "nch_count": len(nch_set),
        "grouped_count": len(grouped),
    }


def parse_multi_symmetric_group(
    path: Optional[str | Path],
    top_cell: str,
    valid_instances: Optional[Set[str]] = None,
) -> Tuple[List[SymmetryGroupSpec], Dict[str, Any]]:
    """Parse `multi_symmetric_group.json` supporting BOTH `symmetric_gruop` and `symmetric_group`."""
    if not path or str(path).strip() == "":
        return [], {}
    p = Path(path)
    if not p.is_file():
        return [], {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        return [], {}

    top_blk = raw.get(top_cell)
    if not isinstance(top_blk, dict):
        top_blk = next((v for v in raw.values() if isinstance(v, dict)), {})

    named_blocks: List[Tuple[str, Dict[str, Any]]] = []
    if "symmetric_gruop" in top_blk or "symmetric_group" in top_blk:
        named_blocks.append(("group1", top_blk))
    else:
        for gname, gblk in top_blk.items():
            if isinstance(gblk, dict):
                named_blocks.append((str(gname), gblk))

    specs: List[SymmetryGroupSpec] = []
    seen_insts: Set[str] = set()
    for gname, gblk in named_blocks:
        sg = gblk.get("symmetric_gruop", gblk.get("symmetric_group", {}))
        pairs: List[Tuple[str, str]] = []
        if isinstance(sg, dict):
            for left, right in sg.items():
                ls, rs = str(left), str(right)
                if valid_instances is not None and (ls not in valid_instances or rs not in valid_instances):
                    continue
                if ls in seen_insts or rs in seen_insts:
                    continue
                seen_insts.add(ls)
                seen_insts.add(rs)
                pairs.append((ls, rs))
        normals: List[str] = []
        norm_raw = gblk.get("normal", [])
        if isinstance(norm_raw, list):
            for item in norm_raw:
                ns = str(item)
                if valid_instances is not None and ns not in valid_instances:
                    continue
                if ns in seen_insts:
                    continue
                seen_insts.add(ns)
                normals.append(ns)
        if pairs or normals:
            specs.append(SymmetryGroupSpec(group_name=gname, pairs=pairs, normals=normals))
    return specs, raw


def parse_symmetry_json(path: Optional[str | Path]) -> Dict[str, Any]:
    """Gracefully parse optional `symmetry.json` (handles `''`, `None`, missing file, or `{}`)."""
    if not path or str(path).strip() == "":
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def parse_symmetric_net_json(path: Optional[str | Path]) -> List[Tuple[str, str]]:
    """Gracefully parse optional `symmetric_net.json`."""
    if not path or str(path).strip() == "":
        return []
    p = Path(path)
    if not p.is_file():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    out: List[Tuple[str, str]] = []
    if isinstance(data, dict):
        for pair in data.get("symmetry_nets", []):
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                out.append((str(pair[0]), str(pair[1])))
    return out


def parse_stdcell_json(path: Optional[str | Path]) -> Dict[str, Any]:
    """Gracefully parse optional `stdcell.json`."""
    if not path or str(path).strip() == "":
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def load_pcell_template(
    gds_path: str | Path,
    instance_name: str,
    model_name: str,
    rules: PlacementRules,
) -> PCellTemplate:
    """Load a flattened PCell GDS and bind text port labels (`131 -> 31 M1`) + OD/NW boxes."""
    lib = read_gds(gds_path)
    top = lib.top_cells()[0]
    flat = lib.flatten_cell(top.name)
    bb = flat.bounding_box()
    if bb is None:
        raise ValueError(f"PCell GDS {gds_path} contains no polygons")
    raw_bbox = Box(*bb)

    od_gds = rules.layer_map.get("OD", 6)
    nw_gds = rules.layer_map.get("NW", 3)
    od_boxes: List[Box] = []
    nw_boxes: List[Box] = []
    metal_polys_by_layer: Dict[int, List[Box]] = {}

    for poly in flat.polygons:
        pbox = Box(*poly.bbox)
        if poly.layer == od_gds:
            od_boxes.append(pbox)
        elif poly.layer == nw_gds:
            nw_boxes.append(pbox)
        lname = rules.gds_to_layer.get(poly.layer, "")
        if lname.startswith("M"):
            metal_polys_by_layer.setdefault(poly.layer, []).append(pbox)

    port_shapes_raw: Dict[str, List[Tuple[str, int, Box]]] = {}
    for txt in flat.texts:
        tx, ty = txt.position
        candidate_gds = txt.layer - 100 if (txt.layer - 100) in metal_polys_by_layer else txt.layer
        matched: List[Tuple[str, int, Box]] = []
        if candidate_gds in metal_polys_by_layer:
            lname = rules.gds_to_layer[candidate_gds]
            for mbox in metal_polys_by_layer[candidate_gds]:
                if mbox.contains_point(tx, ty):
                    matched.append((lname, candidate_gds, mbox))
        if not matched:
            for glayer, boxes in metal_polys_by_layer.items():
                lname = rules.gds_to_layer[glayer]
                for mbox in boxes:
                    if mbox.contains_point(tx, ty):
                        matched.append((lname, glayer, mbox))
        lst = port_shapes_raw.setdefault(txt.string, [])
        for item in matched:
            if item not in lst:
                lst.append(item)

    return PCellTemplate(
        cell_name=flat.name,
        instance_name=instance_name,
        model_name=model_name,
        raw_bbox=raw_bbox,
        polygons=flat.polygons,
        texts=flat.texts,
        port_shapes_raw=port_shapes_raw,
        od_boxes_raw=od_boxes,
        nw_boxes_raw=nw_boxes,
    )


def load_pcell_templates(
    pcell_dir: str | Path,
    top_cell: str,
    inst_models: Dict[str, str],
    rules: PlacementRules,
) -> Dict[str, List[PCellTemplate]]:
    """Load PCell template(s) (including any `<top>__<inst>__var*.gds` variants) for each instance."""
    cdir = Path(pcell_dir)
    out: Dict[str, List[PCellTemplate]] = {}
    for inst_name, model_name in inst_models.items():
        variants: List[PCellTemplate] = []
        primary = cdir / f"{top_cell}__{inst_name}.gds"
        alt = cdir / f"{inst_name}.gds"
        if primary.is_file():
            variants.append(load_pcell_template(primary, inst_name, model_name, rules))
        elif alt.is_file():
            variants.append(load_pcell_template(alt, inst_name, model_name, rules))
        # Optional multi-variant aspect-ratio PCells `<top>__<inst>__v*.gds`
        for vf in sorted(cdir.glob(f"{top_cell}__{inst_name}__v*.gds")):
            variants.append(load_pcell_template(vf, inst_name, model_name, rules))
        out[inst_name] = variants
    return out


def infer_top_cell_from_netlist(subckts: Dict[str, SubCktSpec]) -> str:
    """Infer top subcircuit when `--top_cell` is not explicitly passed."""
    if not subckts:
        raise ValueError("No .subckt found in SPICE netlist")
    if len(subckts) == 1:
        return next(iter(subckts.keys()))
    # Top cell is a subckt not instantiated as a model inside another subckt
    return list(subckts.keys())[-1]


def apply_llm_net_weights(
    db: PlaceHierDB,
    *,
    netlist_text: str = "",
    llm_cli: str = "auto",
    net_weights_json: Optional[str | Path] = None,
    refresh_llm_weights: bool = False,
) -> Dict[str, Any]:
    """Resolve `(w_c, w_r, is_aggressor, role, reason)` via `shared_analog_pnr.llm_net_weights` and populate `db.nets`."""
    from shared_analog_pnr.llm_net_weights import (
        DEFAULT_CACHE_DIR,
        DEFAULT_GROUND_NETS,
        DEFAULT_POWER_NETS,
        _build_cache_key,
        _cache_file_path,
        _normalize_nets_map,
        load_net_weights_json,
        resolve_net_weights,
    )

    prefix = f"{db.top_cell}_" if db.top_cell else ""

    def _short(name: str) -> str:
        return name[len(prefix) :] if (prefix and name.startswith(prefix)) else name

    short_nets: Dict[str, List[Tuple[str, str]]] = {}
    for net_name, net in db.nets.items():
        sname = _short(net_name)
        conns = [
            (db.pins[pidx].instance_name, db.pins[pidx].port_name)
            for pidx in net.pin_indices
            if pidx in db.pins
        ]
        short_nets[sname] = conns

    eff_netlist_text = netlist_text.strip()
    if not eff_netlist_text:
        top_sub = db.subckts.get(db.top_cell)
        ports = " ".join(top_sub.ports) if top_sub and top_sub.ports else " ".join(db.shared_cfg.io_nets)
        lines = [f".subckt {db.top_cell} {ports}".strip()]
        for inst in db.ordered_instances():
            nets_str = " ".join(_short(hn) for _, hn in inst.ports_by_index)
            params_str = " ".join(f"{k}={v}" for k, v in inst.params.items())
            lines.append(f"{inst.instance_name} {nets_str} {inst.model_name} {params_str}".strip())
        lines.append(f".ends {db.top_cell}")
        eff_netlist_text = "\n".join(lines)

    sym_pairs_clean = [(a, b) for a, b in db.all_sym_pairs() if a != b]
    sym_net_clean = [(_short(a), _short(b)) for a, b in db.symmetric_net_pairs]

    io_set = {str(x) for x in db.shared_cfg.io_nets}
    gnd_net = str(db.shared_cfg.gnd_net)
    def_pwr_set = set(DEFAULT_POWER_NETS)
    def_gnd_set = set(DEFAULT_GROUND_NETS)
    extra_pwr = {x for x in io_set if x != gnd_net} - def_pwr_set
    extra_gnd = ({gnd_net} if gnd_net else set()) - def_gnd_set
    pwr_arg = (def_pwr_set | extra_pwr) if extra_pwr else None
    gnd_arg = (def_gnd_set | extra_gnd) if extra_gnd else None

    resolved = resolve_net_weights(
        netlist_text=eff_netlist_text,
        top_cell=db.top_cell,
        nets=short_nets,
        sym_pairs=sym_pairs_clean,
        sym_net_pairs=sym_net_clean,
        power_nets=pwr_arg,
        ground_nets=gnd_arg,
        llm_cli=llm_cli,
        net_weights_json=net_weights_json,
        refresh=refresh_llm_weights,
    )

    short_to_full = {_short(k).lower(): k for k in db.nets}
    for raw_name, spec in resolved.items():
        target = db.resolve_net_name(raw_name)
        if target not in db.nets:
            target = short_to_full.get(_short(raw_name).lower(), target)
        if target not in db.nets:
            continue
        net = db.nets[target]
        if net.is_power or net.is_ground:
            net.weight_c = 0.0
            net.weight_r = 0.0
            net.is_aggressor = False
            net.weight_role = "power" if net.is_power else "ground"
            net.weight_reason = spec.reason
            net.weight = 0.0
        else:
            net.weight_c = float(spec.w_c)
            net.weight_r = float(spec.w_r)
            net.is_aggressor = bool(spec.is_aggressor)
            net.weight_role = str(spec.role)
            net.weight_reason = str(spec.reason)
            net.weight = round(0.7 * float(spec.w_c) + 0.3 * float(spec.w_r), 3)

    meta: Dict[str, Any] = {
        "top_cell": db.top_cell,
        "llm_cli": llm_cli,
        "net_weights_json": str(net_weights_json) if net_weights_json else None,
        "resolved": True,
    }
    if net_weights_json is not None and not refresh_llm_weights and Path(net_weights_json).is_file():
        _, json_meta = load_net_weights_json(net_weights_json)
        meta.update(json_meta)
        meta["source"] = meta.get("source", "json_override")
    else:
        norm_nets = _normalize_nets_map(short_nets, eff_netlist_text)
        ck = _build_cache_key(
            top_cell=db.top_cell,
            netlist_text=eff_netlist_text,
            norm_nets=norm_nets,
            sym_pairs=sym_pairs_clean,
            sym_net_pairs=sym_net_clean,
            power_nets=pwr_arg if pwr_arg is not None else DEFAULT_POWER_NETS,
            ground_nets=gnd_arg if gnd_arg is not None else DEFAULT_GROUND_NETS,
        )
        cpath = _cache_file_path(DEFAULT_CACHE_DIR, db.top_cell, ck)
        if cpath.is_file():
            _, cache_meta = load_net_weights_json(cpath)
            meta.update(cache_meta)
    db.llm_weights_meta = meta
    return meta


def build_place_hierdb(
    *,
    tech_json: str | Path,
    config_json: str | Path,
    netlist: str | Path,
    cell_gds_dir: str | Path,
    top_cell: Optional[str] = None,
    placepr_json: Optional[str | Path] = None,
    multi_sym_json: Optional[str | Path] = None,
    symmetry_json: Optional[str | Path] = None,
    sym_net_json: Optional[str | Path] = None,
    stdcell_json: Optional[str | Path] = None,
    sensitivity_mode: str = "legacy",
    llm_cli: str = "auto",
    net_weights_json: Optional[str | Path] = None,
    refresh_llm_weights: bool = False,
    shield_nets: Optional[Sequence[str] | str] = None,
    dummy_lvs_marker: Optional[str] = None,
    use_llm_weights: Optional[bool] = None,
) -> PlaceHierDB:
    """Parse all input files and construct a complete `PlaceHierDB`."""
    rules = parse_lef_json(tech_json)
    shared_cfg = parse_allconfig_json(config_json)
    place_cfg = parse_placepr_json(placepr_json)
    _ = parse_stdcell_json(stdcell_json)
    sym_extra = parse_symmetry_json(symmetry_json)
    sym_net_pairs = parse_symmetric_net_json(sym_net_json)

    netlist_path = Path(netlist)
    netlist_text = netlist_path.read_text(encoding="utf-8")
    subckts, raw_insts = parse_spice_netlist(netlist_path)
    resolved_top = top_cell.strip() if (top_cell and top_cell.strip()) else infer_top_cell_from_netlist(subckts)
    if resolved_top not in subckts:
        raise ValueError(f"Top subcircuit '{resolved_top}' not found in {netlist_path}; available={list(subckts)}")

    # Lexicographical instance ordering matching C++ std::map in PANDA HierDB (`idx = 1..N`)
    inst_records = sorted(raw_insts[resolved_top], key=lambda rec: str(rec["inst_name"]))
    valid_inst_names = {str(rec["inst_name"]) for rec in inst_records}

    sym_groups, multi_sym_raw = parse_multi_symmetric_group(multi_sym_json, resolved_top, valid_inst_names)
    pr_val = validate_placement_pr(multi_sym_raw, netlist_text, rules.pmos_models, rules.nmos_models)

    inst_models = {str(rec["inst_name"]): str(rec["model_name"]) for rec in inst_records}
    templates_map = load_pcell_templates(cell_gds_dir, resolved_top, inst_models, rules)

    db = PlaceHierDB(
        top_cell=resolved_top,
        rules=rules,
        shared_cfg=shared_cfg,
        place_cfg=place_cfg,
        subckts=subckts,
        symmetry_groups=sym_groups,
        symmetric_net_pairs=sym_net_pairs,
        widen_nets=[str(x) for x in sym_extra.get("widen_nets", [])] if isinstance(sym_extra, dict) else [],
        pr_validation=pr_val,
    )

    top_sub = subckts[resolved_top]
    top_port_set = set(top_sub.ports)
    io_set = set(shared_cfg.io_nets)

    # Pre-register top-level external port nets
    for p_net in top_sub.ports:
        db.nets[p_net] = PlaceNet(
            name=p_net,
            is_power=(p_net in io_set and p_net != shared_cfg.gnd_net),
            is_ground=(p_net == shared_cfg.gnd_net),
            is_io=(p_net in io_set),
            is_external_port=True,
        )

    pin_idx = 1  # idx 0 reserved for GR in native PANDA HierDB
    for cell_idx, rec in enumerate(inst_records, start=1):
        inst_name = str(rec["inst_name"])
        model_name = str(rec["model_name"])
        hier_name = f"{resolved_top}_{inst_name}"
        raw_nets: List[str] = list(rec["nets"])  # type: ignore[arg-type]
        port_labels: List[str] = list(rec["port_labels"])  # type: ignore[arg-type]
        variants = templates_map.get(inst_name, [])
        primary_tmpl = variants[0] if variants else None

        ports_by_index: List[Tuple[str, str]] = []
        for plabel, nname in zip(port_labels, raw_nets):
            hier_net = nname if nname in top_port_set else f"{resolved_top}_{nname}"
            ports_by_index.append((plabel, hier_net))

        pinst = PlaceInstance(
            idx=cell_idx,
            hier_name=hier_name,
            instance_name=inst_name,
            subckt_name=resolved_top,
            model_name=model_name,
            ports_by_index=ports_by_index,
            params=dict(rec["params"]),  # type: ignore[arg-type]
            template=primary_tmpl,
            variants=variants,
            variant_idx=0,
        )

        for term_i, (plabel, hier_net) in enumerate(ports_by_index):
            raw_boxes = list(primary_tmpl.port_shapes_raw.get(plabel, [])) if primary_tmpl else []
            pin = PlacePin(
                idx=pin_idx,
                name=f"{hier_name}_{term_i}",
                net_name=hier_net,
                instance_name=inst_name,
                port_name=plabel,
                term_index=term_i,
                raw_boxes=raw_boxes,
            )
            db.pins[pin_idx] = pin
            pinst.pin_indices.append(pin_idx)
            if hier_net not in db.nets:
                db.nets[hier_net] = PlaceNet(
                    name=hier_net,
                    is_power=(hier_net in io_set and hier_net != shared_cfg.gnd_net),
                    is_ground=(hier_net == shared_cfg.gnd_net),
                    is_io=(hier_net in io_set),
                    is_external_port=(hier_net in top_port_set),
                )
            db.nets[hier_net].pin_indices.append(pin_idx)
            pin_idx += 1

        db.instances[inst_name] = pinst

    explicit_weights: Dict[str, float] = {}
    if isinstance(sym_extra, dict) and isinstance(sym_extra.get("net_weights"), dict):
        for k, v in sym_extra["net_weights"].items():
            explicit_weights[str(k)] = float(v)
    compute_net_sensitivity_weights(db, explicit_weights=explicit_weights, sensitivity_mode=sensitivity_mode)

    should_use_llm = (
        bool(use_llm_weights)
        if use_llm_weights is not None
        else (sensitivity_mode == "calibrated" or net_weights_json is not None)
    )
    if should_use_llm:
        apply_llm_net_weights(
            db,
            netlist_text=netlist_text,
            llm_cli=llm_cli,
            net_weights_json=net_weights_json,
            refresh_llm_weights=refresh_llm_weights,
        )
        if explicit_weights:
            for raw_k, val in explicit_weights.items():
                resolved_k = db.resolve_net_name(str(raw_k))
                if resolved_k in db.nets and not (db.nets[resolved_k].is_power or db.nets[resolved_k].is_ground):
                    db.nets[resolved_k].weight = max(0.0, float(val))

    raw_shields = list(shared_cfg.shield_nets) + _parse_shield_nets_val(shield_nets)
    for raw_sn in raw_shields:
        r_sn = db.resolve_net_name(raw_sn)
        if r_sn in db.nets:
            db.forced_shield_nets.add(r_sn)
            db.nets[r_sn].forced_shield = True
        else:
            db.forced_shield_nets.add(raw_sn)

    marker = parse_dummy_lvs_marker(dummy_lvs_marker)
    db.dummy_lvs_marker = marker if marker is not None else shared_cfg.dummy_lvs_marker

    return db
