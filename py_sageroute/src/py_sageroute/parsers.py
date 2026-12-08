"""Parsers for SPICE netlists, technology/router JSON configs, PCells, and placement."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared_analog_pnr.llm_net_weights import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_GROUND_NETS,
    DEFAULT_POWER_NETS,
    NetWeightSpec,
    _build_cache_key,
    _cache_file_path,
    _normalize_nets_map,
    load_net_weights_json,
    resolve_net_weights,
)
from shared_analog_pnr.pdk_rules import ci_lookup, parse_unified_tech_rules  # noqa: E402

from .db import (
    Box,
    DesignRules,
    ElectricalConstraints,
    HierDB,
    Net,
    PCellTemplate,
    PairTransform,
    Pin,
    PinShape,
    PlacedInstance,
    RouterConfig,
    SubCkt,
    TaggedPostShape,
    ViaRule,
    transform_box_panda,
    transform_polygon_panda,
)
from .gds_io import GdsPolygon, read_gds


def _get_ci(raw: Dict[str, object], *keys: str, default: object = None) -> object:
    """Case-insensitive multi-key dictionary lookup."""
    lower_map = {str(k).lower(): v for k, v in raw.items()}
    for k in keys:
        if k in raw:
            return raw[k]
        lk = k.lower()
        if lk in lower_map:
            return lower_map[lk]
    return default


def parse_lef_json(path: str | Path, rule_mode: str = "pdk-accurate") -> DesignRules:
    """Parse `lef.json` via shared `parse_unified_tech_rules` and normalize into 1-nm integer DBU."""
    u = parse_unified_tech_rules(path, rule_mode=rule_mode)
    via_rules: Dict[str, ViaRule] = {}
    for vname, vs in u.via_rules.items():
        via_rules[vname] = ViaRule(
            name=vs.name,
            gds_layer=vs.gds_layer,
            datatype=vs.datatype,
            lower_metal=vs.lower_metal,
            upper_metal=vs.upper_metal,
            cut_w=vs.cut_w_nm,
            cut_h=vs.cut_h_nm,
            cut_spacing=vs.cut_sp_nm,
            enc_lower_x=vs.enc_lower_x,
            enc_lower_y=vs.enc_lower_y,
            enc_upper_x=vs.enc_upper_x,
            enc_upper_y=vs.enc_upper_y,
            alt_enc_lower=vs.alt_enc_lower,
            alt_enc_upper=vs.alt_enc_upper,
        )

    return DesignRules(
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
        pmos_models=list(u.pmos_models),
        nmos_models=list(u.nmos_models),
        cap_models=list(u.cap_models),
        res_models=list(u.res_models),
        routing_metals=list(u.routing_metals),
        routing_vias=list(u.routing_vias),
        via_rules=via_rules,
        prl_rules_nm=dict(u.prl_single_rules_nm),
        eol_rules_nm=dict(u.eol_rules_nm),
        rule_mode=u.rule_mode,
        prl_multi_rules_nm={k: list(v) for k, v in u.prl_rules_nm.items()},
        unified_rules=u,
    )


def parse_router_config(path: str | Path, max_iterations_override: Optional[int] = None) -> RouterConfig:
    """Parse `allconfig.json`."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = RouterConfig(
        cost_h=float(raw.get("costH", 1.0)),
        cost_v=float(raw.get("costV", 1.0)),
        cost_via=float(raw.get("costVia", 800.0)),
        cost_bend=float(raw.get("costB", 500.0)),
        cost_obs=float(raw.get("costOB", 1000.0)),
        history_cost=float(raw.get("history_cost", 800.0)),
        grid_step=int(raw.get("gridStep", 200)),
        big_grid_step=int(_get_ci(raw, "bigGridStep", "biggridStep", default=1000)),
        rlayer_min=str(_get_ci(raw, "rlayer_min", "rlayerMin", default="M1")),
        rlayer_max=str(_get_ci(raw, "rlayer_max", "rlayerMax", default="M6")),
        rvia_min=str(_get_ci(raw, "rvia_min", "rviaMin", default="VIA1")),
        rvia_max=str(_get_ci(raw, "rvia_max", "rviaMax", default="VIA5")),
        power_wire_width=int(raw.get("powerwireWidth", 240)),
        wire_width=int(raw.get("wireWidth", 240)),
        min_spacing=int(raw.get("min_spacing", 1500)),
        min_x=int(_get_ci(raw, "min_x", "minx", default=-30000)),
        min_y=int(_get_ci(raw, "min_y", "miny", default=-30000)),
        max_x=int(_get_ci(raw, "max_x", "maxx", default=60000)),
        max_y=int(_get_ci(raw, "max_y", "maxy", default=60000)),
        cost_max=float(raw.get("costMax", 200000.0)),
        max_iterationp=int(raw.get("max_iterationp", 1)),
        max_iterations=int(raw.get("max_iterations", 1)),
        gnd_net=str(raw.get("gnd", "VSS")),
        io_nets=[str(x) for x in raw.get("io", ["VDD", "VSS"])],
        lvs_pins=[str(x) for x in raw.get("lvs_pins", [])],
        bus_names=[str(x) for x in raw.get("bus_name", [])],
        cap_aware_nets=[str(x) for x in raw.get("cap_aware_nets", [])],
        guard_ring_margin=int(_get_ci(raw, "guard_ring_margin", "guard_ring", default=2000)),
        route_magnitude=int(raw.get("route_magnitude", 200)),
        symisland_is_vertical=bool(_get_ci(raw, "symisland_is_Vertical", "symisland_is_vertical", default=True)),
        technology_node=str(raw.get("technology_node", "T65")),
        forced_shield_nets={
            str(x).strip()
            for x in (_get_ci(raw, "shield_nets", "forced_shield_nets", default=[]) or [])
            if str(x).strip()
        },
    )
    if max_iterations_override is not None:
        cfg.max_iterations = int(max_iterations_override)
        cfg.max_iterations_explicit = True
    return cfg


def parse_elec_json(path: Optional[str | Path]) -> Optional[ElectricalConstraints]:
    """Parse optional electrical constraints JSON (`--elec`)."""
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    return ElectricalConstraints(
        pin_currents_ma={str(k): float(v) for k, v in raw.get("pin_currents_ma", {}).items()},
        net_currents_ma={str(k): float(v) for k, v in raw.get("net_currents_ma", {}).items()},
        ir_drop_v={str(k): float(v) for k, v in raw.get("ir_drop_v", {}).items()},
        pair_ir_drop_v=list(raw.get("pair_ir_drop_v", [])),
        max_res_ohm={str(k): float(v) for k, v in raw.get("max_res_ohm", {}).items()},
        max_cap_ff={str(k): float(v) for k, v in raw.get("max_cap_ff", {}).items()},
        j_max_ma_per_um2=float(raw.get("j_max_ma_per_um2", 5.0)),
        metal_thickness_um={str(k): float(v) for k, v in raw.get("metal_thickness_um", {}).items()},
        sheet_res_ohm_per_sq={str(k): float(v) for k, v in raw.get("sheet_res_ohm_per_sq", {}).items()},
        unit_cap_ff_per_um2={str(k): float(v) for k, v in raw.get("unit_cap_ff_per_um2", {}).items()},
        max_width_nm=int(raw.get("max_width_nm", 2000)),
    )


def parse_spice_netlist(path: str | Path) -> Tuple[Dict[str, SubCkt], Dict[str, List[Dict[str, object]]]]:
    """Parse SPICE `.subckt ... .ends` blocks with continuation lines (`+`).

    Returns `(subckts, raw_instances_by_subckt)`.
    MOSFET terminal order follows standard SPICE `D G S B -> _0, _1, _2, _3`.
    """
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

    subckts: Dict[str, SubCkt] = {}
    raw_insts: Dict[str, List[Dict[str, object]]] = {}
    cur_sub: Optional[SubCkt] = None

    for line in logical_lines:
        low = line.lower()
        if low.startswith(".subckt"):
            tokens = line.split()
            name = tokens[1]
            ports = tokens[2:]
            cur_sub = SubCkt(name=name, ports=ports)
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
            net_Conns = conn_tokens[:-1]

            # Normalize SPICE device prefix (e.g., MM1 -> M1, X0 -> X0)
            if raw_dev_name.upper().startswith("MM") and len(raw_dev_name) > 2:
                inst_name = raw_dev_name[1:]
            elif raw_dev_name.upper().startswith("XX") and len(raw_dev_name) > 2:
                inst_name = raw_dev_name[1:]
            else:
                inst_name = raw_dev_name

            if len(net_Conns) == 4:
                port_labels = ["D", "G", "S", "B"]
            elif len(net_Conns) == 2:
                port_labels = ["PLUS", "MINUS"]
            elif model_name in subckts:
                port_labels = list(subckts[model_name].ports[: len(net_Conns)])
            else:
                port_labels = [f"P{i}" for i in range(len(net_Conns))]

            cur_sub.instance_names.append(inst_name)
            raw_insts[cur_sub.name].append(
                {
                    "inst_name": inst_name,
                    "model_name": model_name,
                    "nets": net_Conns,
                    "port_labels": port_labels,
                    "params": params,
                }
            )
    return subckts, raw_insts


def load_pcell_template(gds_path: str | Path, instance_name: str, model_name: str, rules: DesignRules) -> PCellTemplate:
    """Load a flattened device PCell GDS and bind text port labels (`D/G/S/B`) to M1/metal shapes."""
    lib = read_gds(gds_path)
    top = lib.top_cells()[0]
    flat = lib.flatten_cell(top.name)
    bb = flat.bounding_box()
    if bb is None:
        raise ValueError(f"PCell GDS {gds_path} has no polygons")
    raw_bbox = Box(*bb)

    # Map text layer -> metal layer (e.g., 131 -> 31 M1)
    port_shapes_raw: Dict[str, List[Tuple[str, int, Box]]] = {}
    metal_polys_by_layer: Dict[int, List[Box]] = {}
    for poly in flat.polygons:
        if poly.layer in rules.gds_to_layer:
            lname = rules.gds_to_layer[poly.layer]
            if lname.startswith("M"):
                metal_polys_by_layer.setdefault(poly.layer, []).append(Box(*poly.bbox))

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
            # Fallback: search all metal layers for containment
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
    )


def _poly_signature(polys: Sequence[GdsPolygon]) -> Tuple[Tuple[int, Tuple[int, int, int, int]], ...]:
    return tuple((p.layer, p.bbox) for p in polys)


def infer_placement_from_gds(
    gds_path: str | Path,
    ordered_instances: Sequence[PlacedInstance],
) -> Tuple[Dict[str, Tuple[int, int, int, int]], List[GdsPolygon]]:
    """Recover exact `(x, y, rotate_time, mirror_flag)` for every instance from `gp.gds` or `pp.gds`.

    Also returns all remaining post-placement polygons (Guard Rings, Power Stripes, etc.).
    """
    lib = read_gds(gds_path)
    top = lib.top_cells()[0]
    flat = lib.flatten_cell(top.name)
    polys = flat.polygons

    placements: Dict[str, Tuple[int, int, int, int]] = {}
    cursor = 0
    for inst in ordered_instances:
        candidates_tmpl: List[PCellTemplate] = []
        if inst.template is not None:
            candidates_tmpl.append(inst.template)
        for vt in getattr(inst, "variants", []):
            if vt is not None and vt not in candidates_tmpl:
                candidates_tmpl.append(vt)
        if not candidates_tmpl:
            continue

        matched_tmpl: Optional[PCellTemplate] = None
        found: Optional[Tuple[int, int, int, int]] = None
        matched_k = 0
        for tmpl in candidates_tmpl:
            k = len(tmpl.polygons)
            if cursor + k > len(polys):
                continue
            chunk = polys[cursor : cursor + k]
            chunk_xmin = min(p.bbox[0] for p in chunk)
            chunk_ymin = min(p.bbox[1] for p in chunk)
            target_sig = _poly_signature(chunk)
            for rot in (0, 90, 180, 270):
                for mir in (0, 1):
                    cand = [
                        transform_polygon_panda(tp, tmpl.raw_bbox, chunk_xmin, chunk_ymin, rot, mir)
                        for tp in tmpl.polygons
                    ]
                    if _poly_signature(cand) == target_sig:
                        found = (chunk_xmin, chunk_ymin, rot, mir)
                        matched_tmpl = tmpl
                        matched_k = k
                        break
                if found is not None:
                    break
            if found is not None:
                break

        if found is None or matched_tmpl is None:
            raise ValueError(
                f"Could not match PCell polygons for instance {inst.instance_name} at polygon index {cursor} in {gds_path}"
            )
        inst.template = matched_tmpl
        placements[inst.instance_name] = found
        cursor += matched_k

    extra_polys = list(polys[cursor:])
    return placements, extra_polys


def load_placement_json(path: str | Path, top_cell: str) -> Dict[str, Tuple[int, int, int, int]]:
    """Load placement coordinates from a JSON file (`db_size_information.json` or custom dict)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    target = raw.get(top_cell, raw) if isinstance(raw, dict) else raw
    result: Dict[str, Tuple[int, int, int, int]] = {}
    if isinstance(target, dict):
        for k, v in target.items():
            if isinstance(v, dict) and "x" in v and "y" in v:
                inst_name = k[len(top_cell) + 1 :] if k.startswith(f"{top_cell}_") else k
                result[inst_name] = (
                    int(v["x"]),
                    int(v["y"]),
                    int(v.get("rotate_time", v.get("rot", 0))),
                    int(v.get("mirror_flag", v.get("mir", 0))),
                )
    return result


def synthesize_default_placement(
    ordered_instances: Sequence[PlacedInstance],
    sym_group: Dict[str, str],
    spacing_nm: int = 700,
) -> Dict[str, Tuple[int, int, int, int]]:
    """Deterministic symmetric fallback placement when neither `pp.gds`/`gp.gds` nor `placement_json` is supplied."""
    placements: Dict[str, Tuple[int, int, int, int]] = {}
    by_name = {inst.instance_name: inst for inst in ordered_instances}
    visited = set()
    cur_y = 1000
    axis_x = 3560

    for inst in ordered_instances:
        name = inst.instance_name
        if name in visited:
            continue
        w = inst.template.raw_width if inst.template else 1650
        h = inst.template.raw_height if inst.template else 980
        if name in sym_group:
            partner = sym_group[name]
            visited.add(name)
            visited.add(partner)
            if name == partner:
                placements[name] = (axis_x - w // 2, cur_y, 0, 0)
            else:
                lx = axis_x - spacing_nm // 2 - w
                rx = axis_x + spacing_nm // 2
                placements[name] = (lx, cur_y, 0, 1)
                if partner in by_name:
                    placements[partner] = (rx, cur_y, 0, 0)
            cur_y += h + spacing_nm
        else:
            visited.add(name)
            placements[name] = (axis_x + spacing_nm // 2 + 1800, cur_y, 0, 0)
            cur_y += h + spacing_nm
    return placements


def load_placement_metadata(path: str | Path) -> Tuple[str, Optional[str], List[PairTransform]]:
    """Load optional compact-mode metadata (`cluster_mode`, `effective_cell_gds_dir`, `pair_transforms`)."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return ("legacy", None, [])
    cluster_mode = str(raw.get("cluster_mode", "legacy"))
    eff_dir_raw = raw.get("effective_cell_gds_dir") or raw.get("cluster_pcell_dir")
    eff_dir: Optional[str] = None
    if eff_dir_raw:
        cand = Path(str(eff_dir_raw))
        if not cand.exists():
            for base in (p.parent, p.parent.parent, p.parent.parent.parent):
                rel1 = base / cand
                if rel1.exists():
                    cand = rel1
                    break
            else:
                local_cp = p.parent / "cluster_pcells"
                if local_cp.exists():
                    cand = local_cp
        eff_dir = str(cand)

    raw_tfs = raw.get("pair_transforms", [])
    if isinstance(raw_tfs, dict):
        tf_items = list(raw_tfs.values())
    elif isinstance(raw_tfs, list):
        tf_items = raw_tfs
    else:
        tf_items = []

    transforms: List[PairTransform] = []
    for item in tf_items:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or item.get("transform_type", ""))
        if kind not in ("vertical_mirror", "horizontal_mirror", "translation", "central"):
            continue
        inst_a = str(item.get("inst_a") or item.get("left_inst", ""))
        inst_b = str(item.get("inst_b") or item.get("right_inst", ""))
        ax2 = int(item["axis_x_2"]) if "axis_x_2" in item else 2 * int(item.get("axis_x", 0))
        ay2 = int(item["axis_y_2"]) if "axis_y_2" in item else 2 * int(item.get("axis_y", 0))
        dx = 0 if kind == "vertical_mirror" else int(item.get("dx", 0))
        dy = 0 if kind == "horizontal_mirror" else int(item.get("dy", 0))
        transforms.append(
            PairTransform(
                kind=kind,
                axis_x_2=ax2,
                axis_y_2=ay2,
                dx=dx,
                dy=dy,
                inst_a=inst_a,
                inst_b=inst_b,
            )
        )
    return (cluster_mode, eff_dir, transforms)


def load_pp_json(path: str | Path, rules: DesignRules) -> Tuple[List[Box], List[TaggedPostShape], List[TaggedPostShape]]:
    """Load `pp.json` including NWELL boxes and optional `tagged_post_metals` / `tagged_post_vias`."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    nw_boxes = [Box(int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in raw.get("nwell_boxes_nm", []) if len(b) == 4]

    def _parse_tagged(items: object) -> List[TaggedPostShape]:
        out: List[TaggedPostShape] = []
        if not isinstance(items, list):
            return out
        for item in items:
            if not isinstance(item, dict) or "bbox" not in item or "net" not in item:
                continue
            bb = item["bbox"]
            if not isinstance(bb, (list, tuple)) or len(bb) != 4:
                continue
            lname = str(item.get("layer", "M1"))
            glayer = int(item.get("gds_layer", rules.layer_map.get(lname, 31)))
            dt = int(item.get("datatype", 0))
            out.append(
                TaggedPostShape(
                    net=str(item["net"]),
                    layer=lname,
                    gds_layer=glayer,
                    datatype=dt,
                    box=Box(int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])),
                    role=str(item.get("role", "")),
                )
            )
        return out

    return (
        nw_boxes,
        _parse_tagged(raw.get("tagged_post_metals", [])),
        _parse_tagged(raw.get("tagged_post_vias", [])),
    )


def build_hierdb(
    *,
    tech_json: str | Path,
    config_json: str | Path,
    netlist: str | Path,
    cell_gds_dir: str | Path,
    top_cell: str,
    sym_group_json: Optional[str | Path] = None,
    sym_net_json: Optional[str | Path] = None,
    symmetry_json: Optional[str | Path] = None,
    stdcell_json: Optional[str | Path] = None,
    elec_json: Optional[str | Path] = None,
    pp_gds: Optional[str | Path] = None,
    gp_gds: Optional[str | Path] = None,
    placement_json: Optional[str | Path] = None,
    pp_json: Optional[str | Path] = None,
    rule_mode: str = "pdk-accurate",
    max_iterations_override: Optional[int] = None,
    net_weights_json: Optional[str | Path] = None,
    llm_cli: str = "auto",
    shield_nets: Optional[Iterable[str]] = None,
) -> HierDB:
    """Construct and populate a complete `HierDB` instance."""
    rules = parse_lef_json(tech_json, rule_mode=rule_mode)
    config = parse_router_config(config_json, max_iterations_override=max_iterations_override)
    elec = parse_elec_json(elec_json)
    subckts, raw_insts = parse_spice_netlist(netlist)

    if top_cell not in subckts:
        raise ValueError(f"Top subcircuit '{top_cell}' not found in {netlist}; available: {list(subckts)}")

    db = HierDB(top_cell=top_cell, rules=rules, config=config, subckts=subckts, elec=elec)

    # Load compact-mode metadata (`cluster_mode`, `effective_cell_gds_dir`, `pair_transforms`) if present
    eff_cell_dir: Optional[Path] = None
    if placement_json and Path(placement_json).exists():
        c_mode, eff_dir_str, p_transforms = load_placement_metadata(placement_json)
        db.cluster_mode = c_mode
        db.effective_cell_gds_dir = eff_dir_str
        db.pair_transforms = p_transforms
        if eff_dir_str and Path(eff_dir_str).exists():
            eff_cell_dir = Path(eff_dir_str)

    # Load `pp.json` (explicit `--pp_json` or auto-discovered sibling of placement_json / pp_gds / gp_gds)
    resolved_pp_json: Optional[Path] = Path(pp_json) if pp_json and Path(pp_json).exists() else None
    if resolved_pp_json is None:
        for cand_ref in (placement_json, pp_gds, gp_gds):
            if cand_ref:
                cand_pp = Path(cand_ref).parent / "pp.json"
                if cand_pp.exists():
                    resolved_pp_json = cand_pp
                    break
    if resolved_pp_json is not None:
        nw_boxes, tagged_metals, tagged_vias = load_pp_json(resolved_pp_json, rules)
        db.nwell_boxes = nw_boxes
        db.tagged_post_metals = tagged_metals
        db.tagged_post_vias = tagged_vias

    # Load symmetry group constraints (supporting nested group1/group2 AND flat blocks, plus 'symmetric_gruop' & 'symmetric_group')
    if sym_group_json and Path(sym_group_json).exists():
        sg_raw = json.loads(Path(sym_group_json).read_text(encoding="utf-8"))
        for sck, blk in sg_raw.items():
            if not isinstance(blk, dict):
                continue
            merged_grp: Dict[str, str] = {}
            merged_norm: List[str] = []
            if "symmetric_gruop" in blk or "symmetric_group" in blk:
                grp = blk.get("symmetric_gruop", blk.get("symmetric_group", {}))
                merged_grp.update({str(k): str(v) for k, v in grp.items()})
                merged_norm.extend(str(x) for x in blk.get("normal", []))
            else:
                for sub_blk in blk.values():
                    if isinstance(sub_blk, dict):
                        grp = sub_blk.get("symmetric_gruop", sub_blk.get("symmetric_group", {}))
                        merged_grp.update({str(k): str(v) for k, v in grp.items()})
                        merged_norm.extend(str(x) for x in sub_blk.get("normal", []))
            db.symmetry_device_groups[sck] = merged_grp
            db.normal_devices[sck] = merged_norm

    if symmetry_json and Path(symmetry_json).exists():
        sym_raw = json.loads(Path(symmetry_json).read_text(encoding="utf-8"))
        if "widen_nets" in sym_raw and isinstance(sym_raw["widen_nets"], list):
            db.widen_nets = [str(x) for x in sym_raw["widen_nets"]]

    top_sub = subckts[top_cell]
    top_port_set = set(top_sub.ports)

    # Instantiate top subcircuit devices in C++ std::map lexicographical order (matching PANDA HierDB)
    inst_records = sorted(raw_insts[top_cell], key=lambda item: str(item["inst_name"]))
    cell_dir = Path(cell_gds_dir)

    ordered_instances: List[PlacedInstance] = []
    for idx, rec in enumerate(inst_records):
        inst_name = str(rec["inst_name"])
        model_name = str(rec["model_name"])
        hier_inst = f"{top_cell}_{inst_name}"
        raw_nets: List[str] = list(rec["nets"])  # type: ignore[arg-type]
        port_labels: List[str] = list(rec["port_labels"])  # type: ignore[arg-type]

        ports_by_index: List[Tuple[str, str]] = []
        for plabel, nname in zip(port_labels, raw_nets):
            hier_net = nname if nname in top_port_set else f"{top_cell}_{nname}"
            ports_by_index.append((plabel, hier_net))

        pcell_file = None
        active_dir = cell_dir
        for search_dir in ([eff_cell_dir, cell_dir] if eff_cell_dir is not None else [cell_dir]):
            cand_main = search_dir / f"{top_cell}__{inst_name}.gds"
            cand_alt = search_dir / f"{inst_name}.gds"
            if cand_main.exists():
                pcell_file = cand_main
                active_dir = search_dir
                break
            if cand_alt.exists():
                pcell_file = cand_alt
                active_dir = search_dir
                break
        if pcell_file is None:
            pcell_file = cell_dir / f"{top_cell}__{inst_name}.gds"

        tmpl = (
            load_pcell_template(pcell_file, inst_name, model_name, rules)
            if pcell_file.exists()
            else None
        )
        variants: List[PCellTemplate] = [tmpl] if tmpl is not None else []
        for vf in sorted(active_dir.glob(f"{top_cell}__{inst_name}__v*.gds")):
            variants.append(load_pcell_template(vf, inst_name, model_name, rules))

        pinst = PlacedInstance(
            idx=idx,
            hier_name=hier_inst,
            instance_name=inst_name,
            subckt_name=top_cell,
            model_name=model_name,
            ports_by_index=ports_by_index,
            params=dict(rec["params"]),  # type: ignore[arg-type]
            template=tmpl,
            variants=variants,
        )
        ordered_instances.append(pinst)
        db.instances[inst_name] = pinst

    # Resolve placement transforms
    extra_pp_polys: List[GdsPolygon] = []
    if placement_json and Path(placement_json).exists():
        placements = load_placement_json(placement_json, top_cell)
        if pp_gds and Path(pp_gds).exists():
            _, extra_pp_polys = infer_placement_from_gds(pp_gds, ordered_instances)
    elif pp_gds and Path(pp_gds).exists():
        placements, extra_pp_polys = infer_placement_from_gds(pp_gds, ordered_instances)
    elif gp_gds and Path(gp_gds).exists():
        placements, _ = infer_placement_from_gds(gp_gds, ordered_instances)
    else:
        placements = synthesize_default_placement(
            ordered_instances, db.symmetry_device_groups.get(top_cell, {})
        )

    # Apply transforms and create physical Pins + Nets
    pin_counter = 0
    for inst in ordered_instances:
        if inst.instance_name in placements:
            px, py, rot, mir = placements[inst.instance_name]
            inst.x = px
            inst.y = py
            inst.rotate_time = rot
            inst.mirror_flag = mir
            if inst.template is not None:
                pbox = inst.physical_bbox()
                inst.width = pbox.width
                inst.height = pbox.height
        db.base_polygons.extend(inst.transformed_polygons())

        for term_idx, (plabel, hier_net) in enumerate(inst.ports_by_index):
            pin_name = f"{inst.hier_name}_{term_idx}"
            shapes: List[PinShape] = []
            if inst.template is not None and plabel in inst.template.port_shapes_raw:
                for lname, glayer, rbox in inst.template.port_shapes_raw[plabel]:
                    tbox = transform_box_panda(
                        rbox,
                        inst.template.raw_bbox,
                        inst.x,
                        inst.y,
                        inst.rotate_time,
                        inst.mirror_flag,
                    )
                    shapes.append(PinShape(layer_name=lname, gds_layer=glayer, box=tbox))

            p_curr = 0.0
            if elec is not None:
                p_curr = elec.pin_currents_ma.get(
                    pin_name,
                    elec.pin_currents_ma.get(f"{inst.instance_name}.{plabel}", 0.0),
                )

            pin = Pin(
                idx=pin_counter,
                name=pin_name,
                net_name=hier_net,
                instance_name=inst.instance_name,
                port_name=plabel,
                shapes=shapes,
                current_ma=p_curr,
            )
            db.pins[pin_counter] = pin
            inst.pin_indices.append(pin_counter)

            net = db.nets.get(hier_net)
            if net is None:
                is_gnd = hier_net == config.gnd_net
                is_io = hier_net in config.io_nets
                net = Net(
                    name=hier_net,
                    is_power=(is_io and not is_gnd),
                    is_ground=is_gnd,
                    is_io=is_io,
                    is_external_port=(hier_net in top_port_set),
                )
                db.nets[hier_net] = net
            net.pin_indices.append(pin_counter)
            pin_counter += 1

    db.post_place_polygons = extra_pp_polys

    # Resolve symmetric net pairs after nets exist so internal net names (`net3` -> `double_tail_comparator_net3`) resolve cleanly
    raw_sym_net_pairs: List[Tuple[str, str]] = []
    if sym_net_json and Path(sym_net_json).exists():
        sn_raw = json.loads(Path(sym_net_json).read_text(encoding="utf-8"))
        for pair in sn_raw.get("symmetry_nets", []):
            if len(pair) == 2:
                raw_sym_net_pairs.append((str(pair[0]), str(pair[1])))
                n1 = db.resolve_net_name(str(pair[0]))
                n2 = db.resolve_net_name(str(pair[1]))
                db.symmetric_net_pairs.append((n1, n2))
            elif len(pair) == 1:
                raw_sym_net_pairs.append((str(pair[0]), str(pair[0])))
                n1 = db.resolve_net_name(str(pair[0]))
                db.symmetric_net_pairs.append((n1, n1))

    # Populate forced_shield_nets (empty by default; only enabled when explicitly requested)
    placement_raw: Dict[str, object] = {}
    if placement_json and Path(placement_json).exists():
        try:
            loaded_pj = json.loads(Path(placement_json).read_text(encoding="utf-8"))
            if isinstance(loaded_pj, dict):
                placement_raw = loaded_pj
        except (OSError, ValueError):
            placement_raw = {}

    raw_shield_entries: List[str] = list(config.forced_shield_nets)
    pj_shields = placement_raw.get("forced_shield_nets", placement_raw.get("shield_nets", []))
    if isinstance(pj_shields, (list, tuple, set)):
        raw_shield_entries.extend(str(x).strip() for x in pj_shields if str(x).strip())
    if shield_nets is not None:
        raw_shield_entries.extend(str(x).strip() for x in shield_nets if str(x).strip())
    db.forced_shield_nets = {
        db.resolve_net_name(s) for s in raw_shield_entries if s
    }

    # Resolve per-net electrical routing weights `(w_c, w_r, is_aggressor, role)`
    # Priority: --net-weights-json override > placement_json["net_weights"] > resolve_net_weights()
    resolved_weights: Dict[str, NetWeightSpec] = {}
    if net_weights_json and Path(net_weights_json).is_file():
        resolved_weights, _ = load_net_weights_json(net_weights_json)
    elif isinstance(placement_raw.get("net_weights"), Mapping) and placement_raw["net_weights"]:
        nw_map = placement_raw["net_weights"]
        assert isinstance(nw_map, Mapping)
        for k, entry in nw_map.items():
            if isinstance(entry, Mapping):
                resolved_weights[str(k)] = NetWeightSpec(
                    net_name=str(entry.get("net_name", k)),
                    w_c=float(entry.get("w_c", 1.0)),
                    w_r=float(entry.get("w_r", 1.0)),
                    is_aggressor=bool(entry.get("is_aggressor", False)),
                    role=str(entry.get("role", "signal")),
                    reason=str(entry.get("reason", "Inherited from placement_json")),
                )
            elif isinstance(entry, (int, float)):
                val = float(entry)
                resolved_weights[str(k)] = NetWeightSpec(
                    net_name=str(k),
                    w_c=val,
                    w_r=val,
                    is_aggressor=False,
                    role="signal",
                    reason="Inherited scalar weight from placement_json",
                )
    else:
        netlist_path = Path(netlist)
        netlist_text = netlist_path.read_text(encoding="utf-8") if netlist_path.is_file() else ""
        nets_conn_map: Dict[str, List[Tuple[str, str]]] = {}
        for nname, net in db.nets.items():
            short = nname[len(top_cell) + 1 :] if nname.startswith(f"{top_cell}_") else nname
            conns = [
                (db.pins[pid].instance_name or "", db.pins[pid].port_name or "")
                for pid in net.pin_indices
                if pid in db.pins
            ]
            nets_conn_map[short] = conns

        sym_pairs_list = list(db.symmetry_device_groups.get(top_cell, {}).items())
        sym_pairs_for_llm = raw_sym_net_pairs if raw_sym_net_pairs else list(db.symmetric_net_pairs)
        pwr_set = set(DEFAULT_POWER_NETS) | {n for n in config.io_nets if n != config.gnd_net}
        gnd_set = set(DEFAULT_GROUND_NETS) | {config.gnd_net}

        # Match standalone cache key when netlist is a single subcircuit covering all signal nets
        parsed_spice = _normalize_nets_map(None, netlist_text)
        use_spice_direct = bool(parsed_spice) and len(subckts) == 1 and all(
            (n[len(top_cell) + 1 :] if n.startswith(f"{top_cell}_") else n) in parsed_spice
            for n, net_obj in db.nets.items()
            if not net_obj.is_io
        )
        llm_nets_arg = None if use_spice_direct else nets_conn_map

        cdir: Optional[Path] = DEFAULT_CACHE_DIR
        if llm_cli.lower().strip() == "off":
            norm_for_key = _normalize_nets_map(llm_nets_arg, netlist_text)
            ckey = _build_cache_key(
                top_cell=top_cell,
                netlist_text=netlist_text,
                norm_nets=norm_for_key,
                sym_pairs=sym_pairs_list,
                sym_net_pairs=sym_pairs_for_llm,
                power_nets=pwr_set,
                ground_nets=gnd_set,
            )
            if not _cache_file_path(DEFAULT_CACHE_DIR, top_cell, ckey).is_file():
                cdir = None

        resolved_weights = resolve_net_weights(
            netlist_text=netlist_text,
            top_cell=top_cell,
            nets=llm_nets_arg,
            sym_pairs=sym_pairs_list,
            sym_net_pairs=sym_pairs_for_llm,
            power_nets=pwr_set,
            ground_nets=gnd_set,
            llm_cli=llm_cli,
            cache_dir=cdir,
        )

    weight_lookup: Dict[str, NetWeightSpec] = {}
    for k, spec in resolved_weights.items():
        weight_lookup[k] = spec
        weight_lookup[k.lower()] = spec
        if k.startswith(f"{top_cell}_"):
            sk = k[len(top_cell) + 1 :]
            weight_lookup[sk] = spec
            weight_lookup[sk.lower()] = spec

    for nname, net in db.nets.items():
        if net.is_power or net.is_ground:
            net.weight_c = 0.0
            net.weight_r = 0.0
            net.is_aggressor = False
            net.weight_role = "ground" if net.is_ground else "power"
            continue
        short = nname[len(top_cell) + 1 :] if nname.startswith(f"{top_cell}_") else nname
        spec = (
            weight_lookup.get(nname)
            or weight_lookup.get(short)
            or weight_lookup.get(nname.lower())
            or weight_lookup.get(short.lower())
        )
        if spec is not None:
            net.weight_c = float(spec.w_c)
            net.weight_r = float(spec.w_r)
            net.is_aggressor = bool(spec.is_aggressor)
            net.weight_role = str(spec.role or "signal")

    return db
