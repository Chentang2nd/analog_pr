"""Sensitivity-weighted Euler diffusion-chain builder, asymmetric neighbor completion,
and multi-row symmetric floorplan candidate generator.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .cluster_macro import (
    _parse_spice_length_um,
    build_dummy_template,
    build_generic_n65_active_template,
    compute_drc_row_step_nm,
)
from .db import (
    DummyInstance,
    PCellTemplate,
    PlaceHierDB,
    PlaceInstance,
    PlacePin,
    SymmetryGroupSpec,
    compute_net_sensitivity_weights,
    mirror_partner_orientation,
)


@dataclass
class ChainSlot:
    """Single slot inside a horizontal diffusion row (either an active device or static dummy)."""

    name: str
    is_dummy: bool
    polarity: int  # -1 NMOS, +1 PMOS
    left_net: str
    right_net: str
    rotate_time: int
    mirror_flag: int
    template: PCellTemplate
    role: str = "active"  # "active", "chain_end_dummy", "neighbor_completion_dummy"
    variant_idx: int = 0
    force_break_after: bool = False


@dataclass
class ChainRow:
    """Horizontal row of same-polarity transistors flanked by static power-tied Dummies."""

    polarity: int
    slots: List[ChainSlot] = field(default_factory=list)
    abut_flags: List[bool] = field(default_factory=list)  # len == max(0, len(slots) - 1)
    step_dx_nm: List[int] = field(default_factory=list)   # len == max(0, len(slots) - 1)
    is_symmetric_row: bool = True
    x_offset_nm: int = 0


@dataclass
class ChainPlan:
    """Complete multi-row symmetric placement plan ready for coordinates evaluation."""

    rows: List[ChainRow] = field(default_factory=list)  # ordered bottom-to-top (NMOS rows then PMOS rows)
    row_steps_nm: List[int] = field(default_factory=list)
    total_dummies: int = 0
    total_abutments: int = 0


def _inst_polarity(db: PlaceHierDB, inst: PlaceInstance) -> int:
    if db.rules.is_pmos(inst.model_name):
        return 1
    if db.rules.is_nmos(inst.model_name):
        return -1
    return 0


def _inst_port_nets(inst: PlaceInstance) -> Dict[str, str]:
    return {plabel: hnet for plabel, hnet in inst.ports_by_index}


def _inst_nf(inst: PlaceInstance) -> int:
    raw_nf = inst.params.get("nf", "2")
    try:
        return max(1, int(round(float(raw_nf))))
    except ValueError:
        return 2


def _is_aggressor_single(db: PlaceHierDB, inst_name: str) -> bool:
    inst = db.instances.get(inst_name)
    if inst is None:
        return False
    for sg in db.symmetry_groups:
        for a, b in sg.pairs:
            if a != b and inst_name in (a, b):
                return False
    for plabel, hnet in inst.ports_by_index:
        if plabel == "G" and hnet in db.nets and db.nets[hnet].is_aggressor:
            return True
    return False


def _outer_nets_for_orientation(
    inst: PlaceInstance,
    mirror_flag: int,
    variant_idx: int = 0,
    rotate_time: int = 0,
) -> Tuple[str, str]:
    """Return `(left_outer_net, right_outer_net)` in the device's oriented frame."""
    pmap = _inst_port_nets(inst)
    s_net = pmap.get("S", "")
    d_net = pmap.get("D", "")
    nf = _inst_nf(inst)
    if nf == 1:
        flipped_x = bool(mirror_flag) ^ ((int(rotate_time) % 360) == 180)
        return (d_net, s_net) if flipped_x else (s_net, d_net)
    if nf % 2 == 0 and variant_idx == 1:
        return (d_net, d_net)
    return (s_net, s_net)


def apply_split_parallel_fingers(
    db: PlaceHierDB,
    output_dir: str | Path,
) -> Optional[Path]:
    """Split even-finger single-ended asymmetric MOS devices into symmetric parallel `nf=1` pairs."""
    paired_insts = set()
    for sg in db.symmetry_groups:
        for a, b in sg.pairs:
            if a != b:
                paired_insts.add(a)
                paired_insts.add(b)

    to_split: List[PlaceInstance] = []
    for inst in db.ordered_instances():
        if inst.instance_name in paired_insts:
            continue
        if _inst_polarity(db, inst) == 0:
            continue
        nf = _inst_nf(inst)
        if nf >= 2 and nf % 2 == 0:
            to_split.append(inst)

    if not to_split:
        return None

    # Preserve LLM-resolved net weights across split if present
    saved_net_attrs: Dict[str, Tuple[float, float, float, bool, str, str, bool]] = {}
    if db.llm_weights_meta.get("resolved"):
        for nname, net in db.nets.items():
            saved_net_attrs[nname] = (
                net.weight,
                net.weight_c,
                net.weight_r,
                net.is_aggressor,
                net.weight_role,
                net.weight_reason,
                net.forced_shield,
            )

    half_pairs: List[Tuple[str, str]] = []
    next_pin_idx = max(db.pins.keys(), default=0) + 1
    next_inst_idx = max((i.idx for i in db.instances.values()), default=0) + 1

    for orig in to_split:
        oname = orig.instance_name
        is_pmos = db.rules.is_pmos(orig.model_name)
        half_nf = max(1, _inst_nf(orig) // 2)
        w_um = _parse_spice_length_um(orig.params.get("w"))
        w_nm = max(80, db.rules.snap(w_um * 1000.0)) if w_um is not None else 200

        for pidx in orig.pin_indices:
            pin = db.pins.pop(pidx, None)
            if pin and pin.net_name in db.nets:
                db.nets[pin.net_name].pin_indices = [p for p in db.nets[pin.net_name].pin_indices if p != pidx]
        del db.instances[oname]

        for sg in db.symmetry_groups:
            sg.normals = [n for n in sg.normals if n != oname]
            sg.pairs = [(a, b) for a, b in sg.pairs if a != oname and b != oname]

        child_names = [f"{oname}_a", f"{oname}_b"]
        half_pairs.append((child_names[0], child_names[1]))
        for cname in child_names:
            tmpl = build_generic_n65_active_template(
                cname,
                orig.model_name,
                db.rules,
                is_pmos=is_pmos,
                nf=half_nf,
                w_nm=w_nm,
                include_b_tap=(db.cluster_mode == "fixed-pcell-tight"),
            )
            new_params = dict(orig.params)
            new_params["nf"] = str(half_nf)
            cinst = PlaceInstance(
                idx=next_inst_idx,
                hier_name=f"{db.top_cell}_{cname}",
                instance_name=cname,
                subckt_name=db.top_cell,
                model_name=orig.model_name,
                ports_by_index=list(orig.ports_by_index),
                params=new_params,
                template=tmpl,
                variants=[tmpl],
                variant_idx=0,
            )
            next_inst_idx += 1
            for ti, (plabel, hnet) in enumerate(cinst.ports_by_index):
                pin = PlacePin(
                    idx=next_pin_idx,
                    name=f"{cinst.hier_name}_{ti}",
                    net_name=hnet,
                    instance_name=cname,
                    port_name=plabel,
                    term_index=ti,
                    raw_boxes=list(tmpl.port_shapes_raw.get(plabel, [])),
                )
                db.pins[next_pin_idx] = pin
                cinst.pin_indices.append(next_pin_idx)
                if hnet in db.nets:
                    db.nets[hnet].pin_indices.append(next_pin_idx)
                next_pin_idx += 1
            db.instances[cname] = cinst

    if db.symmetry_groups:
        db.symmetry_groups[0].pairs.extend(half_pairs)
    else:
        db.symmetry_groups.append(SymmetryGroupSpec(group_name="group1", pairs=half_pairs, normals=[]))

    for new_idx, inst in enumerate(sorted(db.instances.values(), key=lambda x: x.instance_name), start=1):
        inst.idx = new_idx

    compute_net_sensitivity_weights(db, sensitivity_mode="calibrated")
    if saved_net_attrs:
        for nname, (w, wc, wr, is_agg, role, reason, fsh) in saved_net_attrs.items():
            if nname in db.nets:
                net = db.nets[nname]
                net.weight = w
                net.weight_c = wc
                net.weight_r = wr
                net.is_aggressor = is_agg
                net.weight_role = role
                net.weight_reason = reason
                net.forced_shield = fsh

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lvs_sp_path = out_dir / f"{db.top_cell}.lvs_updated.sp"
    top_sub = db.subckts.get(db.top_cell)
    top_ports = " ".join(top_sub.ports) if top_sub else "VDD VSS"
    lines = [
        f"* Updated LVS netlist with parallel asymmetric finger splitting ({db.top_cell})",
        f".subckt {db.top_cell} {top_ports}",
    ]
    prefix = f"{db.top_cell}_"
    for inst in db.ordered_instances():
        raw_nets = []
        for _, hnet in inst.ports_by_index:
            raw_nets.append(
                hnet[len(prefix) :]
                if hnet.startswith(prefix) and hnet not in (top_sub.ports if top_sub else [])
                else hnet
            )
        param_str = " ".join(f"{k}={v}" for k, v in inst.params.items())
        lines.append(f"{inst.instance_name} {' '.join(raw_nets)} {inst.model_name} {param_str}".strip())
    lines.append(f".ends {db.top_cell}")
    lvs_sp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lvs_sp_path


def _make_dummy_slot(
    db: PlaceHierDB,
    dummy_name: str,
    polarity: int,
    rotate_time: int,
    mirror_flag: int,
    role: str = "chain_end_dummy",
    base_template: Optional[PCellTemplate] = None,
    force_break_after: bool = False,
) -> ChainSlot:
    tie_net = (
        next((n for n in db.shared_cfg.io_nets if n != db.shared_cfg.gnd_net), "VDD")
        if polarity > 0
        else db.shared_cfg.gnd_net
    )
    model_name = (
        (db.rules.pmos_models[0] if db.rules.pmos_models else "pch")
        if polarity > 0
        else (db.rules.nmos_models[0] if db.rules.nmos_models else "nch")
    )
    tmpl = build_dummy_template(
        dummy_name,
        model_name,
        db.rules,
        is_pmos=(polarity > 0),
        base_template=base_template,
        cluster_mode=db.cluster_mode,
    )
    return ChainSlot(
        name=dummy_name,
        is_dummy=True,
        polarity=polarity,
        left_net=tie_net,
        right_net=tie_net,
        rotate_time=rotate_time,
        mirror_flag=mirror_flag,
        template=tmpl,
        role=role,
        force_break_after=force_break_after,
    )


def _make_active_slot(
    db: PlaceHierDB,
    inst: PlaceInstance,
    polarity: int,
    rotate_time: int,
    mirror_flag: int,
    variant_idx: int = 0,
) -> ChainSlot:
    tmpl = (
        inst.variants[variant_idx]
        if (inst.variants and 0 <= variant_idx < len(inst.variants))
        else inst.template
    )
    assert tmpl is not None
    ln, rn = _outer_nets_for_orientation(
        inst, mirror_flag, variant_idx=variant_idx, rotate_time=rotate_time
    )
    return ChainSlot(
        name=inst.instance_name,
        is_dummy=False,
        polarity=polarity,
        left_net=ln,
        right_net=rn,
        rotate_time=rotate_time,
        mirror_flag=mirror_flag,
        template=tmpl,
        role="active",
        variant_idx=variant_idx,
    )


def _finalize_row_steps(db: PlaceHierDB, row: ChainRow) -> ChainRow:
    """Compute exact DRC horizontal `step_dx_nm` and `abut_flags` along `row.slots`."""
    rules = db.rules
    row.abut_flags = []
    row.step_dx_nm = []
    for k in range(len(row.slots) - 1):
        sa = row.slots[k]
        sb = row.slots[k + 1]
        if sa.force_break_after:
            same_outer = False
        else:
            same_outer = bool(sa.right_net and sb.left_net and sa.right_net == sb.left_net)
            if (sa.is_dummy != sb.is_dummy) and not same_outer:
                same_outer = False
            if (not sa.is_dummy) and (not sb.is_dummy):
                if _is_aggressor_single(db, sa.name) != _is_aggressor_single(db, sb.name):
                    same_outer = False
        dx = compute_drc_row_step_nm(
            sa.template,
            sa.mirror_flag,
            sa.rotate_time,
            sb.template,
            sb.mirror_flag,
            sb.rotate_time,
            rules,
            same_net_outer=same_outer,
            same_polarity=(sa.polarity == sb.polarity),
        )
        is_abut = same_outer and (
            (db.cluster_mode == "parametric" and dx <= 540)
            or (db.cluster_mode == "fixed-pcell-tight" and dx <= 1100)
        )
        row.abut_flags.append(is_abut)
        row.step_dx_nm.append(dx)
    return row


def _insert_od_break_dummies(
    db: PlaceHierDB,
    polarity: int,
    active_slots: List[ChainSlot],
    dummy_counter: List[int],
    base_tmpl: Optional[PCellTemplate],
    *,
    is_symmetric: bool,
    pair_mirror_mode: str,
) -> List[ChainSlot]:
    """Ensure every OD break between adjacent active slots has static `nf=1` Dummies on BOTH sides."""
    if len(active_slots) <= 1:
        return list(active_slots)

    out: List[ChainSlot] = [active_slots[0]]
    n = len(active_slots)
    for k in range(n - 1):
        sa = active_slots[k]
        sb = active_slots[k + 1]
        sa_agg = _is_aggressor_single(db, sa.name)
        sb_agg = _is_aggressor_single(db, sb.name)
        can_abut = (
            bool(sa.right_net and sb.left_net and sa.right_net == sb.left_net)
            and (sa_agg == sb_agg)
            and (abs((sa.rotate_time % 360) - (sb.rotate_time % 360)) == 0)
        )
        if not can_abut:
            dummy_counter[0] += 1
            tag = f"{'P' if polarity > 0 else 'N'}_BRK_{dummy_counter[0]}"
            rot_a = sa.rotate_time
            rot_b = sb.rotate_time
            if is_symmetric and k * 2 + 1 < n:
                mir_a = sa.mirror_flag
                mir_b = sb.mirror_flag
            else:
                mir_a = sa.mirror_flag
                mir_b = sb.mirror_flag
            # For fixed-pcell-tight, keep bulk tap facing away from break when possible
            if db.cluster_mode == "fixed-pcell-tight":
                mir_a = (0 if (rot_a % 360) == 0 else 1)
                mir_b = (1 if (rot_b % 360) == 0 else 0)
            dum_l = _make_dummy_slot(
                db,
                f"DUM_{tag}L",
                polarity,
                rot_a,
                mir_a,
                role="neighbor_completion_dummy",
                base_template=base_tmpl,
                force_break_after=True,
            )
            dum_r = _make_dummy_slot(
                db,
                f"DUM_{tag}R",
                polarity,
                rot_b,
                mir_b,
                role="neighbor_completion_dummy",
                base_template=base_tmpl,
                force_break_after=False,
            )
            out.append(dum_l)
            out.append(dum_r)
        out.append(sb)
    return out


def _build_symmetric_row_from_units(
    db: PlaceHierDB,
    polarity: int,
    pair_sequence: Sequence[Tuple[str, str]],
    center_single: Optional[str],
    dummy_counter: List[int],
    base_tmpl: Optional[PCellTemplate],
    *,
    pair_mirror_mode: str = "vertical_mirror",
    flank_inner_splits: Optional[Tuple[str, str]] = None,
    center_single_variant: int = 0,
    pair_variants: Optional[Sequence[int]] = None,
    row_rot: Optional[int] = None,
) -> ChainRow:
    """Assemble a symmetric horizontal row `Dum | ... | center? | ... | Dum` with OD-break Dummies."""
    rot = row_rot if row_rot is not None else (180 if polarity > 0 else 0)
    left_slots: List[ChainSlot] = []
    right_slots: List[ChainSlot] = []

    for p_idx, (lname, rname) in enumerate(pair_sequence):
        li = db.instances[lname]
        ri = db.instances[rname]
        p_vidx = pair_variants[p_idx] if (pair_variants is not None and p_idx < len(pair_variants)) else 0
        if pair_mirror_mode == "translation":
            l_mir, r_mir = 0, 0
            l_rot, r_rot = rot, rot
        elif pair_mirror_mode == "central" and db.cluster_mode == "parametric":
            l_mir, r_mir = 0, 0
            l_rot, r_rot = rot, (rot + 180) % 360
        else:
            l_rot, r_rot = rot, rot
            if db.cluster_mode == "fixed-pcell-tight":
                base_mir = 1 if (rot % 360) == 180 else 0
                l_mir = base_mir if (p_idx % 2 == 0) else (1 - base_mir)
                r_mir = 1 - l_mir
            else:
                l_mir, r_mir = 0, 1
        left_slots.insert(0, _make_active_slot(db, li, polarity, l_rot, l_mir, variant_idx=p_vidx))
        right_slots.append(_make_active_slot(db, ri, polarity, r_rot, r_mir, variant_idx=p_vidx))

    if flank_inner_splits is not None:
        fa, fb = flank_inner_splits
        ia = db.instances[fa]
        ib = db.instances[fb]
        l_mir = 0
        r_mir = 0 if pair_mirror_mode == "translation" else 1
        left_slots.insert(0, _make_active_slot(db, ia, polarity, rot, l_mir))
        right_slots.append(_make_active_slot(db, ib, polarity, rot, r_mir))

    mid_slots: List[ChainSlot] = []
    if center_single is not None:
        si = db.instances[center_single]
        mid_slots.append(_make_active_slot(db, si, polarity, rot, 0, variant_idx=center_single_variant))

    active_seq = left_slots + mid_slots + right_slots
    body_slots = _insert_od_break_dummies(
        db,
        polarity,
        active_seq,
        dummy_counter,
        base_tmpl,
        is_symmetric=True,
        pair_mirror_mode=pair_mirror_mode,
    )

    dummy_counter[0] += 1
    dum_l_name = f"DUM_{'P' if polarity > 0 else 'N'}_{dummy_counter[0]}L"
    dum_r_name = f"DUM_{'P' if polarity > 0 else 'N'}_{dummy_counter[0]}R"

    dum_l_rot = rot
    dum_r_rot = (rot + 180) % 360 if (pair_mirror_mode == "central" and db.cluster_mode == "parametric") else rot
    dum_l_mir = 1 if (dum_l_rot % 360) == 180 else 0
    dum_r_mir = dum_l_mir if pair_mirror_mode in ("translation", "central") else (1 - dum_l_mir)
    if db.cluster_mode == "fixed-pcell-tight" and body_slots:
        left_active_on_left = (
            (body_slots[0].mirror_flag == 1)
            if (dum_l_rot % 360) == 0
            else (body_slots[0].mirror_flag == 0)
        )
        dum_l_mir = (0 if (dum_l_rot % 360) == 0 else 1) if left_active_on_left else (1 if (dum_l_rot % 360) == 0 else 0)
        dum_r_mir = 1 - dum_l_mir if pair_mirror_mode != "translation" else dum_l_mir

    dum_l = _make_dummy_slot(db, dum_l_name, polarity, dum_l_rot, dum_l_mir, "chain_end_dummy", base_tmpl)
    dum_r = _make_dummy_slot(db, dum_r_name, polarity, dum_r_rot, dum_r_mir, "chain_end_dummy", base_tmpl)

    slots = [dum_l] + body_slots + [dum_r]
    row = ChainRow(polarity=polarity, slots=slots, is_symmetric_row=True)
    return _finalize_row_steps(db, row)


def _net_chain_weight(db: PlaceHierDB, net_name: str) -> float:
    net = db.nets.get(net_name)
    if net is None or not net_name:
        return 0.0
    if net.is_power or net.is_ground:
        return 1.0
    return 10.0 + max(1.0, float(net.weight_c))


def _weighted_euler_pair_chains(
    db: PlaceHierDB,
    pairs: Sequence[Tuple[str, str]],
) -> List[Tuple[List[Tuple[str, str]], List[int]]]:
    """Order symmetric pairs via weighted diffusion multigraph Euler walk.

    Returns a list of `(ordered_pair_list, variant_idx_list)` options, grouping same-outer-net
    pairs into maximal continuous OD-abutment chains weighted by `w_c`.
    """
    if not pairs:
        return [([], [])]

    def _pair_variants_info(pair: Tuple[str, str]) -> List[Tuple[int, str]]:
        inst = db.instances[pair[0]]
        pm = _inst_port_nets(inst)
        nf = _inst_nf(inst)
        s_net = pm.get("S", "")
        d_net = pm.get("D", "")
        opts = [(0, s_net)]
        if nf >= 2 and nf % 2 == 0 and len(inst.variants) > 1 and d_net and d_net != s_net:
            opts.append((1, d_net))
        return opts

    # Build net -> list of pairs sharing that outer net (under default S-D-S)
    net_buckets: Dict[str, List[Tuple[str, str]]] = {}
    for p in pairs:
        s_net = _inst_port_nets(db.instances[p[0]]).get("S", "")
        net_buckets.setdefault(s_net, []).append(p)

    # Sort each bucket internally by total pin weight_c
    def _pair_wc(p: Tuple[str, str]) -> float:
        pm = _inst_port_nets(db.instances[p[0]])
        return sum(float(db.nets[n].weight_c) for n in pm.values() if n in db.nets)

    for k in net_buckets:
        net_buckets[k].sort(key=_pair_wc, reverse=True)

    # Order net buckets by Euler-chain merge weight (highest w_c non-power nets first)
    ordered_nets = sorted(
        net_buckets.keys(),
        key=lambda nn: (_net_chain_weight(db, nn), len(net_buckets[nn])),
        reverse=True,
    )

    # Option 1: Non-power high-w_c inside, power rails outside (or vice-versa for multi-row split)
    inner_first: List[Tuple[str, str]] = []
    for nn in ordered_nets:
        inner_first.extend(net_buckets[nn])
    outer_first: List[Tuple[str, str]] = []
    for nn in reversed(ordered_nets):
        outer_first.extend(net_buckets[nn])

    results: List[Tuple[List[Tuple[str, str]], List[int]]] = [
        (inner_first, [0] * len(inner_first)),
        (outer_first, [0] * len(outer_first)),
    ]

    # Also consider D-S-D variant pairing if any pair's D net matches another pair's S net
    all_s_nets = {k for k in net_buckets if k}
    alt_vars: List[int] = []
    changed = False
    for p in inner_first:
        v_opts = _pair_variants_info(p)
        chosen_v = 0
        if len(v_opts) > 1 and v_opts[1][1] in all_s_nets:
            if _net_chain_weight(db, v_opts[1][1]) > _net_chain_weight(db, v_opts[0][1]):
                chosen_v = 1
                changed = True
        alt_vars.append(chosen_v)
    if changed:
        results.append((inner_first, alt_vars))
    return results


def _greedy_euler_order_singles(
    db: PlaceHierDB,
    inst_names: Sequence[str],
) -> List[str]:
    """Order ungrouped same-polarity instances into a sensitivity-weighted Euler diffusion chain."""
    remaining = list(inst_names)
    if len(remaining) <= 1:
        return remaining

    def _total_w(nm: str) -> float:
        pm = _inst_port_nets(db.instances[nm])
        return sum(_net_chain_weight(db, n) for n in pm.values())

    remaining.sort(key=_total_w, reverse=True)
    chain = [remaining.pop(0)]
    while remaining:
        tail = db.instances[chain[-1]]
        tail_s = _inst_port_nets(tail).get("S", "")
        tail_d = _inst_port_nets(tail).get("D", "")
        best_idx = 0
        best_score = -1.0
        for idx, cand_name in enumerate(remaining):
            cm = _inst_port_nets(db.instances[cand_name])
            cs, cd = cm.get("S", ""), cm.get("D", "")
            score = 0.0
            if cs and cs == tail_s:
                score += 10.0 + _net_chain_weight(db, cs)
            elif cd and cd == tail_s:
                score += 5.0 + _net_chain_weight(db, cd)
            elif cs and cs == tail_d:
                score += 5.0 + _net_chain_weight(db, cs)
            if score > best_score:
                best_score = score
                best_idx = idx
        chain.append(remaining.pop(best_idx))
    return chain


def _build_unsymmetric_chain_row(
    db: PlaceHierDB,
    polarity: int,
    ordered_names: Sequence[str],
    dummy_counter: List[int],
    base_tmpl: Optional[PCellTemplate],
) -> ChainRow:
    rot = 0 if db.cluster_mode == "parametric" else (180 if polarity > 0 else 0)
    active_slots: List[ChainSlot] = []
    for k, nm in enumerate(ordered_names):
        inst = db.instances[nm]
        mir = (k % 2) if db.cluster_mode == "fixed-pcell-tight" else 0
        active_slots.append(_make_active_slot(db, inst, polarity, rot, mir))

    body_slots = _insert_od_break_dummies(
        db,
        polarity,
        active_slots,
        dummy_counter,
        base_tmpl,
        is_symmetric=False,
        pair_mirror_mode="translation",
    )

    dummy_counter[0] += 1
    dum_l = _make_dummy_slot(
        db,
        f"DUM_{'P' if polarity > 0 else 'N'}_{dummy_counter[0]}L",
        polarity,
        rot,
        0,
        "chain_end_dummy",
        base_tmpl,
    )
    dum_r = _make_dummy_slot(
        db,
        f"DUM_{'P' if polarity > 0 else 'N'}_{dummy_counter[0]}R",
        polarity,
        rot,
        1,
        "chain_end_dummy",
        base_tmpl,
    )
    slots = [dum_l] + body_slots + [dum_r]
    return _finalize_row_steps(db, ChainRow(polarity=polarity, slots=slots, is_symmetric_row=False))


def generate_candidate_chain_plans(
    db: PlaceHierDB,
    *,
    neighbor_completion: str = "od_break_dummy",
) -> List[ChainPlan]:
    """Generate diverse sensitivity-weighted Euler chain row plans for compact SA optimization."""
    db.neighbor_completion = neighbor_completion

    pairs_by_pol: Dict[int, List[Tuple[str, str]]] = {-1: [], 1: []}
    singles_by_pol: Dict[int, List[str]] = {-1: [], 1: []}
    grouped = set()

    for sg in db.symmetry_groups:
        for l, r in sg.pairs:
            if l not in db.instances or r not in db.instances:
                continue
            pol = _inst_polarity(db, db.instances[l])
            if pol == 0:
                continue
            if l == r:
                if l not in grouped:
                    singles_by_pol[pol].append(l)
                    grouped.add(l)
            elif l not in grouped and r not in grouped:
                pairs_by_pol[pol].append((l, r))
                grouped.add(l)
                grouped.add(r)
        for nname in sg.normals:
            if nname in db.instances and nname not in grouped:
                pol = _inst_polarity(db, db.instances[nname])
                if pol != 0:
                    singles_by_pol[pol].append(nname)
                    grouped.add(nname)

    for inst in db.ordered_instances():
        if inst.instance_name not in grouped:
            pol = _inst_polarity(db, inst)
            if pol != 0:
                singles_by_pol[pol].append(inst.instance_name)

    def _pair_score(pair: Tuple[str, str]) -> float:
        l, _ = pair
        pm = _inst_port_nets(db.instances[l])
        return sum(float(db.nets[n].weight_c) for n in pm.values() if n in db.nets)

    n_pairs = sorted(pairs_by_pol[-1], key=_pair_score, reverse=True)
    p_pairs = sorted(pairs_by_pol[1], key=_pair_score, reverse=True)
    n_singles = list(singles_by_pol[-1])
    p_singles = list(singles_by_pol[1])

    base_n_tmpl = next((i.template for i in db.ordered_instances() if _inst_polarity(db, i) < 0 and i.template is not None), None)
    base_p_tmpl = next((i.template for i in db.ordered_instances() if _inst_polarity(db, i) > 0 and i.template is not None), None)

    plans: List[ChainPlan] = []

    # Case 1: Purely unsymmetric circuit (e.g. Ring Oscillator)
    if not n_pairs and not p_pairs:
        dummy_ctr = [0]
        rows: List[ChainRow] = []
        if n_singles:
            rows.append(_build_unsymmetric_chain_row(db, -1, _greedy_euler_order_singles(db, n_singles), dummy_ctr, base_n_tmpl))
        if p_singles:
            rows.append(_build_unsymmetric_chain_row(db, 1, _greedy_euler_order_singles(db, p_singles), dummy_ctr, base_p_tmpl))
        plans.append(ChainPlan(rows=rows))
        return plans

    # Detect split-parallel-finger pairs (nf == 1 pairs sharing S/D with a nf == 2 pair)
    def _partition_pairs_and_flanks(pairs: List[Tuple[str, str]]):
        nf1_pairs = [p for p in pairs if _inst_nf(db.instances[p[0]]) == 1]
        main_pairs = [p for p in pairs if _inst_nf(db.instances[p[0]]) != 1]
        flank_map: Dict[Tuple[str, str], Tuple[str, str]] = {}
        used_nf1 = set()
        for fp in nf1_pairs:
            f_d = _inst_port_nets(db.instances[fp[0]]).get("D", "")
            for mp in main_pairs:
                m_s = _inst_port_nets(db.instances[mp[0]]).get("S", "")
                if f_d and f_d == m_s and mp not in flank_map:
                    flank_map[mp] = fp
                    used_nf1.add(fp)
                    break
        rem_pairs = [p for p in pairs if p not in used_nf1]
        return rem_pairs, flank_map

    n_main, n_flanks = _partition_pairs_and_flanks(n_pairs)
    p_main, p_flanks = _partition_pairs_and_flanks(p_pairs)

    def _split_euler_chains_into_rows(
        ordered_pairs: Sequence[Tuple[str, str]],
        ordered_vars: Sequence[int],
        n_rows_target: int,
    ) -> List[Tuple[List[Tuple[str, str]], List[int]]]:
        """Split an Euler-ordered pair sequence into `n_rows_target` balanced/natural-break rows."""
        m = len(ordered_pairs)
        if m == 0:
            return []
        if n_rows_target <= 1 or m <= 1:
            return [(list(ordered_pairs), list(ordered_vars))]
        k = min(n_rows_target, m)
        # Prefer splitting at natural outer-net breakpoints when k == 2
        if k == 2 and m >= 2:
            break_pts: List[int] = []
            for idx in range(m - 1):
                na = _outer_nets_for_orientation(db.instances[ordered_pairs[idx][0]], 0, ordered_vars[idx])[0]
                nb = _outer_nets_for_orientation(db.instances[ordered_pairs[idx + 1][0]], 0, ordered_vars[idx + 1])[0]
                if na != nb:
                    break_pts.append(idx + 1)
            if break_pts:
                best_bp = min(break_pts, key=lambda bp: abs(bp - m / 2.0))
                return [
                    (list(ordered_pairs[:best_bp]), list(ordered_vars[:best_bp])),
                    (list(ordered_pairs[best_bp:]), list(ordered_vars[best_bp:])),
                ]
        out: List[Tuple[List[Tuple[str, str]], List[int]]] = []
        for r_i in range(k):
            lo = (r_i * m) // k
            hi = ((r_i + 1) * m) // k
            if lo < hi:
                out.append((list(ordered_pairs[lo:hi]), list(ordered_vars[lo:hi])))
        return out

    def _build_polarity_row_options(
        pol: int,
        pairs: List[Tuple[str, str]],
        singles: List[str],
        flanks: Dict[Tuple[str, str], Tuple[str, str]],
        base_tmpl: Optional[PCellTemplate],
    ) -> List[List[ChainRow]]:
        options: List[List[ChainRow]] = []
        if not pairs and not singles:
            return [[]]

        pair_chain_opts = _weighted_euler_pair_chains(db, pairs)
        agg_singles = [s for s in singles if _is_aggressor_single(db, s)]
        non_agg_singles = [s for s in singles if not _is_aggressor_single(db, s)]

        mirror_modes = (
            ("vertical_mirror", "translation", "central")
            if db.cluster_mode == "parametric"
            else ("vertical_mirror", "translation")
        )

        # Row spec item: (pairs, pair_variants, center_single, center_single_variant)
        RowSpecItem = Tuple[List[Tuple[str, str]], List[int], Optional[str], int]

        options_by_mode: Dict[str, List[List[ChainRow]]] = {m: [] for m in mirror_modes}

        for mirror_mode in mirror_modes:
            layouts_to_try: List[List[RowSpecItem]] = []

            for ord_pairs, ord_vars in pair_chain_opts:
                # 1. Single-row full Euler chain of all pairs (with OD-break Dummies)
                if ord_pairs:
                    if not singles:
                        layouts_to_try.append([(list(ord_pairs), list(ord_vars), None, 0)])
                    else:
                        if len(non_agg_singles) == 1 and not agg_singles and db.cluster_mode == "parametric":
                            s0 = non_agg_singles[0]
                            s_inst = db.instances[s0]
                            pm_s = _inst_port_nets(s_inst)
                            d_net = pm_s.get("D", "")
                            can_swap = len(s_inst.variants) > 1
                            layouts_to_try.append([(list(ord_pairs), list(ord_vars), s0, 0)])
                            if can_swap and d_net:
                                layouts_to_try.append([(list(ord_pairs), list(ord_vars), s0, 1)])

                        single_rows: List[RowSpecItem] = [([], [], sname, 0) for sname in singles]
                        layouts_to_try.append(single_rows + [(list(ord_pairs), list(ord_vars), None, 0)])
                        layouts_to_try.append([(list(ord_pairs), list(ord_vars), None, 0)] + single_rows)

                # 2. Multi-row folding (2-row, 3-row, 4-row)
                max_fold = min(4, len(ord_pairs))
                for n_fold in range(2, max_fold + 1):
                    chunks = _split_euler_chains_into_rows(ord_pairs, ord_vars, n_fold)
                    base_chunk_rows: List[RowSpecItem] = [(cp, cv, None, 0) for cp, cv in chunks]
                    if not singles:
                        layouts_to_try.append(base_chunk_rows)
                        if len(base_chunk_rows) == 2:
                            layouts_to_try.append([base_chunk_rows[1], base_chunk_rows[0]])
                    else:
                        single_rows = [([], [], sname, 0) for sname in singles]
                        layouts_to_try.append(single_rows + base_chunk_rows)
                        layouts_to_try.append(base_chunk_rows + single_rows)
                        if len(base_chunk_rows) == 2:
                            layouts_to_try.append([base_chunk_rows[0], single_rows[0], base_chunk_rows[1]] + single_rows[1:])

                        if len(non_agg_singles) == 1 and not agg_singles and db.cluster_mode == "parametric":
                            s0 = non_agg_singles[0]
                            s_inst = db.instances[s0]
                            pm_s = _inst_port_nets(s_inst)
                            s_net, d_net = pm_s.get("S", ""), pm_s.get("D", "")
                            can_swap = len(s_inst.variants) > 1
                            for c_idx, (cp, cv) in enumerate(chunks):
                                if any(_inst_port_nets(db.instances[p[0]]).get("S", "") == s_net for p in cp):
                                    merged = list(base_chunk_rows)
                                    merged[c_idx] = (cp, cv, s0, 0)
                                    layouts_to_try.append(merged)
                                if can_swap and any(_inst_port_nets(db.instances[p[0]]).get("S", "") == d_net for p in cp):
                                    merged = list(base_chunk_rows)
                                    merged[c_idx] = (cp, cv, s0, 1)
                                    layouts_to_try.append(merged)

                if not ord_pairs and singles:
                    layouts_to_try.append([([], [], sname, 0) for sname in singles])

            for spec_rows in layouts_to_try:
                dummy_ctr = [0]
                built_rows: List[ChainRow] = []
                for r_pairs, r_pvars, r_single, r_single_vidx in spec_rows:
                    flank_pair = flanks.get(r_pairs[0]) if (len(r_pairs) == 1 and r_pairs[0] in flanks) else None
                    built_rows.append(
                        _build_symmetric_row_from_units(
                            db,
                            pol,
                            r_pairs,
                            r_single,
                            dummy_ctr,
                            base_tmpl,
                            pair_mirror_mode=mirror_mode,
                            flank_inner_splits=flank_pair,
                            center_single_variant=r_single_vidx,
                            pair_variants=r_pvars,
                        )
                    )
                options_by_mode[mirror_mode].append(built_rows)

        # Deduplicate while preserving diverse mirror modes (vertical_mirror, translation, central)
        dedup_options: List[List[ChainRow]] = []
        seen_opt_sigs = set()
        per_mode_cap = {"vertical_mirror": 10, "translation": 3, "central": 2}
        for mm in mirror_modes:
            kept = 0
            for opt_rows in options_by_mode[mm]:
                opt_sig = tuple(
                    tuple((s.name, s.rotate_time, s.mirror_flag, s.variant_idx) for s in r.slots if not s.is_dummy)
                    for r in opt_rows
                )
                if opt_sig not in seen_opt_sigs:
                    seen_opt_sigs.add(opt_sig)
                    dedup_options.append(opt_rows)
                    kept += 1
                    if kept >= per_mode_cap.get(mm, 4):
                        break
        return dedup_options

    n_opts = _build_polarity_row_options(-1, n_main, n_singles, n_flanks, base_n_tmpl)
    p_opts = _build_polarity_row_options(1, p_main, p_singles, p_flanks, base_p_tmpl)

    # Combine NMOS (bottom) and PMOS (top) row options up to a balanced candidate budget
    seen_sigs = set()
    for nr in n_opts[:14]:
        for pr in p_opts[:12]:
            all_rows = copy.deepcopy(nr) + copy.deepcopy(pr)
            d_idx = 0
            n_dum = 0
            n_abut = 0
            sig_parts = []
            for row in all_rows:
                for slot in row.slots:
                    if slot.is_dummy:
                        d_idx += 1
                        side = "L" if slot is row.slots[0] else ("R" if slot is row.slots[-1] else "B")
                        slot.name = f"DUM_{'P' if row.polarity > 0 else 'N'}_{d_idx}{side}"
                        n_dum += 1
                n_abut += sum(1 for f in row.abut_flags if f)
                sig_parts.append(tuple((s.name, s.rotate_time, s.mirror_flag, s.variant_idx) for s in row.slots))
            sig = tuple(sig_parts)
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            plans.append(ChainPlan(rows=all_rows, total_dummies=n_dum, total_abutments=n_abut))

    return plans
