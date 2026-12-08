"""Pre-route local CLI LLM net-weight resolver, calibrator, and persistent JSON cache."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union


DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / "inputs" / "llm_weight_cache"
DEFAULT_PROXY_ENV: Dict[str, str] = {
    "HTTP_PROXY": "http://127.0.0.1:7078",
    "HTTPS_PROXY": "http://127.0.0.1:7078",
    "ALL_PROXY": "socks5://127.0.0.1:7078",
    "NO_PROXY": "localhost,127.0.0.1,::1",
}
DEFAULT_POWER_NETS = ("VDD", "VCC", "VPWR", "AVDD", "DVDD")
DEFAULT_GROUND_NETS = ("VSS", "GND", "VGND", "AVSS", "DVSS")
CLI_AUTO_ORDER = ("agy", "claude", "gemini", "qwen")


@dataclass(frozen=True)
class NetWeightSpec:
    """Electrical sensitivity & aggressor classification weights for a single net."""

    net_name: str
    w_c: float
    w_r: float
    is_aggressor: bool
    role: str
    reason: str


def _clamp_weight(val: Any, default: float = 5.0) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float(default)
    if f != f:  # NaN
        return float(default)
    return round(max(0.0, min(10.0, f)), 3)


def _coerce_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no", ""):
            return False
    if isinstance(val, (int, float)):
        return bool(val)
    return default


def _parse_spice_nets(netlist_text: str) -> Dict[str, List[Tuple[str, str]]]:
    """Best-effort SPICE MOSFET/subckt pin extraction when `nets` mapping is not explicitly provided."""
    nets: Dict[str, List[Tuple[str, str]]] = {}
    for raw_line in netlist_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("*") or line.startswith("."):
            continue
        tokens = line.split()
        if not tokens:
            continue
        inst = tokens[0]
        if inst[0].upper() == "M" and len(tokens) >= 6:
            ports = ("D", "G", "S", "B")
            for p_name, net_name in zip(ports, tokens[1:5]):
                nets.setdefault(net_name, []).append((inst, p_name))
        elif inst[0].upper() == "X":
            # Heuristic: tokens before parameter assignments (key=val) & model name
            pin_tokens: List[str] = []
            for tok in tokens[1:]:
                if "=" in tok:
                    break
                pin_tokens.append(tok)
            if len(pin_tokens) >= 2:
                for idx, net_name in enumerate(pin_tokens[:-1]):
                    nets.setdefault(net_name, []).append((inst, f"P{idx}"))
    return nets


def _normalize_nets_map(
    nets: Optional[Mapping[str, Sequence[Any]]],
    netlist_text: str,
) -> Dict[str, List[Tuple[str, str]]]:
    if nets is None:
        return _parse_spice_nets(netlist_text)
    out: Dict[str, List[Tuple[str, str]]] = {}
    for net_name, conns in nets.items():
        norm_conns: List[Tuple[str, str]] = []
        for item in conns:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                norm_conns.append((str(item[0]), str(item[1])))
            elif isinstance(item, str) and "." in item:
                dev, port = item.split(".", 1)
                norm_conns.append((dev, port))
            else:
                norm_conns.append((str(item), ""))
        out[str(net_name)] = norm_conns
    return out


def _short_net_name(net_name: str, top_cell: str) -> str:
    if top_cell and net_name.startswith(f"{top_cell}_"):
        return net_name[len(top_cell) + 1 :]
    return net_name


def _build_cache_key(
    *,
    top_cell: str,
    netlist_text: str,
    norm_nets: Mapping[str, List[Tuple[str, str]]],
    sym_pairs: Sequence[Tuple[str, str]],
    sym_net_pairs: Sequence[Tuple[str, str]],
    power_nets: Iterable[str],
    ground_nets: Iterable[str],
) -> str:
    payload = {
        "top_cell": top_cell,
        "netlist_lines": [ln.strip() for ln in netlist_text.splitlines() if ln.strip()],
        "nets": {k: sorted(v) for k, v in sorted(norm_nets.items())},
        "sym_pairs": sorted([(str(a), str(b)) for a, b in sym_pairs]),
        "sym_net_pairs": sorted([(str(a), str(b)) for a, b in sym_net_pairs]),
        "power_nets": sorted({str(x).upper() for x in power_nets}),
        "ground_nets": sorted({str(x).upper() for x in ground_nets}),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return digest[:12]


def _cache_file_path(cache_dir: Path, top_cell: str, cache_key: str) -> Path:
    safe_top = re.sub(r"[^A-Za-z0-9_.-]+", "_", top_cell or "circuit").strip("_") or "circuit"
    return cache_dir / f"{safe_top}_{cache_key}.json"


def _find_cli_executable(cli_name: str) -> Optional[str]:
    name = cli_name.lower().strip()
    candidates = [name]
    if os.name == "nt":
        candidates.extend([f"{name}.exe", f"{name}.cmd"])
    for cand in candidates:
        found = shutil.which(cand)
        if found:
            return found

    home = Path.home()
    appdata = Path(os.environ.get("APPDATA", str(home / "AppData" / "Roaming")))
    local_appdata = Path(os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local")))
    fallback_paths: Dict[str, List[Path]] = {
        "agy": [
            Path(r"C:\Users\liuzhengqing\AppData\Local\agy\bin\agy.exe"),
            local_appdata / "agy" / "bin" / "agy.exe",
        ],
        "claude": [
            Path(r"C:\Users\liuzhengqing\.local\bin\claude.exe"),
            home / ".local" / "bin" / "claude.exe",
        ],
        "qwen": [
            appdata / "npm" / "qwen.cmd",
            home / "AppData" / "Roaming" / "npm" / "qwen.cmd",
        ],
        "gemini": [
            appdata / "npm" / "gemini.cmd",
            home / "AppData" / "Roaming" / "npm" / "gemini.cmd",
        ],
    }
    for path in fallback_paths.get(name, ()):
        if path.is_file():
            return str(path)
    return None


def _build_cli_command(
    cli_name: str,
    exe_path: str,
    prompt: str,
    *,
    agy_model: Optional[str] = None,
) -> List[str]:
    name = cli_name.lower().strip()
    # CRITICAL: For agy.exe, --disable-slash-commands MUST come before -p!
    if name == "agy":
        args = [exe_path, "--disable-slash-commands"]
        if agy_model:
            args.extend(["--model", agy_model])
        args.extend(["-p", prompt])
    elif name in ("claude", "gemini", "qwen"):
        args = [exe_path, "-p", prompt]
    else:
        raise ValueError(f"Unsupported LLM CLI: {cli_name!r}")

    if os.name == "nt" and exe_path.lower().endswith((".cmd", ".bat")):
        comspec = os.environ.get("COMSPEC", "cmd.exe")
        return [comspec, "/c", *args]
    return args


def _build_prompt(
    *,
    top_cell: str,
    netlist_text: str,
    norm_nets: Mapping[str, List[Tuple[str, str]]],
    sym_pairs: Sequence[Tuple[str, str]],
    sym_net_pairs: Sequence[Tuple[str, str]],
    power_set: Set[str],
    ground_set: Set[str],
) -> str:
    net_lines = []
    for nname in sorted(norm_nets.keys()):
        conns = ", ".join(f"{d}.{p}" if p else d for d, p in norm_nets[nname])
        net_lines.append(f"  - {nname}: [{conns}]")

    sym_dev_str = ", ".join(f"({a}, {b})" for a, b in sym_pairs) if sym_pairs else "none"
    sym_net_str = ", ".join(f"({a}, {b})" for a, b in sym_net_pairs) if sym_net_pairs else "none"
    pwr_str = ", ".join(sorted(power_set)) if power_set else "none"
    gnd_str = ", ".join(sorted(ground_set)) if ground_set else "none"

    return (
        "You are an expert analog IC physical design and parasitic-aware routing engineer.\n"
        "Do NOT call any tools, run commands, or read workspace files; answer directly from the input below.\n"
        f"Analyze the following {top_cell or 'analog'} SPICE subcircuit and assign per-net routing weights.\n\n"
        "SPICE Netlist:\n"
        f"{netlist_text.strip()}\n\n"
        "Net-to-Pin Connectivity:\n"
        + "\n".join(net_lines)
        + "\n\n"
        f"Symmetric Device Pairs: {sym_dev_str}\n"
        f"Symmetric Net Pairs: {sym_net_str}\n"
        f"Power Nets: {pwr_str}\n"
        f"Ground Nets: {gnd_str}\n\n"
        "Output ONLY a valid JSON object (no markdown fences, no prose) with this exact schema:\n"
        '{\n'
        '  "nets": {\n'
        '    "<net_name>": {\n'
        '      "w_c": <float 0.0..10.0>,\n'
        '      "w_r": <float 0.0..10.0>,\n'
        '      "is_aggressor": <true|false>,\n'
        '      "role": "<short_role_tag>",\n'
        '      "reason": "<brief engineering rationale>"\n'
        '    }\n'
        '  }\n'
        '}\n\n'
        "Scoring Rules:\n"
        "1. Power and ground nets MUST have w_c=0.0, w_r=0.0, is_aggressor=false.\n"
        "2. w_c (0..10): parasitic capacitance sensitivity. Highest (8..10) for differential inputs, "
        "regenerative cross-coupled latch/comparator nodes, high-gain output nodes, and oscillator stage nodes; "
        "low (1..3) for static DC bias lines.\n"
        "3. w_r (0..10): parasitic resistance / IR-drop / skew sensitivity. Distinguish w_r from w_c: "
        "high (7..9.5) for high-current tail/source nodes, clock/enable distribution, and latch output drives; "
        "lower (2..5) for pure high-impedance MOS gate bias lines.\n"
        "4. is_aggressor (boolean): true ONLY for fast-switching pulsed digital/clock/enable lines "
        "(e.g., clk, clkb, phi*, en) that inject switching coupling noise into sensitive analog nodes. "
        "Static DC bias nets (such as vbias, ibias, vcm, vref) MUST have is_aggressor=false.\n"
        "5. Symmetric net pairs should receive matched weights.\n"
        "6. Include EVERY net listed in Net-to-Pin Connectivity using its exact name."
    )


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    text = raw_text.strip()
    if not text:
        raise ValueError("Empty LLM output")

    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Locate first JSON object via raw_decode
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Could not extract valid JSON object from CLI output: {text[:240]!r}")


def topological_fallback(
    *,
    top_cell: str,
    nets: Mapping[str, Sequence[Tuple[str, str]]],
    sym_net_pairs: Sequence[Tuple[str, str]],
    power_set_lower: Set[str],
    ground_set_lower: Set[str],
) -> Dict[str, NetWeightSpec]:
    """Deterministic topology-aware heuristic net weights when LLM CLI is disabled or unavailable."""
    sym_set_lower: Set[str] = set()
    for a, b in sym_net_pairs:
        sym_set_lower.add(str(a).lower())
        sym_set_lower.add(_short_net_name(str(a), top_cell).lower())
        sym_set_lower.add(str(b).lower())
        sym_set_lower.add(_short_net_name(str(b), top_cell).lower())

    raw_weights: Dict[str, NetWeightSpec] = {}
    for net_name, conns in nets.items():
        short = _short_net_name(net_name, top_cell)
        low = short.lower()
        ports = {p.upper() for _, p in conns if p}
        has_g = "G" in ports
        has_d = "D" in ports
        has_s = "S" in ports

        if low in power_set_lower or net_name.lower() in power_set_lower:
            raw_weights[net_name] = NetWeightSpec(
                net_name=net_name,
                w_c=0.0,
                w_r=0.0,
                is_aggressor=False,
                role="power",
                reason="Supply rail clamped to zero routing parasitic penalty.",
            )
            continue
        if low in ground_set_lower or net_name.lower() in ground_set_lower:
            raw_weights[net_name] = NetWeightSpec(
                net_name=net_name,
                w_c=0.0,
                w_r=0.0,
                is_aggressor=False,
                role="ground",
                reason="Ground rail clamped to zero routing parasitic penalty.",
            )
            continue

        # Static DC bias detection (must never be classified as aggressor)
        is_dc_bias = (
            low in ("vbias", "ibias", "vcm", "vref", "vbp", "vbn", "bias")
            or "bias" in low
            or low.startswith(("vcm", "vref"))
        )
        if is_dc_bias:
            raw_weights[net_name] = NetWeightSpec(
                net_name=net_name,
                w_c=2.0,
                w_r=1.5,
                is_aggressor=False,
                role="dc_bias",
                reason="Static DC bias node driving high-impedance gate(s); non-aggressor.",
            )
            continue

        # Fast-switching clock / pulse / digital enable aggressor detection
        is_clk_agg = (
            low in ("clk", "clkb", "clock", "ck", "ckb", "rst", "reset", "en", "enb")
            or low.startswith(("clk", "phi"))
        )
        if is_clk_agg:
            raw_weights[net_name] = NetWeightSpec(
                net_name=net_name,
                w_c=4.5,
                w_r=8.0,
                is_aggressor=True,
                role="clk_aggressor",
                reason="Pulsed clock/enable net; low-resistance skew control required and acts as noise aggressor.",
            )
            continue

        in_sym = (low in sym_set_lower) or (net_name.lower() in sym_set_lower)
        if in_sym:
            if has_g and has_d:
                raw_weights[net_name] = NetWeightSpec(
                    net_name=net_name,
                    w_c=9.5,
                    w_r=7.5,
                    is_aggressor=False,
                    role="regen_node",
                    reason="Cross-coupled differential regenerative node; very high C and R sensitivity.",
                )
            elif has_g and not has_d and not has_s:
                raw_weights[net_name] = NetWeightSpec(
                    net_name=net_name,
                    w_c=9.0,
                    w_r=4.5,
                    is_aggressor=False,
                    role="diff_input",
                    reason="Matched differential gate input; capacitance-dominated matching priority.",
                )
            else:
                raw_weights[net_name] = NetWeightSpec(
                    net_name=net_name,
                    w_c=8.5,
                    w_r=6.5,
                    is_aggressor=False,
                    role="diff_internal",
                    reason="Matched differential internal/output node; balanced C/R sensitivity.",
                )
            continue

        if has_s and has_d and not has_g:
            raw_weights[net_name] = NetWeightSpec(
                net_name=net_name,
                w_c=5.0,
                w_r=8.0,
                is_aggressor=False,
                role="tail_node",
                reason="Shared tail/current-path node; IR-drop and source-degeneration resistance critical.",
            )
        elif has_g and has_d:
            raw_weights[net_name] = NetWeightSpec(
                net_name=net_name,
                w_c=8.0,
                w_r=6.0,
                is_aggressor=False,
                role="gain_stage",
                reason="Active gain/oscillator stage node driving subsequent gate(s).",
            )
        else:
            raw_weights[net_name] = NetWeightSpec(
                net_name=net_name,
                w_c=5.0,
                w_r=4.0,
                is_aggressor=False,
                role="signal",
                reason="General analog signal net.",
            )

    return _calibrate_weights(
        raw_weights,
        top_cell=top_cell,
        all_nets=list(nets.keys()),
        sym_net_pairs=sym_net_pairs,
        power_set_lower=power_set_lower,
        ground_set_lower=ground_set_lower,
        fallback_map=raw_weights,
    )


def _calibrate_weights(
    parsed_map: Mapping[str, NetWeightSpec],
    *,
    top_cell: str,
    all_nets: Sequence[str],
    sym_net_pairs: Sequence[Tuple[str, str]],
    power_set_lower: Set[str],
    ground_set_lower: Set[str],
    fallback_map: Mapping[str, NetWeightSpec],
) -> Dict[str, NetWeightSpec]:
    """Clamp [0, 10], force power/ground to (0, 0, False), and enforce symmetric net pair equality."""
    lower_lookup: Dict[str, NetWeightSpec] = {}
    for k, v in parsed_map.items():
        lower_lookup[k.lower()] = v
        lower_lookup[_short_net_name(k, top_cell).lower()] = v

    calibrated: Dict[str, NetWeightSpec] = {}
    for net_name in all_nets:
        short_low = _short_net_name(net_name, top_cell).lower()
        net_low = net_name.lower()

        if net_low in power_set_lower or short_low in power_set_lower:
            calibrated[net_name] = NetWeightSpec(
                net_name=net_name,
                w_c=0.0,
                w_r=0.0,
                is_aggressor=False,
                role="power",
                reason="Supply rail clamped to zero routing parasitic penalty.",
            )
            continue
        if net_low in ground_set_lower or short_low in ground_set_lower:
            calibrated[net_name] = NetWeightSpec(
                net_name=net_name,
                w_c=0.0,
                w_r=0.0,
                is_aggressor=False,
                role="ground",
                reason="Ground rail clamped to zero routing parasitic penalty.",
            )
            continue

        spec = parsed_map.get(net_name) or lower_lookup.get(net_low) or lower_lookup.get(short_low)
        if spec is None:
            spec = fallback_map[net_name]

        calibrated[net_name] = NetWeightSpec(
            net_name=net_name,
            w_c=_clamp_weight(spec.w_c, default=5.0),
            w_r=_clamp_weight(spec.w_r, default=4.0),
            is_aggressor=_coerce_bool(spec.is_aggressor, default=False),
            role=str(spec.role or "signal").strip() or "signal",
            reason=str(spec.reason or "").strip() or "Calibrated weight.",
        )

    # Map canonical net names for symmetry pair alignment
    name_by_low: Dict[str, str] = {}
    for net_name in all_nets:
        name_by_low[net_name.lower()] = net_name
        name_by_low[_short_net_name(net_name, top_cell).lower()] = net_name

    for raw_a, raw_b in sym_net_pairs:
        na = name_by_low.get(str(raw_a).lower()) or name_by_low.get(_short_net_name(str(raw_a), top_cell).lower())
        nb = name_by_low.get(str(raw_b).lower()) or name_by_low.get(_short_net_name(str(raw_b), top_cell).lower())
        if not na or not nb or na == nb:
            continue
        if na not in calibrated or nb not in calibrated:
            continue
        wa, wb = calibrated[na], calibrated[nb]
        max_wc = max(wa.w_c, wb.w_c)
        max_wr = max(wa.w_r, wb.w_r)
        agg = wa.is_aggressor or wb.is_aggressor
        calibrated[na] = NetWeightSpec(
            net_name=na, w_c=max_wc, w_r=max_wr, is_aggressor=agg, role=wa.role, reason=wa.reason
        )
        calibrated[nb] = NetWeightSpec(
            net_name=nb, w_c=max_wc, w_r=max_wr, is_aggressor=agg, role=wb.role, reason=wb.reason
        )

    return calibrated


def _parse_cli_json_weights(
    raw_stdout: str,
    *,
    top_cell: str,
    all_nets: Sequence[str],
    sym_net_pairs: Sequence[Tuple[str, str]],
    power_set_lower: Set[str],
    ground_set_lower: Set[str],
    fallback_map: Mapping[str, NetWeightSpec],
) -> Dict[str, NetWeightSpec]:
    obj = _extract_json_object(raw_stdout)
    nets_dict = obj.get("nets") if isinstance(obj.get("nets"), Mapping) else obj
    if not isinstance(nets_dict, Mapping):
        raise ValueError("LLM JSON does not contain a 'nets' mapping")

    parsed: Dict[str, NetWeightSpec] = {}
    for k, v in nets_dict.items():
        if not isinstance(v, Mapping):
            continue
        parsed[str(k)] = NetWeightSpec(
            net_name=str(k),
            w_c=_clamp_weight(v.get("w_c", 5.0)),
            w_r=_clamp_weight(v.get("w_r", 4.0)),
            is_aggressor=_coerce_bool(v.get("is_aggressor", False)),
            role=str(v.get("role", "signal")),
            reason=str(v.get("reason", "")),
        )

    if not parsed:
        raise ValueError("LLM JSON 'nets' mapping had no valid entries")

    return _calibrate_weights(
        parsed,
        top_cell=top_cell,
        all_nets=all_nets,
        sym_net_pairs=sym_net_pairs,
        power_set_lower=power_set_lower,
        ground_set_lower=ground_set_lower,
        fallback_map=fallback_map,
    )


def save_net_weights_json(
    weights: Mapping[str, NetWeightSpec],
    meta: Mapping[str, Any],
    out_path: Union[str, Path],
) -> Path:
    """Persist calibrated net weights and metadata to a JSON file."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": dict(meta),
        "nets": {name: asdict(spec) for name, spec in sorted(weights.items())},
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_net_weights_json(path: Union[str, Path]) -> Tuple[Dict[str, NetWeightSpec], Dict[str, Any]]:
    """Load persisted net weights and metadata from JSON."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    meta = dict(raw.get("meta", {})) if isinstance(raw, Mapping) else {}
    nets_raw = raw.get("nets") if isinstance(raw.get("nets"), Mapping) else raw.get("weights", {})
    if not isinstance(nets_raw, Mapping):
        nets_raw = {
            k: v for k, v in raw.items() if k != "meta" and isinstance(v, Mapping)
        }
    weights: Dict[str, NetWeightSpec] = {}
    for net_name, entry in nets_raw.items():
        if not isinstance(entry, Mapping):
            continue
        weights[str(net_name)] = NetWeightSpec(
            net_name=str(entry.get("net_name", net_name)),
            w_c=_clamp_weight(entry.get("w_c", 5.0)),
            w_r=_clamp_weight(entry.get("w_r", 4.0)),
            is_aggressor=_coerce_bool(entry.get("is_aggressor", False)),
            role=str(entry.get("role", "signal")),
            reason=str(entry.get("reason", "")),
        )
    return (weights, meta)


def _invoke_cli_once(
    cli_name: str,
    prompt: str,
    timeout_sec: int,
    *,
    agy_model: Optional[str] = "gemini-4-carbon-low",
) -> Tuple[Optional[str], Optional[str]]:
    exe = _find_cli_executable(cli_name)
    if not exe:
        return (None, f"{cli_name}: executable not found")

    env = os.environ.copy()
    for k, v in DEFAULT_PROXY_ENV.items():
        if not env.get(k):
            env[k] = v

    model_attempts: List[Optional[str]] = (
        [agy_model, None] if (cli_name.lower().strip() == "agy" and agy_model) else [None]
    )
    last_err: Optional[str] = None
    for model_choice in model_attempts:
        cmd = _build_cli_command(cli_name, exe, prompt, agy_model=model_choice)
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return (None, f"{cli_name}: timed out after {timeout_sec}s")
        except OSError as exc:
            return (None, f"{cli_name}: OS error {exc}")

        if proc.returncode == 0:
            return (proc.stdout, None)

        err = (proc.stderr or proc.stdout or "").strip()[:240]
        last_err = f"{cli_name}: exit={proc.returncode} ({err})"
        if model_choice is not None and "model" in err.lower():
            continue
        return (None, last_err)

    return (None, last_err)


def resolve_net_weights(
    *,
    netlist_text: str = "",
    top_cell: str = "",
    nets: Optional[Mapping[str, Sequence[Any]]] = None,
    sym_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    sym_net_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    power_nets: Optional[Iterable[str]] = None,
    ground_nets: Optional[Iterable[str]] = None,
    llm_cli: str = "auto",
    net_weights_json: Optional[Union[str, Path]] = None,
    cache_dir: Optional[Union[str, Path]] = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
    refresh: bool = False,
    timeout_sec: int = 45,
    agy_model: Optional[str] = "gemini-4-carbon-low",
) -> Dict[str, NetWeightSpec]:
    """Resolve calibrated per-net `(w_c, w_r, is_aggressor)` routing weights via JSON/cache/CLI/fallback."""
    norm_nets = _normalize_nets_map(nets, netlist_text)
    sym_pairs_list = [(str(a), str(b)) for a, b in (sym_pairs or ())]
    sym_net_list = [(str(a), str(b)) for a, b in (sym_net_pairs or ())]
    pwr_set = {str(x) for x in (power_nets if power_nets is not None else DEFAULT_POWER_NETS)}
    gnd_set = {str(x) for x in (ground_nets if ground_nets is not None else DEFAULT_GROUND_NETS)}
    pwr_lower = {x.lower() for x in pwr_set}
    gnd_lower = {x.lower() for x in gnd_set}

    all_nets = list(norm_nets.keys())
    fallback = topological_fallback(
        top_cell=top_cell,
        nets=norm_nets,
        sym_net_pairs=sym_net_list,
        power_set_lower=pwr_lower,
        ground_set_lower=gnd_lower,
    )

    # 1. Explicit pre-computed JSON override
    if net_weights_json is not None and not refresh:
        jpath = Path(net_weights_json)
        if jpath.is_file():
            loaded, _ = load_net_weights_json(jpath)
            return _calibrate_weights(
                loaded,
                top_cell=top_cell,
                all_nets=all_nets,
                sym_net_pairs=sym_net_list,
                power_set_lower=pwr_lower,
                ground_set_lower=gnd_lower,
                fallback_map=fallback,
            )

    cache_key = _build_cache_key(
        top_cell=top_cell,
        netlist_text=netlist_text,
        norm_nets=norm_nets,
        sym_pairs=sym_pairs_list,
        sym_net_pairs=sym_net_list,
        power_nets=pwr_set,
        ground_nets=gnd_set,
    )
    cdir = Path(cache_dir) if cache_dir is not None else None
    cpath = _cache_file_path(cdir, top_cell, cache_key) if cdir is not None else None

    # 2. Persistent cache lookup
    if use_cache and not refresh and cpath is not None and cpath.is_file():
        loaded, _ = load_net_weights_json(cpath)
        return _calibrate_weights(
            loaded,
            top_cell=top_cell,
            all_nets=all_nets,
            sym_net_pairs=sym_net_list,
            power_set_lower=pwr_lower,
            ground_set_lower=gnd_lower,
            fallback_map=fallback,
        )

    cli_mode = llm_cli.lower().strip()
    if cli_mode not in ("auto", "agy", "claude", "gemini", "qwen", "off"):
        raise ValueError(f"Unsupported llm_cli option: {llm_cli!r}")

    resolved: Optional[Dict[str, NetWeightSpec]] = None
    source = "topological_fallback"
    cli_used: Optional[str] = None
    errors: List[str] = []

    if cli_mode != "off" and all_nets:
        prompt = _build_prompt(
            top_cell=top_cell,
            netlist_text=netlist_text,
            norm_nets=norm_nets,
            sym_pairs=sym_pairs_list,
            sym_net_pairs=sym_net_list,
            power_set=pwr_set,
            ground_set=gnd_set,
        )
        candidates = list(CLI_AUTO_ORDER) if cli_mode == "auto" else [cli_mode]
        for cname in candidates:
            stdout, err = _invoke_cli_once(cname, prompt, timeout_sec=timeout_sec, agy_model=agy_model)
            if stdout is None:
                if err:
                    errors.append(err)
                continue
            try:
                resolved = _parse_cli_json_weights(
                    stdout,
                    top_cell=top_cell,
                    all_nets=all_nets,
                    sym_net_pairs=sym_net_list,
                    power_set_lower=pwr_lower,
                    ground_set_lower=gnd_lower,
                    fallback_map=fallback,
                )
                source = f"cli:{cname}"
                cli_used = cname
                break
            except Exception as exc:
                errors.append(f"{cname}: parse error ({exc})")

    if resolved is None:
        resolved = fallback

    if cpath is not None:
        meta = {
            "top_cell": top_cell,
            "cache_key": cache_key,
            "source": source,
            "cli_used": cli_used,
            "llm_cli_requested": cli_mode,
            "sym_net_pairs": [list(p) for p in sym_net_list],
            "errors": errors,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        save_net_weights_json(resolved, meta, cpath)

    return resolved
