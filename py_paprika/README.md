# `py_paprika` — Modular Python Reproduction of PANDA's `Paprika` Analog Placement Backend

`py_paprika` is a standalone, modular Python (`uv`) implementation of **PANDA**'s analog IC placement & post-placement kernel (`Paprika` / `pr_kernel/placement`), engineered for closed-loop interoperability with `py_sageroute` (SAGERoute 1.0/2.0 detailed router).

## Architecture Overview

| Module | Responsibility |
|---|---|
| `src/py_paprika/db.py` | 1-nm integer DBU `Box`, `PlacementRules`, `SharedConfig`, `PlacePRConfig`, `PlaceHierDB`, `compute_net_sensitivity_weights`, `synthesize_aspect_variants`, and exact $D_4$ `transform_point_panda` / `mirror_partner_orientation` algebra |
| `src/py_paprika/gds_io.py` | Pure-Python binary GDSII stream reader, writer, and `ENDLIB` / record auditor (`audit_gds_file`) |
| `src/py_paprika/parsers.py` | Parsers for `lef.json`, `allconfig.json`, `placepr.json`, SPICE `.subckt` netlists, `multi_symmetric_group.json`, PCell `.gds` templates (with `__v*.gds` soft-macro variants), and `validate_placement_pr` |
| `src/py_paprika/hb_tree.py` | Hierarchical `HB*-Tree`, `SymmetryIsland` (`ASF-B*-Tree` + 4 peripheral contour groups `TOP/BOTTOM/RIGHT/LEFT`), and polarity-aware skyline packing |
| `src/py_paprika/sa_placer.py` | Adaptive `SAPlacer` with ALNS operator weights, acceptance-rate cooling, mild reheat, sensitivity-weighted HPWL, and all 9 `Paprika::SAPlace` perturbation actions (`0..8`) |
| `src/py_paprika/analytical_placer.py` | Vectorized NumPy MAGICAL-style Augmented-Lagrangian nonlinear global placer (`LSEWL` + quartic bell overlap, 0-nm proximal symmetry projection `_project_symmetry_subspace`) + CP-SAT minimum-displacement legalizer |
| `src/py_paprika/cpsat_placer.py` | Google OR-Tools CP-SAT exact placement (`AddNoOverlap2D` + shape-grouped `NewOptionalFixedSizeIntervalVar` + exact symmetry + single-NWELL polarity bands) & minimum-displacement legalizer |
| `src/py_paprika/post_place.py` | Contiguous PMOS `NWELL` (`NW`) synthesis, peripheral P+ `VSS` Guard Ring (`OD/PP/CO/M1`), and `M6` `VDD`/`VSS` horizontal Power Stripes |
| `src/py_paprika/verifier.py` | Independent disk GDSII geometric verifier (`0` overlaps, `0 nm` port/OD symmetry error, NWELL enclosure/separation, `0` inter-net shorts/DRC) |
| `src/py_paprika/exporter.py` | Exporters for `<top>.gp.gds`, `<top>.pp.gds`, `gp.json`, `pp.json`, `db_size_information.json`, and `placement_summary.json` |
| `src/py_paprika/cli.py` | Native PANDA-compatible CLI (`--techfile`, `--paramfile`, `--placepr`, `--result`, `--mode {hybrid,cpsat,sa,analytical}`) |

## Key Engineering Fixes Over Native `Paprika` ELF

1. **Exact $D_4$ Mirror Partner Orientation (`0 nm` Port & OD Symmetry Error)**:
   - Native `Paprika` pairs `rotate_time=90, mirror_flag=1` with `rotate_time=90, mirror_flag=0`, introducing a vertical Y-flip asymmetry on `90°`-rotated differential pairs.
   - `mirror_partner_orientation(rot, mir, vertical_axis=True)` enforces `(360 - rot) % 360, 1 - mir` (`90°, mir=0 <-> 270°, mir=1`), achieving **0 nm** port (`D/G/S/B`) and `OD` reflection error across all 5 symmetric pairs (`M1/M2`, `M3/M4`, `M5/M6`, `M7/M8`, `M9/M10`).
2. **Safe Empty `external_nodes_index_` Guards on SA Actions `0` & `1`**:
   - When all devices belong to symmetry islands (`external_nodes_index_ == []`), actions `0 (swap_external)` and `1 (move_external)` safely return a no-op instead of dereferencing an empty vector (`SIGSEGV` exit code `-11`).

## Quick Start (`uv`)

```powershell
# 1. Run test suite (8/8 passing)
uv run pytest -v

# 2. Run N65 double_tail_comparator placement + post-placement
uv run py-paprika `
  --tech_json "..\inputs\lef.json" `
  --config_json "..\inputs\allconfig.json" `
  --placepr_json "..\inputs\placepr.json" `
  --netlist "..\inputs\topology_clean.sp" `
  --cell_gds_dir "..\inputs\pcells" `
  --multi_sym_json "..\inputs\multi_symmetric_group.json" `
  --symmetry_json "..\inputs\symmetry.json" `
  --sym_net_json "..\inputs\symmetric_net.json" `
  --stdcell_json "..\inputs\stdcell.json" `
  --top_cell "double_tail_comparator" `
  --mode hybrid `
  --output_dir "artifacts\n65_placement"

# 3. Closed-loop full P&R: route py_paprika's placement with py_sageroute
uv run --directory "..\py_sageroute" py-sageroute `
  --tech_json "..\inputs\lef.json" `
  --config_json "..\inputs\allconfig.json" `
  --netlist "..\inputs\topology_clean.sp" `
  --cell_gds_dir "..\inputs\pcells" `
  --sym_group_json "..\inputs\multi_symmetric_group.json" `
  --sym_net_json "..\inputs\symmetric_net.json" `
  --symmetry_json "..\inputs\symmetry.json" `
  --stdcell_json "..\inputs\stdcell.json" `
  --pp_gds "..\py_paprika\artifacts\n65_placement\double_tail_comparator.pp.gds" `
  --gp_gds "..\py_paprika\artifacts\n65_placement\double_tail_comparator.gp.gds" `
  --placement_json "..\py_paprika\artifacts\n65_placement\db_size_information.json" `
  --top_cell "double_tail_comparator" `
  --rule-mode pdk-accurate `
  --output_dir "..\py_paprika\artifacts\n65_full_pr_flow"
```

## Verified TSMC N65 Benchmark Summary (`double_tail_comparator`)

- **Placed Instances**: `12 / 12` (`5` PMOS + `7` NMOS, all on `5 nm` manufacturing grid)
- **Core Bounding Box (`hybrid` CP-SAT)**: `6.320 µm × 7.660 µm` (`48.4112 µm²`, down from `68.0974 µm²`), signal `HPWL = 41.505 µm` (down from `47.405 µm`)
- **Symmetry Verification**: `5 / 5` pairs (`M1/M2` .. `M9/M10`), **`0 nm`** bbox, port (`D/G/S/B`), and `OD` reflection error across `x = 4160 nm`
- **Post-Placement Verification**: `1` contiguous PMOS `NWELL` (`25/25` PMOS `OD` enclosed by `>= 160 nm`, `0` NMOS `OD` violations), `166` Guard-Ring `CO` cuts, `2` `M6` `VDD`/`VSS` Power Stripes, `0` inter-net shorts/DRC violations
- **Closed-Loop Full P&R (`py_paprika -> py_sageroute`)**: **`9 / 9`** multi-pin nets connected in **1 iteration** (`93` wires, `87` vias, `0` shorts, `100%` LVS port labels, `clk=0.940`, `net0=1.000`, `net1/net3=1.000`, `net2=1.000`, `voutp/voutn=0.905` symmetry ratios)
