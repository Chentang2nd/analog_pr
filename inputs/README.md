# N65 input qualification package

This is a restricted, PDK-derived input candidate for the original PANDA native kernels. It is not a complete technology qualification or a signoff result. No complete PDK is included.

- `topology_clean.sp`: 12 MOS, each L=65nm, W per finger=200nm, nf=2, m=1. Effective width 400nm.
- `pcells/`: 12 flattened, 1nm DBU instance GDS files. Native transistor geometry is unchanged. Routing labels are normalized to layer131 over physical M1(layer31).
- Both physically separate source contacts are labeled S. The native backend must route both. `gds_validation.json` checks all 60 terminal positions, including the second source contact.
- `lef.json`: N65 layer mapping and full-stack diagnostic scalar rules with explicit `rule_provenance.json`. Metal spacing uses the conservative 1.5um maximum of the provided width/parallel-length tables. This can increase area significantly. All conditional area/EOL/density/notch/redundancy checks remain the responsibility of local Calibre.
- `stdcell.json` is empty for the built-in nch/pch MOS path; it is still a required file.
- `placepr.json`, `allconfig.json`: explicit optimization/routing settings. Five transistor pairs and two unpaired island members are supplied in `multi_symmetric_group.json`; this is an engineering constraint, not a claim of automatic symmetry detection.
- `topology_generic.sp`, `generic_pcells/`, `stdcell_generic.json`: alternative generic-cell adapter, exposing D,G,S,S2,B in that order; S and S2 attach to the same net. Use only after verifying generic-cell placement behavior. Do not feed this netlist to circuit simulation; use `lvs_effective_width.sp` for foundry LVS comparison.

`run_native.py placement --kernel-root /content/PANDA/pr_kernel` launches the actual placement binary and retains its log. `run_native.py routing --kernel-root ...` consumes placement's `db_size_information.json` and retains its log. Set LD_LIBRARY_PATH to the separately verified LibTorch directory before launch. No LD_PRELOAD shims or custom layout fallback are used.

Success criteria: all native inputs parsed with no empty pin warnings; real placement output with 12 devices; native routing creates nonempty GDS; local Calibre DRC/LVS validates that newly produced output. Previous custom-routed layout results do not qualify this output.

## Native runtime correction, 2026-11-16

Real backend execution proves rule widths/spacings are supplied in micrometres, although GDS/raw coordinate and routing config dimensions are nanometres. The earlier package rule scale was incorrect for postplacement power/guard generation; this package corrects it. The backend hardcodes M6 power stripes. io now contains only VDD/VSS; lvs_pins still lists all eight external ports. Full stack mappings are supplied.

**BLOCKER: ALGORITHM DIAGNOSTIC ONLY.** The backend uses one global via cut size; N65 VIA1-4 need100nm but VIA5 needs360nm. The retained100nm global cut is invalid onVIA5. Actual M6/VIA5 widths and spacings are recorded, but cannot fix that generator limitation. Do not call any generated layout DRC/LVS-qualified without resolving this and running local Calibre. No valid full-stack completion is claimed.
