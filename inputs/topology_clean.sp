* Target geometry: L65nm Wfinger200nm fingers2 m1. Native nf semantics must be checked against simulator/extractor.

.subckt double_tail_comparator VDD VSS clkb voutp voutn clk vinp vinn
M1 net3 vinp net0 VSS nch l=65n w=200n nf=2 m=1
M10 voutn net1 VSS VSS nch l=65n w=200n nf=2 m=1
M2 net1 vinn net0 VSS nch l=65n w=200n nf=2 m=1
M3 net3 clk VDD VDD pch l=65n w=200n nf=2 m=1
M4 net1 clk VDD VDD pch l=65n w=200n nf=2 m=1
M5 voutp voutn net2 VDD pch l=65n w=200n nf=2 m=1
M6 voutn voutp net2 VDD pch l=65n w=200n nf=2 m=1
M7 voutp voutn VSS VSS nch l=65n w=200n nf=2 m=1
M8 voutn voutp VSS VSS nch l=65n w=200n nf=2 m=1
M9 voutp net3 VSS VSS nch l=65n w=200n nf=2 m=1
MT1 net0 clk VSS VSS nch l=65n w=200n nf=2 m=1
MT2 net2 clkb VDD VDD pch l=65n w=200n nf=2 m=1
.ends double_tail_comparator
