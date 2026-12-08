* LVS netlist exported by py_paprika (double_tail_comparator): active=12 dummies=12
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
DUM_N_1L VSS VSS VSS VSS nch l=65n w=200n nf=1 m=1
DUM_N_2R VSS VSS VSS VSS nch l=65n w=200n nf=1 m=1
DUM_N_3L VSS VSS VSS VSS nch l=65n w=200n nf=1 m=1
DUM_N_4R VSS VSS VSS VSS nch l=65n w=200n nf=1 m=1
DUM_N_5L VSS VSS VSS VSS nch l=65n w=200n nf=1 m=1
DUM_N_6R VSS VSS VSS VSS nch l=65n w=200n nf=1 m=1
DUM_P_7L VDD VDD VDD VDD pch l=65n w=200n nf=1 m=1
DUM_P_8R VDD VDD VDD VDD pch l=65n w=200n nf=1 m=1
DUM_P_9L VDD VDD VDD VDD pch l=65n w=200n nf=1 m=1
DUM_P_10R VDD VDD VDD VDD pch l=65n w=200n nf=1 m=1
DUM_P_11L VDD VDD VDD VDD pch l=65n w=200n nf=1 m=1
DUM_P_12R VDD VDD VDD VDD pch l=65n w=200n nf=1 m=1
.ends double_tail_comparator
