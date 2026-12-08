* Generic-cell compatibility alternative. S2 and S connect to the same source net.
.subckt double_tail_comparator VDD VSS clkb voutp voutn clk vinp vinn
XM1 net3 vinp net0 net0 VSS N65_NCH_W200_L65_NF2
XM10 voutn net1 VSS VSS VSS N65_NCH_W200_L65_NF2
XM2 net1 vinn net0 net0 VSS N65_NCH_W200_L65_NF2
XM3 net3 clk VDD VDD VDD N65_PCH_W200_L65_NF2
XM4 net1 clk VDD VDD VDD N65_PCH_W200_L65_NF2
XM5 voutp voutn net2 net2 VDD N65_PCH_W200_L65_NF2
XM6 voutn voutp net2 net2 VDD N65_PCH_W200_L65_NF2
XM7 voutp voutn VSS VSS VSS N65_NCH_W200_L65_NF2
XM8 voutn voutp VSS VSS VSS N65_NCH_W200_L65_NF2
XM9 voutp net3 VSS VSS VSS N65_NCH_W200_L65_NF2
XMT1 net0 clk VSS VSS VSS N65_NCH_W200_L65_NF2
XMT2 net2 clkb VDD VDD VDD N65_PCH_W200_L65_NF2
.ends double_tail_comparator
