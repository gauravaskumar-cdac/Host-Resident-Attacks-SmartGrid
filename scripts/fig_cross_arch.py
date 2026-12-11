# -*- coding: utf-8 -*-
"""Cross-architecture generalization figure (IEEE-14 / IEEE-39 / IEEE-118),
clean single-column style matching the other paper figures. Values are the measured
grouped-CV F1 scores from each dataset's detect_output.txt (PAPER_CORE.md §8.7)."""
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
import numpy as np, matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt

BEN="#2b6f8f"; AMB="#c07a1e"; GRN="#2e7d4f"; INK="#222222"
mpl.rcParams.update({
 "savefig.dpi":300,"figure.dpi":150,"font.size":9,"font.family":"DejaVu Sans",
 "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.8,
 "axes.labelsize":9,"xtick.labelsize":8.5,"ytick.labelsize":8.2,
 "legend.fontsize":8,"legend.frameon":False,"axes.grid":True,"grid.alpha":0.22,
 "grid.linewidth":0.6})

arch=["IEEE-14\n(5 gen)","IEEE-39\n(10 gen)","IEEE-118\n(54 gen)"]
# measured full grouped-CV F1 (from detect_output.txt of each dataset)
hpc =[0.988,0.996,0.976]
hpf =[0.989,0.996,0.919]
fus =[0.991,0.999,0.973]
x=np.arange(3); w=0.26
fig,ax=plt.subplots(figsize=(6.2,3.0))
b1=ax.bar(x-w, hpc, w, color=BEN, label="Compute (HPC) only")
b2=ax.bar(x,   hpf, w, color=AMB, label="HPC + frequency")
b3=ax.bar(x+w, fus, w, color=GRN, label="Full three-channel fusion")
for bs in (b1,b2,b3):
    for bb in bs:
        ax.text(bb.get_x()+bb.get_width()/2, bb.get_height()+0.002,
                f"{bb.get_height():.3f}", ha="center", fontsize=6.6, color=INK)
ax.set_xticks(x); ax.set_xticklabels(arch)
ax.set_ylabel("F1 score (grouped CV)")
ax.set_ylim(0.90,1.008)
ax.axhline(0.90, color="none")  # keep floor label clear
ax.legend(loc="upper center", bbox_to_anchor=(0.5,1.17), ncol=3, fontsize=7.4)
ax.grid(axis="x", visible=False)
ax.margins(x=0.04)
fig.savefig(os.path.join(ROOT, "figures", "figC1_cross_architecture.png"),
            bbox_inches="tight", pad_inches=0.02)
print("wrote figC1_cross_architecture.png (y-axis 0.90-1.0 to show the IEEE-118 frequency dip)")
