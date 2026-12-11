# -*- coding: utf-8 -*-
r"""
Publication figures from the logged CSVs (run on YOUR PC).
    python plot_results.py                 # uses C:\grid_fresh, writes .\figures\
    python plot_results.py C:\grid figs    # custom input folder / output folder
All axes use fully spelled-out words (no abbreviations) for the research paper.
"""
import sys, os, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

INP = sys.argv[1] if len(sys.argv)>1 else r"C:\grid_fresh"
OUT = sys.argv[2] if len(sys.argv)>2 else "figures"
os.makedirs(OUT, exist_ok=True)

files=glob.glob(os.path.join(INP,"phase1_*.csv"))
df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
df=df[df["elapsed_s"]>0].copy()
for c in ["freq_g1","cpu2_agg","elapsed_s","ipc","llc_missrate","br_density","win_idx","is_attack"]:
    df[c]=pd.to_numeric(df.get(c),errors="coerce")
df["hpc_rate"]=df["cpu2_agg"]/df["elapsed_s"]
ATTACK="#b4362f"; BENIGN="#1f6f8b"

def savefig(fig,name):
    p=os.path.join(OUT,name); fig.tight_layout(); fig.savefig(p,dpi=200,facecolor="white"); plt.close(fig); print("wrote",p)

# ---- Figure 1: frequency over time, one benign vs one attack run ----
fig,ax=plt.subplots(figsize=(8,4.6))
ben=df[df.label=="benign_light"].sort_values("win_idx")
atk=df[df.label=="attack_phys"].sort_values("win_idx")
if len(ben): ax.plot(ben["win_idx"],ben["freq_g1"],marker="o",color=BENIGN,label="Benign operation")
if len(atk): ax.plot(atk["win_idx"],atk["freq_g1"],marker="s",color=ATTACK,label="Under setpoint attack")
ax.axhspan(59.5,60.5,color="#2f7d4f",alpha=0.10)
ax.axhline(59.5,color="#b3641b",ls="--",lw=1.2); ax.axhline(60.5,color="#b3641b",ls="--",lw=1.2)
ax.text(0.3,60.55,"Safe operating band (59.5 to 60.5 Hertz)",fontsize=9,color="#b3641b")
ax.set_xlabel("Measurement window number",fontsize=12)
ax.set_ylabel("Grid frequency (Hertz)",fontsize=12)
ax.set_title("Grid frequency during benign operation versus a setpoint attack",fontsize=12,fontweight="bold")
ax.legend(fontsize=10); savefig(fig,"fig1_frequency_over_time.png")

# ---- Figure 2: HPC sample rate over time, benign vs malware ----
fig,ax=plt.subplots(figsize=(8,4.6))
ben=df[df.label=="benign_light"].sort_values("win_idx")
mal=df[df.label=="attack_malware"].sort_values("win_idx")
if len(ben): ax.plot(ben["win_idx"],ben["hpc_rate"],marker="o",color=BENIGN,label="Benign operation")
if len(mal): ax.plot(mal["win_idx"],mal["hpc_rate"],marker="s",color=ATTACK,label="Under co-resident malware")
ax.set_xlabel("Measurement window number",fontsize=12)
ax.set_ylabel("Hardware performance counter\nsample rate (samples per second)",fontsize=12)
ax.set_title("CPU hardware performance counters during benign operation versus attack",fontsize=12,fontweight="bold")
ax.legend(fontsize=10); savefig(fig,"fig2_hpc_over_time.png")

# ---- Figure 3: mean feature comparison, benign vs attack ----
feats=[("ipc","Instructions per cycle"),
       ("llc_missrate","Last-level cache miss rate"),
       ("br_density","Branch instruction density")]
gb=df.groupby(df.is_attack==1)
means_ben=[df[df.is_attack==0][f].mean() for f,_ in feats]
means_atk=[df[df.is_attack==1][f].mean() for f,_ in feats]
x=np.arange(len(feats)); w=0.38
fig,ax=plt.subplots(figsize=(8,4.6))
ax.bar(x-w/2,means_ben,w,color=BENIGN,label="Benign operation")
ax.bar(x+w/2,means_atk,w,color=ATTACK,label="Under attack")
ax.set_xticks(x); ax.set_xticklabels([n for _,n in feats],fontsize=10)
ax.set_ylabel("Mean feature value",fontsize=12)
ax.set_title("Average hardware-counter features: benign versus attack",fontsize=12,fontweight="bold")
ax.legend(fontsize=10); savefig(fig,"fig3_feature_means.png")

# ---- Figure 4: decision-space scatter (IPC vs cache miss rate) ----
fig,ax=plt.subplots(figsize=(7.6,5.2))
b=df[df.is_attack==0]; a=df[df.is_attack==1]
ax.scatter(b["ipc"],b["llc_missrate"],s=26,color=BENIGN,alpha=0.6,label="Benign windows",edgecolors="none")
ax.scatter(a["ipc"],a["llc_missrate"],s=30,color=ATTACK,alpha=0.6,marker="^",label="Attack windows",edgecolors="none")
ax.set_xlabel("Instructions per cycle",fontsize=12)
ax.set_ylabel("Last-level cache miss rate",fontsize=12)
ax.set_title("Separation of benign and attack windows in feature space",fontsize=12,fontweight="bold")
ax.legend(fontsize=10); savefig(fig,"fig4_feature_scatter.png")

print("\nAll figures written to:", os.path.abspath(OUT))
