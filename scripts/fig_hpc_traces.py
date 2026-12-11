# -*- coding: utf-8 -*-
"""Time-traces (benign run -> malware run) for ALL ten HPC-derived features, IEEE-14.
Extends figE6 (LLC miss rate) to every counter we use."""
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
import glob, os, numpy as np, pandas as pd
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt

FOLD=os.path.join(ROOT, "datasets", "ieee14_3080windows")
OUT=os.path.join(ROOT, "figures", "figE7_hpc_traces.png")
SCR=os.path.join(ROOT, "figures", "figE7_hpc_traces.png")
BEN_LBL="benign_heavy"; ATK_LBL="attack_malware"
BEN_C="#4f9d69"; ATK_C="#c0603a"

df=pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(FOLD,"phase1_*.csv"))],ignore_index=True)
df=df[df.elapsed_s>0].copy(); el=df.elapsed_s.astype(float)
safe=lambda a,b:a/(b.replace(0,np.nan))
df["clk_ps"]=df.cpu_clk/el; df["inst_ps"]=df.inst_ret/el; df["br_ps"]=df.br_inst/el
df["llcmiss_ps"]=df.llc_miss/el; df["brmiss_ps"]=df.br_miss/el; df["agg_ps"]=df.cpu2_agg/el
df["ipc"]=safe(df.inst_ret,df.cpu_clk).fillna(0); df["llc_missrate"]=safe(df.llc_miss,df.llc_ref).fillna(0)
df["br_missrate"]=safe(df.br_miss,df.br_inst).fillna(0); df["br_density"]=safe(df.br_inst,df.inst_ret).fillna(0)

FEATS=[("clk_ps","Core cycles /s"),("inst_ps","Instructions /s"),
       ("br_ps","Branches /s"),("llcmiss_ps","LLC misses /s"),
       ("brmiss_ps","Branch mispred. /s"),("agg_ps","Aggregate samples /s"),
       ("ipc","IPC"),("llc_missrate","LLC miss rate"),
       ("br_missrate","Branch miss rate"),("br_density","Branch density")]

mpl.rcParams.update({"savefig.dpi":300,"figure.dpi":140,"font.size":8.5,"font.family":"DejaVu Sans",
 "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.7,
 "axes.titlesize":9.5,"xtick.labelsize":7.6,"ytick.labelsize":7.4})
fig,axs=plt.subplots(5,2,figsize=(8.0,11.0)); axs=axs.ravel()
for ax,(col,name) in zip(axs,FEATS):
    b=df[df.label==BEN_LBL].groupby("win_idx")[col].median()
    a=df[df.label==ATK_LBL].groupby("win_idx")[col].median()
    idx=sorted(set(b.index)&set(a.index)); n=len(idx)
    bx=np.arange(1,n+1); ax_x=np.arange(n+1,2*n+1)
    ax.plot(bx,b.reindex(idx).values,"-o",color=BEN_C,lw=1.5,ms=3,label="benign")
    ax.plot(ax_x,a.reindex(idx).values,"-s",color=ATK_C,lw=1.5,ms=3,label="malware")
    ax.axvline(n+0.5,color="#a83232",lw=1.0,ls="--")
    ax.set_title(name,pad=3); ax.grid(alpha=0.2); ax.margins(x=0.02)
axs[0].legend(loc="upper left",fontsize=7.4,frameon=False)
for ax in axs[8:]: ax.set_xlabel("Window index  (benign -> malware run)",fontsize=8)
fig.suptitle("HPC counter time-traces: benign run then malware run (IEEE-14; dashed = attack onset)",
             fontsize=10.5,y=0.997)
fig.tight_layout(rect=[0,0,1,0.985],h_pad=1.4,w_pad=2.0)
fig.savefig(OUT,bbox_inches="tight",pad_inches=0.06); fig.savefig(SCR,bbox_inches="tight",pad_inches=0.06)
print("wrote",OUT)
