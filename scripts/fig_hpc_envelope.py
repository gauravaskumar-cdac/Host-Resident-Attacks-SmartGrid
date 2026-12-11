# -*- coding: utf-8 -*-
"""'Benign envelope vs malware' per HPC counter, for each architecture.
The shaded band is the benign operating range (5th-95th percentile of ALL benign windows,
pooled over the four benign workloads) for that counter; the red line is the malware run's
median trace over its 20 windows. A counter separates malware iff its trace leaves the band."""
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
import glob, os, numpy as np, pandas as pd
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

SCR=os.path.join(ROOT, "figures")
ARCHS=[("IEEE-14",os.path.join(ROOT, "datasets", "ieee14_3080windows"),"ieee14"),
       ("IEEE-39",os.path.join(ROOT, "datasets", "ieee39_3080windows"),"ieee39"),
       ("IEEE-118",os.path.join(ROOT, "datasets", "ieee118_3080windows"),"ieee118")]
FEATS=[("clk_ps","Core cycles /s"),("inst_ps","Instructions /s"),
       ("br_ps","Branches /s"),("llcmiss_ps","LLC misses /s"),
       ("brmiss_ps","Branch mispred. /s"),("agg_ps","Aggregate samples /s"),
       ("ipc","IPC"),("llc_missrate","LLC miss rate"),
       ("br_missrate","Branch miss rate"),("br_density","Branch density")]
BAND="#cfe6cf"; ATK_C="#c0603a"

mpl.rcParams.update({"savefig.dpi":300,"figure.dpi":140,"font.size":8.5,"font.family":"DejaVu Sans",
 "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.7,
 "axes.titlesize":9.5,"xtick.labelsize":7.6,"ytick.labelsize":7.4})

def load(folder):
    df=pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(folder,"phase1_*.csv"))],ignore_index=True)
    df=df[df.elapsed_s>0].copy(); el=df.elapsed_s.astype(float)
    safe=lambda a,b:a/(b.replace(0,np.nan))
    df["clk_ps"]=df.cpu_clk/el; df["inst_ps"]=df.inst_ret/el; df["br_ps"]=df.br_inst/el
    df["llcmiss_ps"]=df.llc_miss/el; df["brmiss_ps"]=df.br_miss/el; df["agg_ps"]=df.cpu2_agg/el
    df["ipc"]=safe(df.inst_ret,df.cpu_clk).fillna(0); df["llc_missrate"]=safe(df.llc_miss,df.llc_ref).fillna(0)
    df["br_missrate"]=safe(df.br_miss,df.br_inst).fillna(0); df["br_density"]=safe(df.br_inst,df.inst_ret).fillna(0)
    df["is_attack"]=pd.to_numeric(df["is_attack"],errors="coerce").fillna(0).astype(int)
    return df

for name,folder,tag in ARCHS:
    df=load(folder)
    ben=df[df.is_attack==0]; mal=df[df.label=="attack_malware"]
    fig,axs=plt.subplots(5,2,figsize=(8.0,11.0)); axs=axs.ravel()
    for ax,(col,disp) in zip(axs,FEATS):
        lo,hi=np.nanpercentile(ben[col].values,[5,95])
        m=mal.groupby("win_idx")[col].median(); idx=sorted(m.index)
        ax.axhspan(lo,hi,color=BAND,alpha=0.7,zorder=0)
        ax.plot(np.arange(1,len(idx)+1),m.reindex(idx).values,"-s",color=ATK_C,lw=1.5,ms=3,zorder=3)
        ax.set_title(disp,pad=3); ax.grid(alpha=0.2); ax.margins(x=0.03)
        ymin=min(lo,np.nanmin(m.values)); ymax=max(hi,np.nanmax(m.values)); pad=0.08*(ymax-ymin+1e-9)
        ax.set_ylim(ymin-pad,ymax+pad)
    for ax in axs[8:]: ax.set_xlabel("Malware-run window index",fontsize=8)
    handles=[Patch(fc=BAND,alpha=0.7,label="Benign operating range (5th–95th pct)"),
             Line2D([0],[0],color=ATK_C,marker="s",ms=4,lw=1.5,label="Malware run")]
    fig.legend(handles=handles,loc="upper center",ncol=2,fontsize=8.5,frameon=False,bbox_to_anchor=(0.5,0.999))
    fig.suptitle(f"HPC counters: benign envelope vs malware — {name}",fontsize=10.5,y=0.978)
    fig.tight_layout(rect=[0,0,1,0.965],h_pad=1.4,w_pad=2.0)
    out=os.path.join(ROOT, "figures", f"figE7_envelope_{tag}.png")
    fig.savefig(out,bbox_inches="tight",pad_inches=0.06)
    fig.savefig(os.path.join(SCR,f"figE7_envelope_{tag}.png"),bbox_inches="tight",pad_inches=0.06)
    plt.close(fig); print("wrote",out)
