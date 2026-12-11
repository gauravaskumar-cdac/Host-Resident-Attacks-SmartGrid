# -*- coding: utf-8 -*-
"""Three comparative HPC figures for the results section.
H1: IEEE-14, nominal(benign-light) -> malware, all 10 HPC counters.
H2: two counters, nominal -> malware, for all three architectures.
H3: IEEE-14, all 10 counters across all 9 scenarios (fingerprint heatmap)."""
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
import glob, os, numpy as np, pandas as pd
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SCR=os.path.join(ROOT, "figures")
FIG=os.path.join(ROOT, "figures")
ARCHS=[("IEEE-14",os.path.join(ROOT, "datasets", "ieee14_3080windows")),
       ("IEEE-39",os.path.join(ROOT, "datasets", "ieee39_3080windows")),
       ("IEEE-118",os.path.join(ROOT, "datasets", "ieee118_3080windows"))]
FEATS=[("clk_ps","Core-clock samples /s"),("inst_ps","Instr.-retired samples /s"),
       ("br_ps","Branch samples /s"),("llcmiss_ps","LLC-miss samples /s"),
       ("brmiss_ps","Branch-mispred. samples /s"),("agg_ps","Aggregate samples /s"),
       ("ipc","IPC"),("llc_missrate","LLC miss rate"),
       ("br_missrate","Branch miss rate"),("br_density","Branch density")]
SCEN=["benign_light","benign_heavy","benign_branchy","benign_stream",
      "attack_inproc","attack_malware","attack_mimic","attack_phys","attack_mask"]
SLAB=["Light","Heavy","Branchy","Stream","In-proc","Malware","Mimic","Setpoint","UC6 mask"]
BEN_C="#4f9d69"; ATK_C="#c0603a"
mpl.rcParams.update({"savefig.dpi":300,"figure.dpi":140,"font.size":8.6,"font.family":"DejaVu Sans",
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
    return df

def trace(ax,df,col,ben="benign_light",atk="attack_malware",legend=False):
    b=df[df.label==ben].groupby("win_idx")[col].median(); a=df[df.label==atk].groupby("win_idx")[col].median()
    idx=sorted(set(b.index)&set(a.index)); n=len(idx); bx=np.arange(1,n+1); ax_x=np.arange(n+1,2*n+1)
    ax.plot(bx,b.reindex(idx).values,"-o",color=BEN_C,lw=1.5,ms=3,label="benign (nominal)")
    ax.plot(ax_x,a.reindex(idx).values,"-s",color=ATK_C,lw=1.5,ms=3,label="malware")
    ax.axvline(n+0.5,color="#a83232",lw=1.0,ls="--")
    ax.grid(alpha=0.2); ax.margins(x=0.03)
    if legend: ax.legend(loc="upper left",fontsize=7.2,frameon=False)

# ---------- H1: IEEE-14, all 10 counters, nominal -> malware ----------
df14=load(ARCHS[0][1])
fig,axs=plt.subplots(5,2,figsize=(8.0,11.0)); axs=axs.ravel()
for i,(ax,(col,disp)) in enumerate(zip(axs,FEATS)):
    trace(ax,df14,col,legend=(i==0)); ax.set_title(disp,pad=3)
for ax in axs[8:]: ax.set_xlabel("Window index  (nominal benign -> malware run)",fontsize=8)
fig.suptitle("IEEE-14: HPC counters under nominal operation, then co-resident malware\n"
             "(dashed = malware onset; benign baseline = nominal control-loop load)",fontsize=10.3,y=0.996)
fig.tight_layout(rect=[0,0,1,0.972],h_pad=1.4,w_pad=2.0)
fig.savefig(os.path.join(FIG,"figH1_ieee14_allhpc.png"),bbox_inches="tight",pad_inches=0.06)
fig.savefig(os.path.join(SCR,"figH1_ieee14_allhpc.png"),bbox_inches="tight",pad_inches=0.06)
plt.close(fig); print("wrote figH1")

# ---------- H2: two counters x three architectures ----------
TWO=[("clk_ps","Core-clock samples /s"),("llc_missrate","LLC miss rate")]
fig,axs=plt.subplots(2,3,figsize=(9.6,5.4))
for r,(col,disp) in enumerate(TWO):
    for c,(name,folder) in enumerate(ARCHS):
        ax=axs[r,c]; df=load(folder) if r==0 and False else load(folder)
        trace(ax,df,col,legend=(r==0 and c==0))
        if r==0: ax.set_title(name,fontsize=10,pad=4)
        if c==0: ax.set_ylabel(disp,fontsize=9.5)
        if r==1: ax.set_xlabel("window (nominal -> malware)",fontsize=8)
fig.suptitle("Two HPC counters, nominal operation then malware, across the three architectures",
             fontsize=10.6,y=0.999)
fig.tight_layout(rect=[0,0,1,0.955],h_pad=1.6,w_pad=1.8)
fig.savefig(os.path.join(FIG,"figH2_twocounters_3arch.png"),bbox_inches="tight",pad_inches=0.06)
fig.savefig(os.path.join(SCR,"figH2_twocounters_3arch.png"),bbox_inches="tight",pad_inches=0.06)
plt.close(fig); print("wrote figH2")

# ---------- H3: IEEE-14 scenario x counter fingerprint heatmap ----------
med=df14.groupby("label")[[c for c,_ in FEATS]].median().reindex(SCEN)
M=med.values.T  # counters x scenarios
Mn=np.zeros_like(M,dtype=float)
for i in range(M.shape[0]):
    lo,hi=np.nanmin(M[i]),np.nanmax(M[i]); Mn[i]=(M[i]-lo)/(hi-lo+1e-12)
def fmt(v):
    if v>=10000: return f"{v/1000:.0f}k"
    if v>=100: return f"{v:.0f}"
    if v>=1: return f"{v:.1f}"
    if v>=0.01: return f"{v:.3f}"
    return f"{v:.4f}"
fig,ax=plt.subplots(figsize=(9.2,5.6))
cmap=LinearSegmentedColormap.from_list("bl",["#f5f7fb","#9dc3e6","#2f6db0","#173e66"])
im=ax.imshow(Mn,cmap=cmap,aspect="auto",vmin=0,vmax=1)
ax.set_xticks(range(len(SLAB))); ax.set_xticklabels(SLAB,rotation=30,ha="right",fontsize=8.6)
ax.set_yticks(range(len(FEATS))); ax.set_yticklabels([d for _,d in FEATS],fontsize=8.6)
ax.axvline(3.5,color="#333",lw=1.2)  # benign | attack divider
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j,i,fmt(M[i,j]),ha="center",va="center",fontsize=6.6,
                color="white" if Mn[i,j]>0.55 else "#222")
ax.set_title("IEEE-14: HPC counter median by scenario (benign | attack)\n"
             "cell colour = value normalized per counter; text = raw median",fontsize=10.2,pad=8)
cb=fig.colorbar(im,ax=ax,fraction=0.025,pad=0.02); cb.set_label("per-counter normalized",fontsize=8)
cb.ax.tick_params(labelsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIG,"figH3_ieee14_scenario_heatmap.png"),bbox_inches="tight",pad_inches=0.08)
fig.savefig(os.path.join(SCR,"figH3_ieee14_scenario_heatmap.png"),bbox_inches="tight",pad_inches=0.08)
plt.close(fig); print("wrote figH3")
print("done")
