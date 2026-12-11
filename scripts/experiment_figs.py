# -*- coding: utf-8 -*-
"""'During-experiment' raw-observable figures: how each measured channel behaves in benign
vs attack scenarios, across IEEE-14/39/118 and all attack types. Shows the physical basis of
detection (signal leaves its benign range) BEFORE any classifier. All from the raw CSVs."""
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
import glob, os, numpy as np, pandas as pd
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap

OUT=os.path.join(ROOT, "figures"); SCR=os.path.dirname(os.path.abspath(__file__))
ARCHS=[("IEEE-14",os.path.join(ROOT, "datasets", "ieee14_3080windows")),
       ("IEEE-39",os.path.join(ROOT, "datasets", "ieee39_3080windows")),
       ("IEEE-118",os.path.join(ROOT, "datasets", "ieee118_3080windows"))]
SCEN =["benign_light","benign_heavy","benign_branchy","benign_stream",
       "attack_inproc","attack_malware","attack_mimic","attack_phys","attack_mask"]
SLAB =["Light","Heavy","Branchy","Stream","In-proc","Malware","Mimic","Setpoint","UC6 mask"]
ATK  =["attack_inproc","attack_malware","attack_mimic","attack_phys","attack_mask"]
ALAB =["In-proc","Malware","Mimic","Setpoint","UC6 mask"]
BEN_C="#4f9d69"; ATK_C="#c0603a"; BAND="#cfe6cf"
mpl.rcParams.update({
 "savefig.dpi":300,"figure.dpi":140,"font.size":9,"font.family":"DejaVu Sans",
 "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.8,
 "axes.labelsize":9.3,"xtick.labelsize":8,"ytick.labelsize":8.2,
 "legend.fontsize":8,"legend.frameon":False,"axes.grid":True,"grid.alpha":0.2,"grid.linewidth":0.6})

def load(folder):
    df=pd.concat([pd.read_csv(x) for x in glob.glob(os.path.join(folder,"phase1_*.csv"))],ignore_index=True)
    df=df[df.elapsed_s>0].copy(); el=df.elapsed_s.astype(float)
    safe=lambda a,b:a/(b.replace(0,np.nan))
    df["agg_ps"]=df.cpu2_agg/el
    df["llc_missrate"]=safe(df.llc_miss,df.llc_ref).fillna(0)
    df["ipc"]=safe(df.inst_ret,df.cpu_clk).fillna(0)
    df["freq_clean"]=df.freq_g1.where((df.freq_g1>50)&(df.freq_g1<70))
    for c in ["exec_ms","kf_anomaly","phys_resid"]: df[c]=pd.to_numeric(df[c],errors="coerce")
    return df

def box_by_scenario(col, folders_data, ylabel, fname, band=None, ylim=None, logy=False):
    fig,axs=plt.subplots(3,1,figsize=(6.8,6.6),sharex=True)
    for ax,(name,df) in zip(axs,folders_data):
        data=[df[df.label==s][col].dropna().values for s in SCEN]
        pos=list(range(1,5))+list(range(6,11))   # gap between benign and attack groups
        try: bp=ax.boxplot(data,positions=pos,widths=0.62,showfliers=False,patch_artist=True,tick_labels=SLAB)
        except TypeError: bp=ax.boxplot(data,positions=pos,widths=0.62,showfliers=False,patch_artist=True,labels=SLAB)
        for i,bx in enumerate(bp["boxes"]):
            bx.set_facecolor(BEN_C if i<4 else ATK_C); bx.set_alpha(0.82); bx.set_edgecolor("#333"); bx.set_linewidth(0.7)
        for med in bp["medians"]: med.set_color("#111"); med.set_linewidth(1.1)
        for wh in bp["whiskers"]: wh.set_color("#666"); wh.set_linewidth(0.7)
        for cp in bp["caps"]: cp.set_color("#666")
        if band is not None: ax.axhspan(band[0],band[1],color=BAND,alpha=0.6,zorder=0)
        ax.axvline(5,color="#bbb",lw=0.8,ls=":")
        ax.set_ylabel(ylabel,fontsize=8.6); ax.set_title(name,fontsize=9.6,loc="left",pad=2)
        if logy: ax.set_yscale("log")
        if ylim: ax.set_ylim(*ylim)
        ax.grid(axis="x",visible=False)
    axs[-1].set_xticks(pos); axs[-1].set_xticklabels(SLAB,rotation=0)
    axs[-1].set_xlabel("Scenario   (benign  |  attack)")
    handles=[Patch(fc=BEN_C,alpha=0.82,label="Benign"),Patch(fc=ATK_C,alpha=0.82,label="Attack")]
    if band is not None: handles.append(Patch(fc=BAND,alpha=0.6,label="Benign range"))
    axs[0].legend(handles=handles,loc="upper left",ncol=3,fontsize=7.6)
    fig.tight_layout(h_pad=0.7)
    for d in (OUT,SCR): fig.savefig(os.path.join(d,fname),bbox_inches="tight",pad_inches=0.04)
    plt.close(fig); print("wrote",fname)

DATA=[(n,load(f)) for n,f in ARCHS]

# E1 frequency
box_by_scenario("freq_clean",DATA,"Frequency f (Hz)",band=(59.5,60.5),
                fname="figE1_frequency_by_scenario.png",ylim=(59.3,61.4))
# E2 compute: LLC miss rate (log to show the malware order-of-magnitude jump)
# benign band = 0..99th percentile of pooled benign LLC per... use fixed small band
box_by_scenario("llc_missrate",DATA,"LLC miss rate",band=(0,0.03),
                fname="figE2_llc_missrate_by_scenario.png",ylim=(1e-4,0.4),logy=True)
# E3 physics: Kalman anomaly
box_by_scenario("kf_anomaly",DATA,"Kalman anomaly (physics)",band=None,
                fname="figE3_kalman_by_scenario.png")

# E4 channel x attack complementarity (z-score of attack vs benign), per architecture
CHAN=[("Frequency","freq_dev"),("Compute load","agg_ps"),("Cache (LLC miss)","llc_missrate"),
      ("Timing (exec)","exec_ms"),("Physics (Kalman)","kf_anomaly")]
fig,axs=plt.subplots(1,3,figsize=(9.2,3.1))
cmap=LinearSegmentedColormap.from_list("z",["#f5f5f5","#f3d6a6","#d98a29","#a83232"])
for ax,(name,df) in zip(axs,DATA):
    df=df.copy(); df["freq_dev"]=(df.freq_clean-60).abs()
    ben=df[df.label.str.startswith("benign")]
    Z=np.zeros((len(CHAN),len(ATK)))
    for i,(_,col) in enumerate(CHAN):
        mu=ben[col].mean(); sd=ben[col].std()+1e-12
        for j,a in enumerate(ATK):
            Z[i,j]=abs(df[df.label==a][col].mean()-mu)/sd
    Zc=np.clip(Z,0,12)
    im=ax.imshow(Zc,cmap=cmap,vmin=0,vmax=12,aspect="auto")
    ax.set_xticks(range(len(ATK))); ax.set_xticklabels(ALAB,rotation=40,ha="right",fontsize=7.4)
    ax.set_yticks(range(len(CHAN))); ax.set_yticklabels([c[0] for c in CHAN],fontsize=7.6)
    ax.set_title(name,fontsize=9.6)
    for i in range(len(CHAN)):
        for j in range(len(ATK)):
            v=Zc[i,j]; txt=("12+" if Z[i,j]>=12 else ("%.0f"%v if v>=1 else "%.1f"%v))
            ax.text(j,i,txt,ha="center",va="center",fontsize=7.2,
                    color="white" if v>6 else "#333")
    ax.grid(False)
    if name!="IEEE-14": ax.set_yticklabels([])
cb=fig.colorbar(im,ax=axs,fraction=0.02,pad=0.02); cb.set_label("Deviation from benign (σ)",fontsize=8); cb.ax.tick_params(labelsize=7)
fig.suptitle("")
for d in (OUT,SCR): fig.savefig(os.path.join(d,"figE4_channel_attack_map.png"),bbox_inches="tight",pad_inches=0.05)
plt.close(fig); print("wrote figE4_channel_attack_map.png")

# E5/E6 during-experiment time traces: benign run -> attack run concatenated over window index
def trace(col, ben_lbl, atk_lbl, ylabel, band, fname, ylim=None):
    fig,axs=plt.subplots(3,1,figsize=(6.6,6.2),sharex=True)
    for ax,(name,df) in zip(axs,DATA):
        b=df[df.label==ben_lbl].groupby("win_idx")[col].median()
        a=df[df.label==atk_lbl].groupby("win_idx")[col].median()
        idx=sorted(set(b.index)&set(a.index)); n=len(idx)
        bx=np.arange(1,n+1); ax_x=np.arange(n+1,2*n+1)
        if band is not None: ax.axhspan(band[0],band[1],color=BAND,alpha=0.6,zorder=0)
        ax.plot(bx,b.reindex(idx).values,"-o",color=BEN_C,lw=1.6,ms=3.5,label="benign")
        ax.plot(ax_x,a.reindex(idx).values,"-s",color=ATK_C,lw=1.6,ms=3.5,label="attack")
        ax.axvline(n+0.5,color="#a83232",lw=1.2,ls="--")
        ax.text(n+0.7,ax.get_ylim()[1],"attack onset",color="#a83232",fontsize=7,va="top")
        ax.set_ylabel(ylabel,fontsize=8.6); ax.set_title(name,fontsize=9.6,loc="left",pad=2)
        if ylim: ax.set_ylim(*ylim)
        ax.grid(alpha=0.2)
    axs[-1].set_xlabel("Window index  (benign run  →  attack run)")
    axs[0].legend(loc="upper left",ncol=2,fontsize=7.8)
    fig.tight_layout(h_pad=0.7)
    for d in (OUT,SCR): fig.savefig(os.path.join(d,fname),bbox_inches="tight",pad_inches=0.04)
    plt.close(fig); print("wrote",fname)

trace("freq_clean","benign_heavy","attack_phys","Frequency f (Hz)",(59.5,60.5),
      "figE5_frequency_trace.png",ylim=(59.3,61.4))
trace("llc_missrate","benign_heavy","attack_malware","LLC miss rate",(0,0.03),
      "figE6_llc_trace.png",ylim=(-0.01,0.25))
print("done.")
