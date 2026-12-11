# -*- coding: utf-8 -*-
r"""Tier-A figures: PCA projection, feature correlation heatmap, per-attack radar.
    python tier_a_figures.py C:\grid_v2 C:\grid_v2\paper_figures
"""
import sys, os, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

INP = sys.argv[1] if len(sys.argv)>1 else r"C:\grid_v2"
OUT = sys.argv[2] if len(sys.argv)>2 else r"C:\grid_v2\paper_figures"
os.makedirs(OUT, exist_ok=True)
BEN="#1f6f8b"; ATK="#b4362f"
plt.rcParams.update({"font.size":11,"axes.titlesize":12,"axes.labelsize":11.5})

df=pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(INP,"phase1_*.csv"))],ignore_index=True)
df=df[df["elapsed_s"]>0].copy(); el=df["elapsed_s"].astype(float)
def safe(a,b): return a/(b.replace(0,np.nan))
df["clk_ps"]=df.cpu_clk/el; df["inst_ps"]=df.inst_ret/el; df["br_ps"]=df.br_inst/el
df["llcmiss_ps"]=df.llc_miss/el; df["brmiss_ps"]=df.br_miss/el; df["agg_ps"]=df.cpu2_agg/el
df["ipc"]=safe(df.inst_ret,df.cpu_clk).fillna(0)
df["llc_missrate"]=safe(df.llc_miss,df.llc_ref).fillna(0)
df["br_missrate"]=safe(df.br_miss,df.br_inst).fillna(0)
df["br_density"]=safe(df.br_inst,df.inst_ret).fillna(0)
df["is_attack"]=pd.to_numeric(df["is_attack"],errors="coerce").fillna(0).astype(int)
HPC=["clk_ps","inst_ps","br_ps","llcmiss_ps","brmiss_ps","agg_ps",
     "ipc","llc_missrate","br_missrate","br_density"]
SHORT={"clk_ps":"Clock rate","inst_ps":"Instr. rate","br_ps":"Branch rate",
       "llcmiss_ps":"Cache-miss rate","brmiss_ps":"Br-mispred rate","agg_ps":"Sample rate",
       "ipc":"IPC","llc_missrate":"Cache miss\nfraction","br_missrate":"Branch mispred\nfraction",
       "br_density":"Branch\ndensity"}

def save(fig,name):
    p=os.path.join(OUT,name); fig.tight_layout(); fig.savefig(p,dpi=300,facecolor="white")
    plt.close(fig); print("wrote",p)

# ---------- Fig A1: PCA projection ----------
X=StandardScaler().fit_transform(df[HPC].values)
pc=PCA(n_components=2,random_state=0); Z=pc.fit_transform(X)
ev=pc.explained_variance_ratio_*100
fig,ax=plt.subplots(figsize=(7.4,5.6))
b=df.is_attack.values==0; a=~b
ax.scatter(Z[b,0],Z[b,1],s=34,c=BEN,alpha=.6,edgecolors="none",label="Benign windows")
ax.scatter(Z[a,0],Z[a,1],s=38,c=ATK,alpha=.6,marker="^",edgecolors="none",label="Attack windows")
ax.set_xlabel("First principal component (%.1f%% of variance)"%ev[0])
ax.set_ylabel("Second principal component (%.1f%% of variance)"%ev[1])
ax.set_title("Two-dimensional projection of the ten hardware-counter features")
ax.legend(); save(fig,"figA1_pca_projection.png")

# ---------- Fig A2: correlation heatmap ----------
corr=df[HPC].corr()
labels=[SHORT[h].replace("\n"," ") for h in HPC]
fig,ax=plt.subplots(figsize=(8.2,7.0))
im=ax.imshow(corr.values,cmap="RdBu_r",vmin=-1,vmax=1)
ax.set_xticks(range(len(HPC))); ax.set_xticklabels(labels,rotation=45,ha="right",fontsize=9)
ax.set_yticks(range(len(HPC))); ax.set_yticklabels(labels,fontsize=9)
for i in range(len(HPC)):
    for j in range(len(HPC)):
        v=corr.values[i,j]
        ax.text(j,i,"%.2f"%v,ha="center",va="center",fontsize=7.5,
                color=("white" if abs(v)>0.6 else "black"))
cb=fig.colorbar(im,ax=ax,fraction=0.046,pad=0.04); cb.set_label("Pearson correlation coefficient")
ax.set_title("Correlation between hardware performance counter features")
save(fig,"figA2_feature_correlation.png")

# ---------- Fig A3: per-attack radar / signature ----------
RAD=["ipc","llc_missrate","br_missrate","br_density","agg_ps"]
RLAB=["Instructions\nper cycle","Cache miss\nrate","Branch mispred.\nrate",
      "Branch\ndensity","Sample rate\n(activity)"]
# normalise each feature to 0..1 across labels for comparability on one radar
prof=df.groupby("label")[RAD].mean()
norm=(prof-prof.min())/(prof.max()-prof.min()+1e-12)
show=[("benign_light","Benign",BEN,"-"),
      ("attack_malware","Co-resident malware",ATK,"-"),
      ("attack_inproc","In-process attack","#b3641b","--"),
      ("attack_mimic","Evasive mimic","#2f7d4f",":")]
ang=np.linspace(0,2*np.pi,len(RAD),endpoint=False).tolist(); ang+=ang[:1]
fig,ax=plt.subplots(figsize=(7.4,6.6),subplot_kw=dict(polar=True))
for lab,name,color,style in show:
    if lab not in norm.index: continue
    vals=norm.loc[lab,RAD].tolist(); vals+=vals[:1]
    ax.plot(ang,vals,linestyle=style,color=color,lw=2.2,label=name)
    ax.fill(ang,vals,color=color,alpha=0.08)
ax.set_xticks(ang[:-1]); ax.set_xticklabels(RLAB,fontsize=9.5)
ax.set_yticks([0,0.5,1.0]); ax.set_yticklabels(["low","mid","high"],fontsize=8)
ax.set_ylim(0,1.05)
ax.set_title("Micro-architectural signature of each workload type",pad=24,fontsize=12.5)
ax.legend(loc="upper right",bbox_to_anchor=(1.28,1.12),fontsize=9.5)
save(fig,"figA3_attack_signature_radar.png")

print("\nTier-A figures written to:",os.path.abspath(OUT))
