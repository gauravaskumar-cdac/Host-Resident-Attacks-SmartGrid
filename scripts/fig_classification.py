# -*- coding: utf-8 -*-
"""Final ML classification results: predicted-attack rate per scenario for the supervised
Random Forest (full fusion) vs the label-free Isolation Forest, on benign AND attack cases.
IEEE-14 (reference system)."""
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
import glob, os, numpy as np, pandas as pd
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import GroupKFold, cross_val_predict
import warnings; warnings.filterwarnings("ignore")

FOLD=os.path.join(ROOT, "datasets", "ieee14_3080windows")
OUT=os.path.join(ROOT, "figures", "figR9_classification_by_scenario.png")
SCR=os.path.join(ROOT, "figures", "figR9_classification_by_scenario.png")

HPC=["clk_ps","inst_ps","br_ps","llcmiss_ps","brmiss_ps","agg_ps","ipc","llc_missrate","br_missrate","br_density"]
RT=["exec_ms","deadline_miss"]; PHYS=["kf_anomaly","kf_innov","phys_resid"]
SCEN=["benign_light","benign_heavy","benign_branchy","benign_stream",
      "attack_inproc","attack_malware","attack_mimic","attack_phys","attack_mask"]
SLAB=["Light","Heavy","Branchy","Stream","In-proc","Malware","Mimic","Setpoint","UC6 mask"]

df=pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(FOLD,"phase1_*.csv"))],ignore_index=True)
df=df[df.elapsed_s>0].copy(); el=df.elapsed_s.astype(float)
safe=lambda a,b:a/(b.replace(0,np.nan))
df["clk_ps"]=df.cpu_clk/el; df["inst_ps"]=df.inst_ret/el; df["br_ps"]=df.br_inst/el
df["llcmiss_ps"]=df.llc_miss/el; df["brmiss_ps"]=df.br_miss/el; df["agg_ps"]=df.cpu2_agg/el
df["ipc"]=safe(df.inst_ret,df.cpu_clk).fillna(0); df["llc_missrate"]=safe(df.llc_miss,df.llc_ref).fillna(0)
df["br_missrate"]=safe(df.br_miss,df.br_inst).fillna(0); df["br_density"]=safe(df.br_inst,df.inst_ret).fillna(0)
df["oob"]=pd.to_numeric(df["oob"],errors="coerce").fillna(0).astype(int)
df["is_attack"]=pd.to_numeric(df["is_attack"],errors="coerce").fillna(0).astype(int)
for c in RT+PHYS: df[c]=pd.to_numeric(df[c],errors="coerce").fillna(0)

# --- supervised RF (full fusion), grouped CV, predicted-attack fraction per scenario ---
feat=HPC+["oob"]+RT+PHYS
yhat=cross_val_predict(RandomForestClassifier(300,random_state=0,min_samples_leaf=2),
    df[feat].values,df.is_attack.values,cv=GroupKFold(5),groups=df.run_id.values)
d=df.copy(); d["rf"]=yhat
rf_rate=d.groupby("label").rf.mean()

# --- label-free IsolationForest (benign-only, 3rd pctile), flag fraction per scenario ---
ben=df[df.is_attack==0].reset_index(drop=True); atk=df[df.is_attack==1].copy()
oof=np.zeros(len(ben),dtype=int)
for tr,te in GroupKFold(5).split(ben[HPC].values,groups=ben.run_id.values):
    c=IsolationForest(n_estimators=300,random_state=0).fit(ben[HPC].values[tr])
    thr=np.percentile(c.score_samples(ben[HPC].values[tr]),3)
    oof[te]=(c.score_samples(ben[HPC].values[te])<thr).astype(int)
ben=ben.copy(); ben["if"]=oof
c=IsolationForest(n_estimators=300,random_state=0).fit(ben[HPC].values)
thr=np.percentile(c.score_samples(ben[HPC].values),3)
atk["if"]=(c.score_samples(atk[HPC].values)<thr).astype(int)
if_rate=pd.concat([ben[["label","if"]],atk[["label","if"]]]).groupby("label")["if"].mean()

rf=[rf_rate.get(s,0) for s in SCEN]; iff=[if_rate.get(s,0) for s in SCEN]

# --- plot ---
mpl.rcParams.update({"savefig.dpi":300,"figure.dpi":140,"font.size":9,"font.family":"DejaVu Sans",
 "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.8,
 "axes.labelsize":9.5,"xtick.labelsize":8.4,"ytick.labelsize":8.3,"legend.frameon":False})
fig,ax=plt.subplots(figsize=(7.0,3.2))
x=np.arange(len(SCEN)); w=0.4
ax.axvspan(-0.5,3.5,color="#eef3ee",zorder=0)   # benign region
b1=ax.bar(x-w/2,rf,w,color="#3b6ea5",label="Supervised Random Forest (full fusion)")
b2=ax.bar(x+w/2,iff,w,color="#c07a1e",label="Label-free Isolation Forest")
for bs in (b1,b2):
    for bb in bs: ax.text(bb.get_x()+bb.get_width()/2,bb.get_height()+0.015,
                          f"{bb.get_height():.2f}",ha="center",fontsize=5.8,color="#333")
ax.axvline(3.5,color="#aaa",lw=0.9,ls=":")
ax.text(1.5,1.06,"benign",ha="center",fontsize=8.5,color="#4f7d55",style="italic")
ax.text(6.5,1.06,"attack",ha="center",fontsize=8.5,color="#a05a2c",style="italic")
ax.set_xticks(x); ax.set_xticklabels(SLAB,rotation=20,ha="right")
ax.set_ylabel("Predicted-attack rate"); ax.set_ylim(0,1.12)
ax.legend(loc="lower center",bbox_to_anchor=(0.5,-0.42),ncol=2,fontsize=8)
ax.grid(axis="y",alpha=0.25)
fig.savefig(OUT,bbox_inches="tight",pad_inches=0.04); fig.savefig(SCR,bbox_inches="tight",pad_inches=0.04)
print("RF per scenario:",{s:round(r,3) for s,r in zip(SLAB,rf)})
print("IF per scenario:",{s:round(r,3) for s,r in zip(SLAB,iff)})
print("wrote",OUT)
