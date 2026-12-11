# -*- coding: utf-8 -*-
r"""Tier-B sweep figures: attack-magnitude (beta) and computation-intensity (W).
    python sweep_figures.py
Reads C:\grid_sweep (sweep data) and C:\grid_v2 (training data for the detector).
"""
import glob, os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, IsolationForest

SWEEP=r"C:\grid_sweep"; TRAIN=r"C:\grid_v2"; OUT=r"C:\grid_v2\paper_figures"
os.makedirs(OUT,exist_ok=True)
BEN="#1f6f8b"; ATK="#b4362f"; AMB="#b3641b"; GRN="#2f7d4f"
plt.rcParams.update({"font.size":11,"axes.titlesize":12,"axes.labelsize":11.5})

def features(df):
    df=df[df["elapsed_s"]>0].copy(); el=df["elapsed_s"].astype(float)
    def safe(a,b): return a/(b.replace(0,np.nan))
    df["clk_ps"]=df.cpu_clk/el; df["inst_ps"]=df.inst_ret/el; df["br_ps"]=df.br_inst/el
    df["llcmiss_ps"]=df.llc_miss/el; df["brmiss_ps"]=df.br_miss/el; df["agg_ps"]=df.cpu2_agg/el
    df["ipc"]=safe(df.inst_ret,df.cpu_clk).fillna(0)
    df["llc_missrate"]=safe(df.llc_miss,df.llc_ref).fillna(0)
    df["br_missrate"]=safe(df.br_miss,df.br_inst).fillna(0)
    df["br_density"]=safe(df.br_inst,df.inst_ret).fillna(0)
    df["freq_g1"]=pd.to_numeric(df["freq_g1"],errors="coerce")
    bad=df["freq_g1"].notna()&((df.freq_g1<50)|(df.freq_g1>70)); df.loc[bad,"freq_g1"]=np.nan
    return df
HPC=["clk_ps","inst_ps","br_ps","llcmiss_ps","brmiss_ps","agg_ps",
     "ipc","llc_missrate","br_missrate","br_density"]

def save(fig,name):
    p=os.path.join(OUT,name); fig.tight_layout(); fig.savefig(p,dpi=300,facecolor="white")
    plt.close(fig); print("wrote",p)

# ---- train detectors on the clean v2 dataset ----
tr=features(pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(TRAIN,"phase1_*.csv"))],ignore_index=True))
tr["is_attack"]=pd.to_numeric(tr["is_attack"],errors="coerce").fillna(0).astype(int)
rf=RandomForestClassifier(300,random_state=0,min_samples_leaf=2).fit(tr[HPC].values,tr.is_attack.values)
ben=tr[tr.is_attack==0]
iso=IsolationForest(n_estimators=300,random_state=0).fit(ben[HPC].values)
iso_thr=np.percentile(iso.score_samples(ben[HPC].values),3)
# quiet sim-alone baseline (not the loud benign decoys) is the right reference
benign_agg=tr[tr.label=="benign_light"]["agg_ps"].mean()

# ============================ Fig B1: beta sweep (physics) ============================
rows=[]
for f in sorted(glob.glob(os.path.join(SWEEP,"phase1_sweep_beta_*.csv"))):
    m=re.search(r"beta_b(\d+)",f); beta=int(m.group(1))/100.0
    d=features(pd.read_csv(f))
    fr=d["freq_g1"].dropna()
    rows.append(dict(beta=beta,
                     max_dev=float(np.abs(fr-60).max()) if len(fr) else np.nan,
                     final_dev=float(abs(fr.iloc[-1]-60)) if len(fr) else np.nan,
                     oob_frac=float(((fr<59.5)|(fr>60.5)).mean()) if len(fr) else np.nan))
b=pd.DataFrame(rows).sort_values("beta")
fig,ax=plt.subplots(figsize=(7.6,4.8))
ax.plot(b.beta,b.final_dev,"-o",color=ATK,lw=2.3,ms=7,
        label="Settled frequency deviation")
ax.axhline(0.5,color=AMB,ls="--",lw=1.6)
ax.text(b.beta.min(),0.55,"Protective band edge (0.5 Hertz)",fontsize=9.5,color=AMB)
# shade the region where the attack succeeds (deviation exceeds the band)
ax.axhspan(0.5,b.final_dev.max()*1.1,color=AMB,alpha=0.06)
ax.set_xlabel("Attack setpoint bias  \u03b2  (per unit)")
ax.set_ylabel("Settled frequency deviation from nominal (Hertz)")
ax.set_title("Physics channel: grid impact grows with attack magnitude")
ax.set_ylim(0,b.final_dev.max()*1.12)
ax.legend(loc="upper left"); save(fig,"figB1_beta_frequency_sweep.png")

# ============================ Fig B2: W sweep (compute + detection) ============================
rows=[]
for f in sorted(glob.glob(os.path.join(SWEEP,"phase1_sweep_work_*.csv"))):
    m=re.search(r"work_w(\d+)",f); W=int(m.group(1))
    d=features(pd.read_csv(f))
    X=d[HPC].values
    rows.append(dict(W=W,
                     agg=float(d["agg_ps"].mean()),
                     agg_ratio=float(d["agg_ps"].mean()/benign_agg),
                     sup_rate=float(rf.predict(X).mean()*100),
                     iso_rate=float((iso.score_samples(X)<iso_thr).mean()*100)))
w=pd.DataFrame(rows).sort_values("W"); w["Wp"]=w.W.replace(0,1)
fig,ax=plt.subplots(figsize=(8.0,4.8))
ax.plot(w.Wp,w.sup_rate,"-o",color=BEN,lw=2.3,ms=7,label="Supervised detector")
ax.plot(w.Wp,w.iso_rate,"--s",color=AMB,lw=2.1,ms=6,label="Label-free detector")
ax.set_xscale("log")
ax.set_xlabel("Attack computation intensity  W  (iterations per control step, log scale)")
ax.set_ylabel("Attacks correctly detected (percent)")
ax.set_ylim(-4,108)
ax.set_title("Compute channel: the detectability frontier as the attack shrinks")
ax.legend(loc="center left",bbox_to_anchor=(0.02,0.55)); save(fig,"figB2_work_detection_sweep.png")

# ============================ Fig B3: W vs HPC signal magnitude ============================
fig,ax=plt.subplots(figsize=(7.8,4.8))
ax.plot(w.Wp,w.agg_ratio,"-o",color=ATK,lw=2.3,ms=7)
ax.axhline(1.0,color=BEN,ls="--",lw=1.6); ax.text(1.1,1.05,"Benign baseline",fontsize=9.5,color=BEN)
ax.set_xscale("log")
ax.set_xlabel("Attack computation intensity  W  (iterations per control step, log scale)")
ax.set_ylabel("Compute-channel signal\n(activity relative to benign baseline)")
ax.set_title("Compute-channel signal strength versus attack computation intensity")
save(fig,"figB3_work_signal_sweep.png")

print("\nbeta sweep:\n", b.to_string(index=False))
print("\nwork sweep:\n", w[["W","agg_ratio","sup_rate","iso_rate"]].to_string(index=False))
print("\nSweep figures written to:", OUT)
