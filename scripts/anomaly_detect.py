# -*- coding: utf-8 -*-
# One-class anomaly detector (trains on BENIGN only -> flags unseen attacks).
# Put in the same folder as your phase1_*.csv and run:  python anomaly_detect.py
import glob, numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupKFold

files = glob.glob("phase1_*.csv")
if not files:
    raise SystemExit("No phase1_*.csv files here. Copy them from the RTServer first (see the guide).")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df = df[df["elapsed_s"] > 0].copy()
el = df["elapsed_s"].astype(float)
def safe(a, b): return a / (b.replace(0, np.nan))
df["clk_ps"]=df.cpu_clk/el; df["inst_ps"]=df.inst_ret/el; df["br_ps"]=df.br_inst/el
df["llcmiss_ps"]=df.llc_miss/el; df["brmiss_ps"]=df.br_miss/el; df["agg_ps"]=df.cpu2_agg/el
df["ipc"]=safe(df.inst_ret,df.cpu_clk).fillna(0)
df["llc_missrate"]=safe(df.llc_miss,df.llc_ref).fillna(0)
df["br_missrate"]=safe(df.br_miss,df.br_inst).fillna(0)
df["br_density"]=safe(df.br_inst,df.inst_ret).fillna(0)
HPC=["clk_ps","inst_ps","br_ps","llcmiss_ps","brmiss_ps","agg_ps","ipc","llc_missrate","br_missrate","br_density"]

# older CSVs (from the very first Phase-0 sweep) predate the is_attack column;
# derive it from attack_on for those rows so old + new files can mix safely.
if "is_attack" not in df.columns:
    df["is_attack"] = 0
df["is_attack"] = pd.to_numeric(df["is_attack"], errors="coerce")
if "attack_on" in df.columns:
    df["is_attack"] = df["is_attack"].fillna(pd.to_numeric(df["attack_on"], errors="coerce"))
df["is_attack"] = df["is_attack"].fillna(0).astype(int)

ben=df[df.is_attack==0].reset_index(drop=True)
atk=df[df.is_attack==1].copy()
PCTL=3
# benign false positives, out-of-fold by run_id
oof=np.zeros(len(ben),dtype=int)
gkf=GroupKFold(n_splits=min(5,ben.run_id.nunique()))
for tr,te in gkf.split(ben[HPC].values, groups=ben.run_id.values):
    clf=IsolationForest(n_estimators=300,random_state=0).fit(ben[HPC].values[tr])
    thr=np.percentile(clf.score_samples(ben[HPC].values[tr]),PCTL)
    oof[te]=(clf.score_samples(ben[HPC].values[te])<thr).astype(int)
ben=ben.copy(); ben["anom"]=oof
# attacks are all unseen: model trained on ALL benign
clf=IsolationForest(n_estimators=300,random_state=0).fit(ben[HPC].values)
thr=np.percentile(clf.score_samples(ben[HPC].values),PCTL)
atk["anom"]=(clf.score_samples(atk[HPC].values)<thr).astype(int)

print("One-class (IsolationForest, trained on BENIGN only)")
print("benign FP (out-of-fold): %.3f (%d/%d)" % (ben.anom.mean(),int(ben.anom.sum()),len(ben)))
print("  by benign type:"); print(ben.groupby("label").anom.mean().round(3).to_string())
print("attack recall (all unseen): %.3f (%d/%d)" % (atk.anom.mean(),int(atk.anom.sum()),len(atk)))
print("  by attack type:"); print(atk.groupby("label").anom.mean().round(3).to_string())
