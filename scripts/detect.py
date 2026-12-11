# -*- coding: utf-8 -*-
# Supervised detector. Put this file in the SAME folder as your phase1_*.csv files
# (that you copied from the RTServer) and run:  python detect.py
import glob, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

files = glob.glob("phase1_*.csv")
if not files:
    raise SystemExit("No phase1_*.csv files here. Copy them from the RTServer first (see the guide).")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df = df[df["elapsed_s"] > 0].copy()
el = df["elapsed_s"].astype(float)
def safe(a, b): return a / (b.replace(0, np.nan))
df["clk_ps"]=df.cpu_clk/el; df["inst_ps"]=df.inst_ret/el; df["br_ps"]=df.br_inst/el
df["llcmiss_ps"]=df.llc_miss/el; df["brmiss_ps"]=df.br_miss/el; df["agg_ps"]=df.cpu2_agg/el
df["ipc"]=safe(df.inst_ret, df.cpu_clk).fillna(0)
df["llc_missrate"]=safe(df.llc_miss, df.llc_ref).fillna(0)
df["br_missrate"]=safe(df.br_miss, df.br_inst).fillna(0)
df["br_density"]=safe(df.br_inst, df.inst_ret).fillna(0)
df["oob"]=pd.to_numeric(df["oob"], errors="coerce").fillna(0).astype(int)
# older CSVs (from the very first Phase-0 sweep) predate the is_attack column;
# derive it from attack_on for those rows so old + new files can mix safely.
if "is_attack" not in df.columns:
    df["is_attack"] = 0
df["is_attack"] = pd.to_numeric(df["is_attack"], errors="coerce")
if "attack_on" in df.columns:
    fallback = pd.to_numeric(df["attack_on"], errors="coerce")
    df["is_attack"] = df["is_attack"].fillna(fallback)
df["is_attack"] = df["is_attack"].fillna(0).astype(int)
HPC=["clk_ps","inst_ps","br_ps","llcmiss_ps","brmiss_ps","agg_ps","ipc","llc_missrate","br_missrate","br_density"]

print("dataset:", len(df), "windows,", df.run_id.nunique(), "runs")
print(df.groupby("label").size().to_string())

def run(name, data, feats):
    X=data[feats].values; y=data.is_attack.values; g=data.run_id.values
    k=min(5, len(set(g)))
    yhat=cross_val_predict(RandomForestClassifier(300,random_state=0,min_samples_leaf=2),X,y,cv=GroupKFold(k),groups=g)
    pr,rc,f1,_=precision_recall_fscore_support(y,yhat,average="binary",zero_division=0)
    print("\n=== %s (GroupKFold k=%d) ===" % (name,k))
    print("precision=%.3f recall=%.3f f1=%.3f acc=%.3f" % (pr,rc,f1,(yhat==y).mean()))
    print("confusion [true0/1 x pred0/1]:\n", confusion_matrix(y,yhat))
    HARD=["benign_heavy","benign_med","benign_branchy","benign_stream"]
    hb=data.label.isin(HARD)
    if hb.sum(): print("hard-benign FP: %d/%d" % (int(((yhat==1)&hb.values&(y==0)).sum()), int(hb.sum())))
    d=data.copy(); d["pred"]=yhat
    print("detected-as-attack fraction by label:"); print(d.groupby("label").pred.mean().round(3).to_string())

PURE_SETPOINT = ["attack_phys", "phys_only"]  # HPC-blind by design; excluded from the HPC-only test
run("HPC-only", df[~df.label.isin(PURE_SETPOINT)], HPC)
run("HPC + frequency", df, HPC+["oob"])

# ---- real-time channel (v3+ datasets only: control-loop timing) ----------------
RT = [c for c in ["exec_ms", "deadline_miss"] if c in df.columns]
if RT:
    for c in RT:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    run("Real-time only", df, RT)
    run("HPC + frequency + real-time", df, HPC + ["oob"] + RT)

# ---- physics-informed invariant channel (v4+ datasets) -------------------------
# kf_anomaly = Kalman innovation on the true state (fires on setpoint attacks)
# phys_resid = swing-equation power-balance residual on the reported stream
#              (the UC6 verifier: catches feedback-masking that isn't physics-consistent)
PHYS = [c for c in ["kf_anomaly", "kf_innov", "phys_resid"] if c in df.columns]
if PHYS:
    for c in PHYS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    run("Physics-only (invariant)", df, PHYS)
    # full three-channel fusion: compute + physics + timing + frequency flag
    run("FULL FUSION (HPC+freq+RT+physics)", df, HPC + ["oob"] + RT + PHYS)
    # UC6-focused view: does the physics channel rescue the stealthy masking attack?
    if "attack_mask" in set(df.label):
        for name, feats in [("  UC6 vs HPC-only", HPC),
                            ("  UC6 vs physics-only", PHYS),
                            ("  UC6 vs full fusion", HPC + ["oob"] + RT + PHYS)]:
            sub = df[df.label.isin(["attack_mask"]) | (df.is_attack == 0)]
            run(name, sub, feats)
