# -*- coding: utf-8 -*-
"""Three-architecture verification: IEEE-14 vs IEEE-39 vs IEEE-118 on matched scenarios."""
import glob, numpy as np, pandas as pd
def load(files):
    d=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    d=d[d.elapsed_s>0].copy()
    for c in ["cpu2_agg","elapsed_s","ipc","llc_missrate","freq_g1","exec_ms","deadline_miss","kf_anomaly"]:
        d[c]=pd.to_numeric(d[c],errors="coerce")
    d["agg_ps"]=d.cpu2_agg/d.elapsed_s
    return d
A={"IEEE-14":load(glob.glob(r"C:\grid_v4\phase1_v4_*.csv")),
   "IEEE-39":load(glob.glob(r"C:\grid_v39\phase1_v39_*.csv")),
   "IEEE-118":load(glob.glob(r"C:\grid_v118_full\phase1_v118f_*.csv"))}
feats=["freq_g1","agg_ps","ipc","llc_missrate","exec_ms","deadline_miss","kf_anomaly"]
for lab in ["benign_light","attack_inproc","attack_malware"]:
    print("\n### %s" % lab)
    print("  %-14s %12s %12s %12s" % ("feature","IEEE-14","IEEE-39","IEEE-118"))
    for f in feats:
        row="  %-14s" % f
        for arch in ["IEEE-14","IEEE-39","IEEE-118"]:
            s=A[arch][A[arch].label==lab]
            row+=" %12.3f" % (s[f].mean() if len(s) else float('nan'))
        print(row)
print("\n### separation check: attack_inproc / benign_light ratio (higher = better discriminator)")
print("  %-14s %10s %10s %10s" % ("feature","IEEE-14","IEEE-39","IEEE-118"))
for f in ["agg_ps","exec_ms","deadline_miss","kf_anomaly"]:
    row="  %-14s" % f
    for arch in ["IEEE-14","IEEE-39","IEEE-118"]:
        b=A[arch][A[arch].label=="benign_light"][f].mean()
        a=A[arch][A[arch].label=="attack_inproc"][f].mean()
        row+=" %10.2f" % (a/b if abs(b)>1e-9 else float('nan'))
    print(row)
