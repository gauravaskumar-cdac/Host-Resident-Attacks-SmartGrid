# -*- coding: utf-8 -*-
r"""
Publication figure set for the dual-channel grid IDS paper.

    python paper_figures.py                      # uses C:\grid_v2 -> .\paper_figures\
    python paper_figures.py C:\grid_v2 figs      # custom input / output

Every axis label is spelled out in full words (no abbreviations) for direct use
in a manuscript. All figures are 300 dpi PNG.
"""
import sys, os, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import (confusion_matrix, roc_curve, auc,
                             precision_recall_curve, average_precision_score)

INP = sys.argv[1] if len(sys.argv) > 1 else r"C:\grid_v2"
OUT = sys.argv[2] if len(sys.argv) > 2 else "paper_figures"
os.makedirs(OUT, exist_ok=True)

BEN = "#1f6f8b"      # benign
ATK = "#b4362f"      # attack
GRN = "#2f7d4f"
AMB = "#b3641b"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11.5})

# ---------------------------------------------------------------- load
files = glob.glob(os.path.join(INP, "phase1_*.csv"))
if not files:
    raise SystemExit("No phase1_*.csv found in " + INP)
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
df["oob"]=pd.to_numeric(df["oob"],errors="coerce").fillna(0).astype(int)
df["is_attack"]=pd.to_numeric(df["is_attack"],errors="coerce").fillna(0).astype(int)
df["freq_g1"]=pd.to_numeric(df["freq_g1"],errors="coerce")
# Guard against corrupted/truncated scope log lines: a real grid frequency is
# never far from 60 Hz. Values outside a generous physical window (e.g. a
# garbled "5.00" or "6.00") are logging artifacts, not measurements -> drop them
# so they cannot distort per-label frequency statistics in the figures.
_bad = df["freq_g1"].notna() & ((df["freq_g1"] < 50) | (df["freq_g1"] > 70))
if _bad.any():
    print("dropped", int(_bad.sum()), "corrupted frequency readings (outside 50-70 Hz)")
df.loc[_bad, "freq_g1"] = np.nan

HPC=["clk_ps","inst_ps","br_ps","llcmiss_ps","brmiss_ps","agg_ps",
     "ipc","llc_missrate","br_missrate","br_density"]
PRETTY={"clk_ps":"Clock cycles per second","inst_ps":"Instructions per second",
        "br_ps":"Branch instructions per second","llcmiss_ps":"Cache misses per second",
        "brmiss_ps":"Branch mispredictions per second","agg_ps":"Profiler samples per second",
        "ipc":"Instructions per cycle","llc_missrate":"Last-level cache miss rate",
        "br_missrate":"Branch misprediction rate","br_density":"Branch instruction density",
        "oob":"Frequency out-of-band indicator"}
PURE=["attack_phys","phys_only"]

def save(fig, name):
    p=os.path.join(OUT,name); fig.tight_layout(); fig.savefig(p,dpi=300,facecolor="white")
    plt.close(fig); print("wrote", p)

print("dataset:", len(df), "windows,", df.run_id.nunique(), "runs")

# ---------------------------------------------------------------- Fig 1: frequency over time
fig,ax=plt.subplots(figsize=(7.2,4.2))
for lab,color,style,name in [("benign_light",BEN,"-","Benign operation"),
                             ("attack_phys",ATK,"--","Setpoint-manipulation attack")]:
    s=df[df.label==lab].dropna(subset=["freq_g1"])
    if not len(s): continue
    g=s.groupby("win_idx")["freq_g1"]
    ax.plot(g.median().index,g.median().values,style,color=color,lw=2.2,marker="o",ms=4,label=name)
ax.axhspan(59.5,60.5,color=GRN,alpha=0.10)
ax.axhline(59.5,color=AMB,ls=":",lw=1.4); ax.axhline(60.5,color=AMB,ls=":",lw=1.4)
ax.text(0.4,60.56,"Safe operating band (59.5 to 60.5 Hertz)",fontsize=9,color=AMB)
ax.set_xlabel("Measurement window number"); ax.set_ylabel("Grid frequency (Hertz)")
ax.set_title("Physics channel: grid frequency during benign operation and attack")
ax.legend(); save(fig,"fig01_frequency_timeseries.png")

# ---------------------------------------------------------------- Fig 2: HPC activity over time
fig,ax=plt.subplots(figsize=(7.2,4.2))
for lab,color,style,name in [("benign_light",BEN,"-","Benign operation"),
                             ("attack_malware",ATK,"--","Co-resident malicious computation")]:
    s=df[df.label==lab].dropna(subset=["agg_ps","win_idx"])
    if not len(s): continue
    g=s.groupby("win_idx")["agg_ps"]
    ax.plot(g.median().index,g.median().values,style,color=color,lw=2.2,marker="o",ms=4,label=name)
ax.set_xlabel("Measurement window number")
ax.set_ylabel("Hardware performance counter\nsamples per second")
ax.set_title("Compute channel: processor activity during benign operation and attack")
ax.legend(); save(fig,"fig02_hpc_timeseries.png")

# ---------------------------------------------------------------- Fig 3: channel visibility map
rows=[]
for lab,g in df.groupby("label"):
    # median frequency deviation is robust to a stray corrupted log line
    med_f=g["freq_g1"].median()
    rows.append(dict(label=lab, freq_dev=float(abs(med_f-60)),
                     agg_rate=float(g.agg_ps.mean()), atk=int(g.is_attack.max())))
vis=pd.DataFrame(rows)
# hand-placed label offsets so the clustered points do not overprint each other
OFF={"phys":(10,6),"inproc":(10,6),"malware":(-14,14),"mimic":(-10,16),
     "b_light":(10,8),"b_heavy":(-6,-20),"b_stream":(-4,16),"b_branchy":(-20,-22)}
fig,ax=plt.subplots(figsize=(8.6,5.4))
for _,r in vis.iterrows():
    xv=float(r["agg_rate"]); yv=float(r["freq_dev"]); is_atk=int(r["atk"])
    nm=str(r["label"]).replace("attack_","").replace("benign_","b_")
    ax.scatter(xv,yv,s=140,c=(ATK if is_atk else BEN),
               marker=("^" if is_atk else "o"),edgecolors="white",linewidths=1.2,zorder=4)
    ax.annotate(nm,(xv,yv),textcoords="offset points",xytext=OFF.get(nm,(9,6)),
                fontsize=9.5,fontweight="bold",zorder=5,
                color=(ATK if is_atk else BEN))
ax.axhline(0.5,color=AMB,ls="--",lw=1.5)
ax.axvline(20000,color=BEN,ls="--",lw=1.5)
ax.set_xscale("log"); ax.set_ylim(-0.35,4.4)
ax.text(6300,0.60,"Frequency band edge",fontsize=8.5,color=AMB)
ax.set_xlabel("Compute channel: profiler samples per second (logarithmic scale)")
ax.set_ylabel("Physics channel: frequency deviation\nfrom nominal (Hertz)")
ax.set_title("Which channel observes which attack class")
ax.legend(handles=[Line2D([0],[0],marker="^",color="w",markerfacecolor=ATK,markersize=11,label="Attack"),
                   Line2D([0],[0],marker="o",color="w",markerfacecolor=BEN,markersize=11,label="Benign")],
          loc="upper center", framealpha=0.95)
save(fig,"fig03_channel_visibility.png")

# ---------------------------------------------------------------- Fig 4: feature-space scatter
fig,ax=plt.subplots(figsize=(7.2,4.8))
b=df[df.is_attack==0]; a=df[df.is_attack==1]
ax.scatter(b.ipc,b.llc_missrate,s=26,c=BEN,alpha=.55,label="Benign windows",edgecolors="none")
ax.scatter(a.ipc,a.llc_missrate,s=30,c=ATK,alpha=.55,marker="^",label="Attack windows",edgecolors="none")
ax.set_xlabel("Instructions per cycle"); ax.set_ylabel("Last-level cache miss rate")
ax.set_title("Separation of benign and attack windows in feature space")
ax.legend(); save(fig,"fig04_feature_scatter.png")

# ---------------------------------------------------------------- Fig 5: per-feature box plots
key=["ipc","llc_missrate","br_density","agg_ps"]
fig,axes=plt.subplots(2,2,figsize=(9.6,6.6))
for axx,f in zip(axes.ravel(),key):
    data=[df[df.is_attack==0][f].values, df[df.is_attack==1][f].values]
    try:
        bp=axx.boxplot(data,tick_labels=["Benign","Attack"],patch_artist=True,widths=.55)
    except TypeError:   # older matplotlib
        bp=axx.boxplot(data,labels=["Benign","Attack"],patch_artist=True,widths=.55)
    for patch,c in zip(bp["boxes"],[BEN,ATK]):
        patch.set_facecolor(c); patch.set_alpha(.55)
    for med in bp["medians"]: med.set_color("black")
    axx.set_ylabel(PRETTY[f]); axx.set_title(PRETTY[f],fontsize=11)
    if f=="agg_ps": axx.set_yscale("log")
fig.suptitle("Distribution of key hardware-counter features by class",fontsize=13,fontweight="bold")
fig.tight_layout(rect=[0,0,1,0.96]); fig.savefig(os.path.join(OUT,"fig05_feature_boxplots.png"),dpi=300,facecolor="white")
plt.close(fig); print("wrote", os.path.join(OUT,"fig05_feature_boxplots.png"))

# ---------------------------------------------------------------- models for Figs 6-9
def run_model(data, feats):
    X=data[feats].values; y=data.is_attack.values; g=data.run_id.values
    k=min(5,len(set(g)))
    clf=RandomForestClassifier(300,random_state=0,min_samples_leaf=2)
    yhat=cross_val_predict(clf,X,y,cv=GroupKFold(k),groups=g)
    prob=cross_val_predict(clf,X,y,cv=GroupKFold(k),groups=g,method="predict_proba")[:,1]
    return y,yhat,prob

d_hpc=df[~df.label.isin(PURE)]
y1,yh1,p1=run_model(d_hpc,HPC)
y2,yh2,p2=run_model(df,HPC+["oob"])

# Fig 6: confusion matrices
fig,axes=plt.subplots(1,2,figsize=(9.4,4.2))
for axx,(y,yh,title) in zip(axes,[(y1,yh1,"Compute channel only"),
                                  (y2,yh2,"Compute channel and frequency")]):
    cm=confusion_matrix(y,yh)
    im=axx.imshow(cm,cmap="Blues")
    for i in range(2):
        for j in range(2):
            axx.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=15,
                     color=("white" if cm[i,j]>cm.max()/2 else "black"),fontweight="bold")
    axx.set_xticks([0,1]); axx.set_xticklabels(["Predicted\nbenign","Predicted\nattack"])
    axx.set_yticks([0,1]); axx.set_yticklabels(["Actually\nbenign","Actually\nattack"])
    axx.set_title(title)
fig.suptitle("Classification outcomes under grouped cross-validation",fontsize=13,fontweight="bold")
fig.tight_layout(rect=[0,0,1,0.94]); fig.savefig(os.path.join(OUT,"fig06_confusion_matrices.png"),dpi=300,facecolor="white")
plt.close(fig); print("wrote", os.path.join(OUT,"fig06_confusion_matrices.png"))

# Fig 7: detection rate per attack type, supervised vs one-class
ben_all=df[df.is_attack==0]
iso=IsolationForest(n_estimators=300,random_state=0).fit(ben_all[HPC].values)
thr=np.percentile(iso.score_samples(ben_all[HPC].values),3)
sup_map={}
tmp=d_hpc.copy(); tmp["pred"]=yh1
for lab,g in tmp[tmp.is_attack==1].groupby("label"): sup_map[lab]=g.pred.mean()*100
tmp2=df.copy(); tmp2["pred2"]=yh2
for lab,g in tmp2[tmp2.is_attack==1].groupby("label"):
    if lab in PURE: sup_map[lab]=g.pred2.mean()*100
one_map={}
for lab,g in df[df.is_attack==1].groupby("label"):
    one_map[lab]=(iso.score_samples(g[HPC].values)<thr).mean()*100
labs=[l for l in ["attack_malware","attack_inproc","attack_mimic","attack_phys"] if l in sup_map]
nice={"attack_malware":"Co-resident\nmalware","attack_inproc":"In-process\ncompute attack",
      "attack_mimic":"Evasive\nmimic","attack_phys":"Pure setpoint\nattack"}
x=np.arange(len(labs)); w=.38
fig,ax=plt.subplots(figsize=(8.2,4.6))
b1=ax.bar(x-w/2,[sup_map[l] for l in labs],w,color=BEN,label="Supervised detector (Random Forest)")
b2=ax.bar(x+w/2,[one_map[l] for l in labs],w,color=AMB,label="Label-free detector (Isolation Forest)")
for bb in list(b1)+list(b2):
    ax.text(bb.get_x()+bb.get_width()/2,bb.get_height()+1.5,f"{bb.get_height():.0f}",
            ha="center",fontsize=10,fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels([nice[l] for l in labs])
ax.set_ylabel("Attacks correctly detected (percent)"); ax.set_ylim(0,112)
ax.set_title("Detection rate by attack type: supervised versus label-free")
ax.legend(loc="upper right"); save(fig,"fig07_detection_by_attack_type.png")

# Fig 8: ROC curves
fig,ax=plt.subplots(figsize=(6.2,5.2))
for y,p,name,c in [(y1,p1,"Compute channel only",BEN),(y2,p2,"Compute channel and frequency",ATK)]:
    fpr,tpr,_=roc_curve(y,p)
    ax.plot(fpr,tpr,color=c,lw=2.3,label=f"{name} (area = {auc(fpr,tpr):.3f})")
ax.plot([0,1],[0,1],ls=":",color="gray",lw=1.3,label="Random guessing (area = 0.500)")
ax.set_xlabel("False alarm rate (fraction of benign windows flagged)")
ax.set_ylabel("Detection rate (fraction of attack windows caught)")
ax.set_title("Receiver operating characteristic")
ax.legend(loc="lower right",fontsize=9.5); save(fig,"fig08_roc_curve.png")

# Fig 9: precision-recall
fig,ax=plt.subplots(figsize=(6.2,5.2))
for y,p,name,c in [(y1,p1,"Compute channel only",BEN),(y2,p2,"Compute channel and frequency",ATK)]:
    pr,rc,_=precision_recall_curve(y,p)
    ax.plot(rc,pr,color=c,lw=2.3,label=f"{name} (average precision = {average_precision_score(y,p):.3f})")
ax.set_xlabel("Detection rate (fraction of attack windows caught)")
ax.set_ylabel("Precision (fraction of alarms that are real attacks)")
ax.set_title("Precision versus detection rate")
ax.legend(loc="lower left",fontsize=9.5); save(fig,"fig09_precision_recall.png")

# Fig 10: feature importance
clf=RandomForestClassifier(300,random_state=0,min_samples_leaf=2).fit(df[HPC+["oob"]].values,df.is_attack.values)
imp=pd.Series(clf.feature_importances_,index=[PRETTY[f] for f in HPC+["oob"]]).sort_values()
fig,ax=plt.subplots(figsize=(7.6,5.0))
ax.barh(imp.index,imp.values,color=BEN)
ax.set_xlabel("Relative importance in the trained classifier")
ax.set_title("Which measured features drive the detection decision")
save(fig,"fig10_feature_importance.png")

# ---------------------------------------------------------------- helper: trace plate
df["win_idx"]=pd.to_numeric(df["win_idx"],errors="coerce")
TRACE_LABELS=[("benign_light",BEN,"-","Benign operation"),
              ("attack_inproc",ATK,"--","In-process compute attack"),
              ("attack_malware",AMB,"-.","Co-resident malware"),
              ("attack_mimic",GRN,":","Evasive mimic")]

def trace_plate(feats, fname, suptitle, logy=()):
    ncol=2; nrow=int(np.ceil(len(feats)/ncol))
    fig,axes=plt.subplots(nrow,ncol,figsize=(11,2.4*nrow))
    axes=np.atleast_1d(axes).ravel()
    for axx,f in zip(axes,feats):
        for lab,color,style,_ in TRACE_LABELS:
            s=df[df.label==lab].dropna(subset=[f,"win_idx"])
            if not len(s): continue
            g=s.groupby("win_idx")[f].median()   # median: robust to single-sample logging jitter
            axx.plot(g.index,g.values,linestyle=style,color=color,lw=1.9,marker="o",ms=3)
        axx.set_title(PRETTY[f],fontsize=10.5)
        axx.set_xlabel("Measurement window number",fontsize=9.5)
        axx.set_ylabel(PRETTY[f],fontsize=9)
        if f in logy: axx.set_yscale("log")
        axx.tick_params(labelsize=8.5)
    for k in range(len(feats),len(axes)): axes[k].axis("off")
    handles=[Line2D([0],[0],color=c,ls=st,lw=2.2,marker="o",ms=4,label=nm)
             for _,c,st,nm in TRACE_LABELS]
    fig.legend(handles=handles,loc="upper center",ncol=4,fontsize=10.5,
               bbox_to_anchor=(0.5,1.0),frameon=False)
    fig.suptitle(suptitle,fontsize=13,fontweight="bold",y=1.045)
    fig.tight_layout(rect=[0,0,1,0.97])
    fig.savefig(os.path.join(OUT,fname),dpi=300,facecolor="white",bbox_inches="tight")
    plt.close(fig); print("wrote", os.path.join(OUT,fname))

# Fig 11: all six raw per-second hardware-counter rates over time
trace_plate(["clk_ps","inst_ps","br_ps","llcmiss_ps","brmiss_ps","agg_ps"],
            "fig11_raw_counter_traces.png",
            "Real-time hardware performance counter rates over time",
            logy=("agg_ps",))

# Fig 12: the four derived ratio features over time
trace_plate(["ipc","llc_missrate","br_missrate","br_density"],
            "fig12_ratio_feature_traces.png",
            "Real-time hardware-counter ratio features over time")

# Fig 13: single-counter close-up -- the aggregate rate, every attack vs benign
fig,ax=plt.subplots(figsize=(8.6,4.8))
for lab,color,style,name in TRACE_LABELS+[("attack_phys","#7b4fa3",(0,(3,1,1,1)),"Pure setpoint attack")]:
    s=df[df.label==lab].dropna(subset=["agg_ps","win_idx"])
    if not len(s): continue
    g=s.groupby("win_idx")["agg_ps"].median()   # median: robust to single-sample logging jitter
    ax.plot(g.index,g.values,linestyle=style,color=color,lw=2.1,marker="o",ms=4,label=name)
ax.set_yscale("log")
ax.set_xlabel("Measurement window number")
ax.set_ylabel("Hardware performance counter\nsamples per second (logarithmic scale)")
ax.set_title("Compute-channel activity over time, by workload type")
ax.legend(loc="center right",fontsize=9.5); save(fig,"fig13_all_workloads_hpc_trace.png")

print("\nAll figures written to:", os.path.abspath(OUT))
