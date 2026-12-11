# -*- coding: utf-8 -*-
"""Regenerate the 8 paper figures from the CURRENT 3,080-window IEEE-14 data,
in a clean single-column publication style (no in-figure titles, compact sizing,
thin lines). Figures are captioned in the paper, so titles are omitted here."""
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
import glob, numpy as np, pandas as pd
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import confusion_matrix, roc_curve, auc

IEEE14 = os.path.join(ROOT, "datasets", "ieee14_3080windows")
SWEEP  = os.path.join(ROOT, "sweeps")
OUT    = os.path.join(ROOT, "figures")

# ---- clean paper style ----
BEN="#2b6f8f"; ATK="#b23a2e"; AMB="#c07a1e"; GRN="#2e7d4f"; PUR="#6a4c93"; INK="#222222"
mpl.rcParams.update({
 "savefig.dpi":300,"figure.dpi":150,"font.size":9,"font.family":"DejaVu Sans",
 "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.8,
 "axes.labelsize":9,"xtick.labelsize":8.2,"ytick.labelsize":8.2,"axes.titlesize":9.5,
 "legend.fontsize":8,"legend.frameon":False,"lines.linewidth":1.6,
 "axes.grid":True,"grid.alpha":0.22,"grid.linewidth":0.6,"figure.constrained_layout.use":False})

def save(fig,name):
    p=OUT+"\\"+name; fig.savefig(p,bbox_inches="tight",pad_inches=0.02); plt.close(fig); print("wrote",name)

def features(df):
    df=df[df["elapsed_s"]>0].copy(); el=df["elapsed_s"].astype(float)
    def safe(a,b): return a/(b.replace(0,np.nan))
    df["clk_ps"]=df.cpu_clk/el; df["inst_ps"]=df.inst_ret/el; df["br_ps"]=df.br_inst/el
    df["llcmiss_ps"]=df.llc_miss/el; df["brmiss_ps"]=df.br_miss/el; df["agg_ps"]=df.cpu2_agg/el
    df["ipc"]=safe(df.inst_ret,df.cpu_clk).fillna(0)
    df["llc_missrate"]=safe(df.llc_miss,df.llc_ref).fillna(0)
    df["br_missrate"]=safe(df.br_miss,df.br_inst).fillna(0)
    df["br_density"]=safe(df.br_inst,df.inst_ret).fillna(0)
    df["oob"]=pd.to_numeric(df["oob"],errors="coerce").fillna(0).astype(int)
    df["is_attack"]=pd.to_numeric(df["is_attack"],errors="coerce").fillna(0).astype(int)
    df["freq_g1"]=pd.to_numeric(df["freq_g1"],errors="coerce")
    bad=df.freq_g1.notna()&((df.freq_g1<50)|(df.freq_g1>70)); df.loc[bad,"freq_g1"]=np.nan
    for c in ["exec_ms","deadline_miss","kf_anomaly","kf_innov","phys_resid"]:
        if c in df.columns: df[c]=pd.to_numeric(df[c],errors="coerce").fillna(0)
    return df

HPC=["clk_ps","inst_ps","br_ps","llcmiss_ps","brmiss_ps","agg_ps","ipc","llc_missrate","br_missrate","br_density"]
RT=["exec_ms","deadline_miss"]; PHYS=["kf_anomaly","kf_innov","phys_resid"]
FUS=HPC+["oob"]+RT+PHYS

df=features(pd.concat([pd.read_csv(f) for f in glob.glob(IEEE14+r"\phase1_*.csv")],ignore_index=True))
y=df.is_attack.values; g=df.run_id.values
def rf(): return RandomForestClassifier(300,random_state=0,min_samples_leaf=2)
def oof(feats):
    return cross_val_predict(rf(),df[feats].values,y,cv=GroupKFold(5),groups=g)
def oofp(feats):
    return cross_val_predict(rf(),df[feats].values,y,cv=GroupKFold(5),groups=g,method="predict_proba")[:,1]

PURE=["attack_phys","phys_only"]
NICE={"attack_malware":"Co-resident\nmalware","attack_inproc":"In-process\nattack",
      "attack_mimic":"Evasive\nmimic","attack_phys":"Pure setpoint","attack_mask":"Feedback\nmasking (UC6)"}

# ============ fig06 confusion matrices (HPC-only, full fusion) ============
def confmat(ax,cm,title):
    im=ax.imshow(cm,cmap="Blues",vmin=0)
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f"{cm[i,j]}",ha="center",va="center",fontsize=11,
                    color=("white" if cm[i,j]>cm.max()*0.5 else INK))
    ax.set_xticks([0,1]); ax.set_xticklabels(["pred.\nbenign","pred.\nattack"])
    ax.set_yticks([0,1]); ax.set_yticklabels(["actual\nbenign","actual\nattack"])
    ax.set_title(title,fontsize=9); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
d_hpc=df[~df.label.isin(PURE)]
yh1=cross_val_predict(rf(),d_hpc[HPC].values,d_hpc.is_attack.values,cv=GroupKFold(5),groups=d_hpc.run_id.values)
yh2=oof(FUS)
fig,ax=plt.subplots(1,2,figsize=(6.4,2.7))
confmat(ax[0],confusion_matrix(d_hpc.is_attack.values,yh1),"Compute channel only")
confmat(ax[1],confusion_matrix(y,yh2),"Full three-channel fusion")
save(fig,"fig06_confusion_matrices.png")

# ============ fig07 detection by attack type: supervised vs label-free ============
yf=oof(FUS); d=df.copy(); d["pred"]=yf
ben=df[df.is_attack==0]
iso=IsolationForest(n_estimators=300,random_state=0).fit(ben[HPC].values)
thr=np.percentile(iso.score_samples(ben[HPC].values),3)
order=["attack_malware","attack_inproc","attack_mimic","attack_phys","attack_mask"]
sup=[d[d.label==L].pred.mean()*100 for L in order]
lf=[(iso.score_samples(df[df.label==L][HPC].values)<thr).mean()*100 for L in order]
x=np.arange(len(order)); w=0.38
fig,ax=plt.subplots(figsize=(6.4,3.0))
b1=ax.bar(x-w/2,sup,w,color=BEN,label="Supervised fusion (Random Forest)")
b2=ax.bar(x+w/2,lf,w,color=AMB,label="Label-free (Isolation Forest)")
for bb in list(b1)+list(b2):
    ax.text(bb.get_x()+bb.get_width()/2,bb.get_height()+1.5,f"{bb.get_height():.0f}",
            ha="center",fontsize=7.5,color=INK)
ax.set_xticks(x); ax.set_xticklabels([NICE[L] for L in order])
ax.set_ylabel("Attacks detected (%)"); ax.set_ylim(0,113)
ax.legend(loc="upper center",bbox_to_anchor=(0.5,1.16),ncol=2,fontsize=7.6)
ax.grid(axis="x",visible=False)
save(fig,"fig07_detection_by_attack_type.png")

# ============ fig08 ROC (HPC-only vs full fusion) ============
p1=cross_val_predict(rf(),d_hpc[HPC].values,d_hpc.is_attack.values,cv=GroupKFold(5),groups=d_hpc.run_id.values,method="predict_proba")[:,1]
p2=oofp(FUS)
fig,ax=plt.subplots(figsize=(3.5,3.2))
for yy,pp,name,c in [(d_hpc.is_attack.values,p1,"Compute only",BEN),(y,p2,"Full fusion",ATK)]:
    fpr,tpr,_=roc_curve(yy,pp); ax.plot(fpr,tpr,color=c,label=f"{name} (AUC={auc(fpr,tpr):.3f})")
ax.plot([0,1],[0,1],ls=":",color="gray",lw=1)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.legend(loc="lower right"); ax.set_xlim(0,1); ax.set_ylim(0,1.02)
save(fig,"fig08_roc_curve.png")

# ============ fig10 feature importance (fusion) ============
PRETTY={"clk_ps":"clock rate","inst_ps":"instr. rate","br_ps":"branch rate",
        "llcmiss_ps":"cache-miss rate","brmiss_ps":"branch-miss rate","agg_ps":"sample rate",
        "ipc":"IPC","llc_missrate":"cache-miss ratio","br_missrate":"branch-miss ratio",
        "br_density":"branch density","oob":"freq. out-of-band","exec_ms":"exec. time",
        "deadline_miss":"deadline misses","kf_anomaly":"Kalman anomaly","kf_innov":"Kalman innov.",
        "phys_resid":"swing residual"}
clf=rf().fit(df[FUS].values,y)
imp=pd.Series(clf.feature_importances_,index=[PRETTY[f] for f in FUS]).sort_values().tail(12)
fig,ax=plt.subplots(figsize=(4.2,3.4))
ax.barh(imp.index,imp.values,color=BEN,height=0.7)
ax.set_xlabel("Relative importance"); ax.grid(axis="y",visible=False)
save(fig,"fig10_feature_importance.png")

# ============ fig03 channel visibility (measured) ============
rows=[]
for lab,gp in df.groupby("label"):
    rows.append(dict(label=lab,dev=abs(gp.freq_g1.median()-60),agg=gp.agg_ps.mean(),atk=int(gp.is_attack.max())))
vis=pd.DataFrame(rows)
OFF={"attack_phys":(6,6),"attack_inproc":(6,5),"attack_malware":(-4,9),"attack_mimic":(6,-12),
     "attack_mask":(6,6),"benign_light":(6,6),"benign_heavy":(-2,-14),"benign_stream":(6,6),"benign_branchy":(-6,9)}
fig,ax=plt.subplots(figsize=(6.2,3.2))
for _,r in vis.iterrows():
    isa=int(r["atk"]); nm=str(r["label"]).replace("attack_","").replace("benign_","b_")
    ax.scatter(r["agg"],r["dev"],s=48,c=(ATK if isa else BEN),marker=("^" if isa else "o"),
               edgecolors="white",linewidths=0.8,zorder=3)
    ax.annotate(nm,(r["agg"],r["dev"]),textcoords="offset points",xytext=OFF.get(r["label"],(6,5)),
                fontsize=7.5,color=(ATK if isa else BEN))
ax.axhline(0.5,color=AMB,ls="--",lw=1); ax.set_xscale("log")
ax.text(ax.get_xlim()[0]*1.1,0.56,"safe-band edge (0.5 Hz)",fontsize=7,color=AMB)
ax.set_xlabel("Compute-channel activity: profiler samples/s (log)")
ax.set_ylabel("Frequency deviation\nfrom 60 Hz (Hz)")
ax.legend(handles=[Line2D([0],[0],marker="^",color="w",markerfacecolor=ATK,markersize=8,label="attack"),
                   Line2D([0],[0],marker="o",color="w",markerfacecolor=BEN,markersize=8,label="benign")],
          loc="upper left")
save(fig,"fig03_channel_visibility.png")

# ============ figA3 radar (per-workload micro-arch signature) ============
RAD=["ipc","llc_missrate","br_missrate","br_density","agg_ps"]
RLAB=["IPC","cache-miss\nratio","branch-miss\nratio","branch\ndensity","activity"]
prof=df.groupby("label")[RAD].mean(); norm=(prof-prof.min())/(prof.max()-prof.min()+1e-12)
show=[("benign_light","benign",BEN,"-"),("attack_malware","malware",ATK,"-"),
      ("attack_inproc","in-process",AMB,"--"),("attack_mimic","evasive mimic",GRN,":")]
ang=np.linspace(0,2*np.pi,len(RAD),endpoint=False).tolist(); ang+=ang[:1]
fig,ax=plt.subplots(figsize=(3.6,3.5),subplot_kw=dict(polar=True))
for lab,nm,c,st in show:
    if lab not in norm.index: continue
    v=norm.loc[lab,RAD].tolist(); v+=v[:1]
    ax.plot(ang,v,ls=st,color=c,lw=1.6,label=nm); ax.fill(ang,v,color=c,alpha=0.06)
ax.set_xticks(ang[:-1]); ax.set_xticklabels(RLAB,fontsize=7.5)
ax.set_yticks([0,0.5,1.0]); ax.set_yticklabels(["","",""]); ax.set_ylim(0,1.05)
ax.legend(loc="upper right",bbox_to_anchor=(1.28,1.12),fontsize=7)
ax.grid(alpha=0.3)
save(fig,"figA3_attack_signature_radar.png")

# ============ figB1 beta sweep (settled freq deviation) ============
import re
rows=[]
for f in sorted(glob.glob(SWEEP+r"\phase1_sweep_beta_*.csv")):
    b=int(re.search(r"beta_b(\d+)",f).group(1))/100.0
    d0=features(pd.read_csv(f)); fr=d0.freq_g1.dropna()
    rows.append((b, abs(fr.iloc[-1]-60) if len(fr) else np.nan))
bb=pd.DataFrame(rows,columns=["beta","dev"]).sort_values("beta")
fig,ax=plt.subplots(figsize=(3.6,2.8))
ax.plot(bb.beta,bb.dev,"-o",color=ATK,ms=4)
ax.axhline(0.5,color=AMB,ls="--",lw=1); ax.text(bb.beta.min(),0.56,"safe-band edge",fontsize=7,color=AMB)
ax.set_xlabel("Attack setpoint bias  β  (p.u.)"); ax.set_ylabel("Settled freq. deviation (Hz)")
save(fig,"figB1_beta_frequency_sweep.png")

# ============ figB2 work sweep: detection vs W (supervised vs label-free) ============
clf_full=rf().fit(df[HPC].values,y)          # trained on the primary set
iso2=IsolationForest(n_estimators=300,random_state=0).fit(ben[HPC].values)
thr2=np.percentile(iso2.score_samples(ben[HPC].values),3)
rows=[]
for f in sorted(glob.glob(SWEEP+r"\phase1_sweep_work_*.csv")):
    W=int(re.search(r"work_w(\d+)",f).group(1)); d0=features(pd.read_csv(f)); X=d0[HPC].values
    rows.append((max(W,1), clf_full.predict(X).mean()*100, (iso2.score_samples(X)<thr2).mean()*100))
ws=pd.DataFrame(rows,columns=["W","sup","lf"]).sort_values("W")
fig,ax=plt.subplots(figsize=(3.7,2.8))
ax.plot(ws.W,ws.sup,"-o",color=BEN,ms=4,label="Supervised")
ax.plot(ws.W,ws.lf,"--s",color=AMB,ms=4,label="Label-free")
ax.set_xscale("log"); ax.set_xlabel("Attack computation  W  (iters/step, log)")
ax.set_ylabel("Attacks detected (%)"); ax.set_ylim(-4,108); ax.legend(loc="center right")
save(fig,"figB2_work_detection_sweep.png")

print("\nDONE — 8 figures regenerated from the 3,080-window data.")
