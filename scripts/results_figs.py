# -*- coding: utf-8 -*-
"""Cross-architecture results figures (IEEE-14 / IEEE-39 / IEEE-118) for the paper's
results section. Recomputes every detect.py / anomaly_detect.py experiment on each of the
three matched 3,080-window datasets and renders a clean single-column figure set + a master
results table. All numbers are measured, nothing hardcoded."""
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
import glob, os, warnings, numpy as np, pandas as pd
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import precision_recall_fscore_support, roc_curve, auc, confusion_matrix
warnings.filterwarnings("ignore")

OUT = os.path.join(ROOT, "figures")
SCR = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

ARCHS = [("IEEE-14",  os.path.join(ROOT, "datasets", "ieee14_3080windows")),
         ("IEEE-39",  os.path.join(ROOT, "datasets", "ieee39_3080windows")),
         ("IEEE-118", os.path.join(ROOT, "datasets", "ieee118_3080windows"))]
ACOL = {"IEEE-14": "#3b6ea5", "IEEE-39": "#d98a29", "IEEE-118": "#4f9d69"}

HPC = ["clk_ps","inst_ps","br_ps","llcmiss_ps","brmiss_ps","agg_ps",
       "ipc","llc_missrate","br_missrate","br_density"]
RT  = ["exec_ms","deadline_miss"]
PHYS= ["kf_anomaly","kf_innov","phys_resid"]
PURE_SETPOINT = ["attack_phys","phys_only"]

mpl.rcParams.update({
 "savefig.dpi":300,"figure.dpi":140,"font.size":9,"font.family":"DejaVu Sans",
 "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.8,
 "axes.labelsize":9.5,"xtick.labelsize":8.6,"ytick.labelsize":8.4,
 "legend.fontsize":8,"legend.frameon":False,"axes.grid":True,"grid.alpha":0.22,
 "grid.linewidth":0.6})

def load(folder):
    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(folder,"phase1_*.csv"))],
                   ignore_index=True)
    df = df[df["elapsed_s"] > 0].copy()
    el = df["elapsed_s"].astype(float)
    safe = lambda a,b: a/(b.replace(0,np.nan))
    df["clk_ps"]=df.cpu_clk/el; df["inst_ps"]=df.inst_ret/el; df["br_ps"]=df.br_inst/el
    df["llcmiss_ps"]=df.llc_miss/el; df["brmiss_ps"]=df.br_miss/el; df["agg_ps"]=df.cpu2_agg/el
    df["ipc"]=safe(df.inst_ret,df.cpu_clk).fillna(0)
    df["llc_missrate"]=safe(df.llc_miss,df.llc_ref).fillna(0)
    df["br_missrate"]=safe(df.br_miss,df.br_inst).fillna(0)
    df["br_density"]=safe(df.br_inst,df.inst_ret).fillna(0)
    df["oob"]=pd.to_numeric(df["oob"],errors="coerce").fillna(0).astype(int)
    df["is_attack"]=pd.to_numeric(df["is_attack"],errors="coerce").fillna(0).astype(int)
    for c in RT+PHYS: df[c]=pd.to_numeric(df[c],errors="coerce").fillna(0)
    return df

def rf_pred(data, feats, proba=False):
    X=data[feats].values; y=data.is_attack.values; g=data.run_id.values
    k=min(5,len(set(g)))
    clf=RandomForestClassifier(300,random_state=0,min_samples_leaf=2)
    m="predict_proba" if proba else "predict"
    out=cross_val_predict(clf,X,y,cv=GroupKFold(k),groups=g,method=m)
    return (out[:,1] if proba else out), y

def f1_of(data,feats):
    yhat,y=rf_pred(data,feats)
    return precision_recall_fscore_support(y,yhat,average="binary",zero_division=0)[:3]

# ---------------------------------------------------------------- gather metrics
CONFIGS = [("Compute (HPC)", "hpc"), ("HPC + freq","hpcf"), ("Real-time","rt"),
           ("Physics","phys"), ("Full fusion","full")]
res={}   # arch -> config -> (p,r,f1)
proba={} # arch -> (scores,y) for full fusion
peratk={}# arch -> Series detection by attack label (full fusion)
fpr_tab={}
imp={}   # arch -> {channel: importance}
dilemma={}# arch -> {"hpc":[lo,mid,hi],"full":[...]}
lfree={} # arch -> (benignFP, attack recall)
tables=[]

ATK_LABELS=["attack_inproc","attack_malware","attack_mimic","attack_phys","attack_mask"]
ATK_PRETTY=["In-proc bias","Malware","Compute-mimic","Setpoint (physics)","UC6 masked"]

for name,folder in ARCHS:
    print("== loading",name)
    df=load(folder)
    res[name]={}
    # config F1s (match detect.py: HPC-only excludes pure-setpoint attacks)
    res[name]["hpc"]  = f1_of(df[~df.label.isin(PURE_SETPOINT)], HPC)
    res[name]["hpcf"] = f1_of(df, HPC+["oob"])
    res[name]["rt"]   = f1_of(df, RT)
    res[name]["phys"] = f1_of(df, PHYS)
    fullfeat=HPC+["oob"]+RT+PHYS
    sc,y=rf_pred(df,fullfeat,proba=True); proba[name]=(sc,y)
    yhat=(sc>=0.5).astype(int)
    p,r,f1,_=precision_recall_fscore_support(y,yhat,average="binary",zero_division=0)
    res[name]["full"]=(p,r,f1)
    # per-attack detection (full fusion)
    d=df.copy(); d["pred"]=yhat
    peratk[name]=d[d.is_attack==1].groupby("label").pred.mean()
    # overall FPR + hard-benign FP
    cm=confusion_matrix(y,yhat); tn,fp=cm[0,0],cm[0,1]
    fpr_tab[name]=fp/(fp+tn)
    # feature importance by channel (single fit on all data)
    clf=RandomForestClassifier(300,random_state=0,min_samples_leaf=2).fit(df[fullfeat].values,df.is_attack.values)
    fi=dict(zip(fullfeat,clf.feature_importances_))
    imp[name]={"Compute":sum(fi[c] for c in HPC),"Frequency":fi["oob"],
               "Timing":sum(fi[c] for c in RT),"Physics":sum(fi[c] for c in PHYS)}
    # attacker's dilemma: per-channel signal on the MASKED attack vs shadow-work budget.
    # Suppressing the physics residual (verifier) costs shadow work, which inflates the
    # host-side compute + timing signals -> no single budget hides from all channels.
    def budget(rid):
        for b in ("uc6lo","uc6mid","uc6hi"):
            if b in rid: return b
        return None
    sm=df[df.label=="attack_mask"].copy(); sm["bud"]=sm.run_id.map(budget)
    dilemma[name]=sm.groupby("bud")[["phys_resid","agg_ps","exec_ms"]].mean()\
                    .reindex(["uc6lo","uc6mid","uc6hi"])
    # label-free (IsolationForest, benign-only)
    ben=df[df.is_attack==0].reset_index(drop=True); atk=df[df.is_attack==1].copy()
    oof=np.zeros(len(ben),dtype=int)
    for tr,te in GroupKFold(min(5,ben.run_id.nunique())).split(ben[HPC].values,groups=ben.run_id.values):
        c=IsolationForest(n_estimators=300,random_state=0).fit(ben[HPC].values[tr])
        thr=np.percentile(c.score_samples(ben[HPC].values[tr]),3)
        oof[te]=(c.score_samples(ben[HPC].values[te])<thr).astype(int)
    c=IsolationForest(n_estimators=300,random_state=0).fit(ben[HPC].values)
    thr=np.percentile(c.score_samples(ben[HPC].values),3)
    ar=(c.score_samples(atk[HPC].values)<thr).astype(int)
    lfree[name]=(oof.mean(), ar.mean())
    # table rows
    for cf_name,cf in CONFIGS:
        p,r,f1=res[name][cf]
        tables.append([name,cf_name,round(p,3),round(r,3),round(f1,3)])

# ================================================================ FIGURES
def savefig(fig,fn):
    fig.savefig(os.path.join(OUT,fn),bbox_inches="tight",pad_inches=0.04)
    fig.savefig(os.path.join(SCR,fn),bbox_inches="tight",pad_inches=0.04)
    plt.close(fig); print("wrote",fn)

archn=[a for a,_ in ARCHS]

# ---- R1 channel ablation grouped bar ---------------------------------------
fig,ax=plt.subplots(figsize=(6.6,3.2))
ccol=["#8c8c8c","#3b6ea5","#c9a227","#7a5195","#2e7d4f"]
x=np.arange(len(archn)); w=0.16
for i,(cf_name,cf) in enumerate(CONFIGS):
    vals=[res[a][cf][2] for a in archn]
    b=ax.bar(x+(i-2)*w,vals,w,color=ccol[i],label=cf_name)
    for bb in b: ax.text(bb.get_x()+bb.get_width()/2,bb.get_height()+0.006,
                         f"{bb.get_height():.2f}",ha="center",fontsize=5.6,color="#333")
ax.set_xticks(x); ax.set_xticklabels(archn); ax.set_ylabel("F1 score (grouped CV)")
ax.set_ylim(0,1.06); ax.grid(axis="x",visible=False)
ax.legend(loc="lower center",bbox_to_anchor=(0.5,1.01),ncol=5,fontsize=7)
savefig(fig,"figR1_channel_ablation.png")

# ---- R2 full-fusion headline metrics ---------------------------------------
fig,ax=plt.subplots(figsize=(5.6,3.0))
mets=["Precision","Recall","F1"]; mcol=["#3b6ea5","#d98a29","#4f9d69"]; w=0.24
for i,mn in enumerate(mets):
    vals=[res[a]["full"][i] for a in archn]
    b=ax.bar(x+(i-1)*w,vals,w,color=mcol[i],label=mn)
    for bb in b: ax.text(bb.get_x()+bb.get_width()/2,bb.get_height()+0.001,
                         f"{bb.get_height():.3f}",ha="center",fontsize=6.6,color="#333")
ax.set_xticks(x); ax.set_xticklabels(archn); ax.set_ylabel("Score (grouped CV)")
ax.set_ylim(0.90,1.008); ax.grid(axis="x",visible=False)
ax.legend(loc="lower center",bbox_to_anchor=(0.5,1.01),ncol=3,fontsize=7.6)
savefig(fig,"figR2_fusion_metrics.png")

# ---- R3 ROC overlay ---------------------------------------------------------
fig,ax=plt.subplots(figsize=(4.4,4.0))
for a in archn:
    sc,y=proba[a]; fp,tp,_=roc_curve(y,sc); A=auc(fp,tp)
    ax.plot(fp,tp,color=ACOL[a],lw=1.7,label=f"{a}  (AUC={A:.3f})")
ax.plot([0,1],[0,1],ls="--",lw=0.8,color="#999")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_xlim(-0.01,1); ax.set_ylim(0,1.01); ax.legend(loc="lower right",fontsize=8)
savefig(fig,"figR3_roc_fusion.png")
# zoomed inset version
fig,ax=plt.subplots(figsize=(4.4,4.0))
for a in archn:
    sc,y=proba[a]; fp,tp,_=roc_curve(y,sc); A=auc(fp,tp)
    ax.plot(fp,tp,color=ACOL[a],lw=1.8,label=f"{a}  (AUC={A:.3f})",marker="")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_xlim(0,0.15); ax.set_ylim(0.85,1.005); ax.legend(loc="lower right",fontsize=8)
savefig(fig,"figR3b_roc_zoom.png")

# ---- R4 per-attack detection heatmap ---------------------------------------
M=np.array([[peratk[a].get(l,np.nan) for a in archn] for l in ATK_LABELS])
fig,ax=plt.subplots(figsize=(4.6,3.4))
cmap=LinearSegmentedColormap.from_list("gr",["#f4f7f2","#cfe6c9","#4f9d69","#1f6b3b"])
im=ax.imshow(M,cmap=cmap,vmin=0.7,vmax=1.0,aspect="auto")
ax.set_xticks(range(len(archn))); ax.set_xticklabels(archn)
ax.set_yticks(range(len(ATK_LABELS))); ax.set_yticklabels(ATK_PRETTY)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v=M[i,j]; ax.text(j,i,f"{v:.2f}",ha="center",va="center",
                          fontsize=8.5,color="white" if v>0.9 else "#222")
ax.grid(False)
cb=fig.colorbar(im,ax=ax,fraction=0.046,pad=0.04); cb.set_label("Detection rate (full fusion)",fontsize=8)
cb.ax.tick_params(labelsize=7)
savefig(fig,"figR4_perattack_heatmap.png")

# ---- R5 supervised vs label-free -------------------------------------------
fig,ax=plt.subplots(figsize=(5.6,3.0)); w=0.28
sup_r=[res[a]["full"][1] for a in archn]           # supervised fusion recall
lf_r =[lfree[a][1] for a in archn]                 # label-free attack recall
b1=ax.bar(x-w/2,sup_r,w,color="#3b6ea5",label="Supervised fusion (recall)")
b2=ax.bar(x+w/2,lf_r,w,color="#c07a1e",label="Label-free IsolationForest (recall)")
for bs in (b1,b2):
    for bb in bs: ax.text(bb.get_x()+bb.get_width()/2,bb.get_height()+0.006,
                         f"{bb.get_height():.2f}",ha="center",fontsize=6.6,color="#333")
ax.set_xticks(x); ax.set_xticklabels(archn); ax.set_ylabel("Attack recall")
ax.set_ylim(0,1.05); ax.grid(axis="x",visible=False)
ax.legend(loc="lower center",bbox_to_anchor=(0.5,1.01),ncol=2,fontsize=7.4)
savefig(fig,"figR5_supervised_vs_labelfree.png")

# ---- R6 attacker's dilemma: channel signal vs shadow-work budget -----------
fig,axs=plt.subplots(1,3,figsize=(7.6,2.9),sharey=True)
budx=[0,1,2]; budlab=["Low","Med","High"]
for ax,a in zip(axs,archn):
    g=dilemma[a]
    comp=g["agg_ps"].values/g["agg_ps"].values[0]
    tim =g["exec_ms"].values/g["exec_ms"].values[0]
    phys=g["phys_resid"].values/g["phys_resid"].values[0]
    ax.plot(budx,comp,"-o",color="#3b6ea5",lw=1.8,ms=5,label="Compute rate, HPC (↑)")
    ax.plot(budx,tim ,"-^",color="#c9a227",lw=1.6,ms=5,label="Loop exec time (↑)")
    ax.plot(budx,phys,"-s",color="#2e7d4f",lw=1.8,ms=5,label="Physics residual, verifier (↓)")
    ax.set_title(a,fontsize=9.5); ax.set_xticks(budx); ax.set_xticklabels(budlab)
    ax.set_xlabel("Shadow-work budget W"); ax.grid(alpha=0.22); ax.set_ylim(-0.15,3.4)
axs[0].set_ylabel("Channel signal\n(indexed to low-W)")
axs[1].legend(loc="lower center",bbox_to_anchor=(0.5,1.13),ncol=3,fontsize=6.6)
savefig(fig,"figR6_attacker_dilemma.png")

# ---- R7 feature importance by channel (stacked) ----------------------------
fig,ax=plt.subplots(figsize=(5.4,3.0))
chans=["Compute","Frequency","Timing","Physics"]; chcol=["#3b6ea5","#8c8c8c","#c9a227","#7a5195"]
bottom=np.zeros(len(archn))
for ci,ch in enumerate(chans):
    vals=np.array([imp[a][ch] for a in archn])
    ax.bar(archn,vals,0.55,bottom=bottom,color=chcol[ci],label=ch)
    for j,v in enumerate(vals):
        if v>0.04: ax.text(j,bottom[j]+v/2,f"{v:.2f}",ha="center",va="center",fontsize=6.8,color="white")
    bottom+=vals
ax.set_ylabel("Random-Forest importance share"); ax.set_ylim(0,1.02)
ax.grid(axis="x",visible=False)
ax.legend(loc="lower center",bbox_to_anchor=(0.5,1.01),ncol=4,fontsize=7.4)
savefig(fig,"figR7_feature_importance.png")

# ---- R8 physics-channel separation (kf_anomaly) ----------------------------
fig,axs=plt.subplots(1,3,figsize=(7.4,2.9),sharey=False)
for ax,(name,folder) in zip(axs,ARCHS):
    df=load(folder)
    ben=df[df.is_attack==0]["kf_anomaly"].values
    atk=df[df.label=="attack_phys"]["kf_anomaly"].values
    bp=ax.boxplot([ben,atk],tick_labels=["Benign","Setpoint\nattack"],
                  showfliers=False,patch_artist=True,widths=0.55) if hasattr(plt,"boxplot") else None
    for patch,c in zip(bp["boxes"],["#8fb4d6","#e0a05a"]): patch.set_facecolor(c); patch.set_alpha(0.8)
    for med in bp["medians"]: med.set_color("#222")
    ax.set_title(name,fontsize=9.5); ax.grid(alpha=0.22,axis="y")
axs[0].set_ylabel("Kalman anomaly (physics)")
savefig(fig,"figR8_physics_separation.png")

# ================================================================ TABLE
tab=pd.DataFrame(tables,columns=["Architecture","Channel config","Precision","Recall","F1"])
tab.to_csv(os.path.join(OUT,"master_results_table.csv"),index=False)
def md_table(dframe):
    cols=list(dframe.columns)
    s="| "+" | ".join(cols)+" |\n|"+"|".join(["---"]*len(cols))+"|\n"
    for _,row in dframe.iterrows():
        s+="| "+" | ".join(str(v) for v in row.values)+" |\n"
    return s
with open(os.path.join(OUT,"master_results_table.md"),"w",encoding="utf-8") as fh:
    fh.write("# Master results table (grouped-CV, supervised RandomForest)\n\n")
    fh.write(md_table(tab)); fh.write("\n\n## Overall false-positive rate (full fusion)\n\n")
    for a in archn: fh.write(f"- {a}: FPR = {fpr_tab[a]*100:.2f}%  |  label-free benign FP = {lfree[a][0]*100:.1f}%, attack recall = {lfree[a][1]*100:.1f}%\n")
print("\nMASTER TABLE:\n",tab.to_string(index=False))
print("\nFPR:",{a:round(fpr_tab[a],4) for a in archn})
print("done.")
