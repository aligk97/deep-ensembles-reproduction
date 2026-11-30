"""Generate all paired learning-rate comparisons from completed inference artifacts."""
import hashlib
import json
from pathlib import Path
from shutil import copy2
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from .lr_density import (ROOT, FINAL, OLD, OUT, LABEL, LIMIT, RULES, METHODS, DATASETS, SEEDS,
                         SIZES, analyze, savefig, shifts, write_density)
from .run_figure3a import aggregate, detection

RATES = (.001,.1)
CONDITIONS = [(m,r) for m in METHODS for r in RATES]
CLASS_METRICS = ["accuracy","classification_error","nll","brier_score","training_seconds","inference_seconds"]
DATA_METRICS = ["entropy_mean","entropy_median","entropy_sd_examples","msp_mean","disagreement_mean",
                "fraction_entropy_below_0_1","percent_entropy_below_0_1"]
DET_METRICS = ["entropy_gap"]+[f"{v}_{metric}" for v in ("entropy","msp") for metric in ("auroc","aupr_out","fpr95")]


def raw_folder(rate):
    return OUT/"scores"/f"lr_{rate}"


def ood_tables():
    datasets, comparisons=[],[]
    for method, rate in CONDITIONS:
        for seed in SEEDS:
            scores={}
            for dataset in DATASETS:
                with np.load(raw_folder(rate)/f"{method}_{seed}_{dataset}.npz") as f:
                    scores[dataset] = {k:f[k] for k in f.files}
            for i,m in enumerate(SIZES):
                key=dict(lr=rate,method=method,seed=seed,M=m)
                for dataset,a in scores.items():
                    h=a["entropy"][i]
                    datasets.append(dict(**key,dataset=dataset,n=len(h),entropy_mean=h.mean(),entropy_median=np.median(h),
                            entropy_sd_examples=h.std(ddof=1),msp_mean=a["msp"][i].mean(),
                            disagreement_mean=a["disagreement"][i].mean(),fraction_entropy_below_0_1=(h<.1).mean(),
                            percent_entropy_below_0_1=100*(h<.1).mean()))
                known,unknown=(scores[d] for d in DATASETS)
                row=dict(**key,entropy_gap=unknown["entropy"][i].mean()-known["entropy"][i].mean())
                for field in ("entropy","msp"):
                    a,b=known[field][i],unknown[field][i]
                    metrics=detection(a,b) if field=="entropy" else detection(1-a,1-b)
                    row.update({f"{field}_{k}":v for k,v in metrics.items()})
                comparisons.append(row)
    return pd.DataFrame(datasets),pd.DataFrame(comparisons)


def effects(frame,keys,metrics,stem):
    index=["method","lr","seed",*keys]
    by=frame.set_index(index)[metrics].sort_index()
    paired=by.xs(.1,level="lr")-by.xs(.001,level="lr")
    interaction=paired.xs("fgsm",level="method")-paired.xs("ensemble",level="method")
    for tag,values,groups in (("paired_lr",paired,["method",*keys]),("interaction",interaction,keys)):
        result=values.reset_index()
        result.to_csv(OUT/f"{stem}_{tag}_per_seed.csv",index=False)
        aggregate(result,groups,metrics).to_csv(OUT/f"{stem}_{tag}_mean_std.csv",index=False)


def metric_tables():
    base=pd.read_csv(FINAL/"per_seed.csv").rename(columns=dict(ensemble_size="M",experiment_seed="seed"))
    cls=pd.concat([base[base.method.isin(METHODS)].assign(lr=.001),pd.read_csv(OUT/"classification_new.csv").assign(lr=.1)])
    ds,det=ood_tables()
    for name,frame,keys,metrics,expected in (("classification",cls,["M"],CLASS_METRICS,36),
            ("dataset",ds,["dataset","M"],DATA_METRICS,72),("detection",det,["M"],DET_METRICS,36)):
        if len(frame)!=expected or frame.duplicated(["lr","method","seed",*keys]).any():
            raise ValueError(f"Incomplete {name} comparison")
        if name!="classification":
            ref=pd.read_csv(OLD/f"{name}_per_seed.csv")
            index=["method","seed",*keys]
            common=[m for m in metrics if m in ref]
            actual=frame[frame.lr==.001].set_index(index)[common].sort_index()
            original=ref[ref.method.isin(METHODS)].set_index(index)[common].sort_index()
            pd.testing.assert_frame_equal(actual,original,atol=1e-12,rtol=1e-12)
        new=frame[frame.lr==.1]
        new.to_csv(OUT/f"{name}_new.csv",index=False)
        new_summary=aggregate(new,["method",*keys],metrics)
        new_summary.to_csv(OUT/f"{name}_new_mean_std.csv",index=False)
        frame.to_csv(OUT/f"{name}_per_seed.csv",index=False)
        aggregate(frame,["lr","method",*keys],metrics).to_csv(OUT/f"{name}_mean_std.csv",index=False)
        effects(frame,keys,metrics,name)
    return cls,ds,det


def condition_curves(ax,frame,metric,ylabel):
    for idx,(method,rate) in enumerate(CONDITIONS):
        data=frame[(frame.method==method)&(frame.lr==rate)].groupby("M")[metric]
        ax.errorbar(SIZES,data.mean(),yerr=data.std(),capsize=3,
                    marker="o" if method=="ensemble" else "s", linestyle="-" if rate==.1 else "--",
                    color=f"C{idx}",label=f"{LABEL[method]}, LR {rate}")
    ax.set(xticks=SIZES,xlabel="Ensemble size",ylabel=ylabel)
    ax.grid(axis="y",alpha=.22)


def results_figures(cls,ds,det,avg):
    for name,panels in (("C_classification",[(cls,c,t) for c,t in zip(CLASS_METRICS[1:4],
                                ("Classification error (%)","NLL","Class-normalized Brier"))]),
                        ("F_ood_auroc",[(det,"entropy_auroc","OOD AUROC (entropy)")]),
                        ("G_mean_entropy",[(ds[ds.dataset==d],"entropy_mean",d+" mean entropy (nats)") for d in DATASETS])):
        fig,axs=plt.subplots(1,len(panels),figsize=(5*len(panels),4),squeeze=False,layout="constrained")
        for ax,(frame,metric,title) in zip(axs[0],panels):
            condition_curves(ax,frame,metric,title)
        axs[0,0].legend(fontsize=8)
        fig.suptitle("Mean ± sample SD over three outer seeds")
        savefig(fig,name)
    fig,axs=plt.subplots(2,4,figsize=(14,6),sharex=True,sharey="row",layout="constrained")
    edges=np.linspace(0,LIMIT,49)
    for col,(method,rate) in enumerate(CONDITIONS):
        for row,dataset in enumerate(DATASETS):
            ax=axs[row,col]
            hs=[]
            for seed in SEEDS:
                with np.load(raw_folder(rate)/f"{method}_{seed}_{dataset}.npz") as f:
                    hs.append(f["entropy"])
            for i,m in enumerate(SIZES):
                ax.stairs(np.mean([np.histogram(h[i],bins=edges,density=True)[0] for h in hs],axis=0),
                          edges,label=f"M={m}")
            if row==0: ax.set_title(f"{LABEL[method]} · LR {rate}")
            if col==0: ax.set_ylabel(dataset+" density")
    axs[0,0].legend()
    fig.supxlabel("Predictive entropy (nats)")
    savefig(fig,"D_entropy_distributions")
    settings=["hist48"]+["reflected "+r for r in RULES]
    fig,axs=plt.subplots(1,5,figsize=(16,3.7),sharey=True,layout="constrained")
    for ax,setting in zip(axs,settings):
        for j,(method,rate) in enumerate(CONDITIONS):
            row=avg[(avg.method==method)&(avg.lr==rate)&(avg.dataset=="NotMNIST")&(avg.setting==setting)].sort_values("M")
            ax.plot(row.M,row["mode"],marker="o" if method=="ensemble" else "s",ls="-" if rate==.1 else "--",
                    color=f"C{j}",label=f"{LABEL[method]}, LR {rate}")
        ax.set(title=setting,xlabel="Ensemble size",xticks=SIZES)
    axs[0].set_ylabel("NotMNIST entropy mode (nats)")
    axs[0].legend(fontsize=7)
    fig.suptitle("Modes of the three-seed average density")
    savefig(fig,"E_modal_shift")


def summaries():
    base=raw_folder(.001)
    base.mkdir(parents=True,exist_ok=True)
    for p in (OLD/"scores").glob("*.npz"):
        copy2(p,base/p.name)
    for name in ("mnist_manifest.csv","notmnist_manifest.csv"):
        copy2(OLD/name,OUT/name)
    cls,ds,det=metric_tables()
    per,avg,_=analyze(.1,raw_folder(.1),METHODS)
    def combine(df,name):
        old=pd.read_csv(OUT/f"phase_a_modes_{name}.csv")
        return pd.concat([old[old.method.isin(METHODS)],df],ignore_index=True)
    per,avg=combine(per,"per_seed"),combine(avg,"average_density")
    write_density(per,avg,"combined")
    s,relative=shifts(per)
    effects(s,["dataset","setting"],["mode1","mode3","mode5","shift13","shift35","shift15"],"modal")
    _,average_relative=shifts(avg)
    idx=["lr","dataset","setting"]
    vals=average_relative.set_index(idx)
    (vals.xs(.1,level="lr")-vals.xs(.001,level="lr")).to_csv(OUT/"modal_interaction_average_density.csv")
    results_figures(cls,ds,det,avg)


def verify_and_export():
    audit=OUT/"audit"
    hashes=json.loads((audit/"existing_sha256.json").read_text())
    for relative,expected in hashes.items():
        with (ROOT.parents[1]/relative).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
                raise ValueError(f"Existing artifact changed: {relative}")
    (audit/"integrity.json").write_text(json.dumps(dict(existing_files=len(hashes),sha256_match=True)))
    archive=OUT.with_suffix(".zip")
    tmp=archive.with_suffix(".tmp")
    required=["summary.md","reproduction.md","checkpoint_manifest.csv","correctness_tests.txt","runtime.json"]
    for name in required:
        if not (OUT/name).is_file(): raise ValueError(name)
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file() and "checkpoints" not in p.relative_to(OUT).parts and p.suffix not in (".lock",".tmp"):
                z.write(p,p.relative_to(OUT.parent))
        for name in ("ood_lr_report","run_ood_lr","lr_density","run_figure2a","ood_lr_audit","ood_lr_summary"):
            p=Path(__file__).with_name(name+".py")
            z.write(p,OUT.name+"/source/"+p.name)
    with ZipFile(tmp) as z:
        if z.testzip() is not None or any(n.endswith(".pth") for n in z.namelist()):
            raise ValueError("Invalid export")
    tmp.replace(archive)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export",action="store_true")
    if p.parse_args().export:
        verify_and_export()
    else:
        summaries()

