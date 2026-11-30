"""Regenerate Figure 3(a), diagnostics and the report from archived inference outputs."""
import json

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .figure2a_report import STYLES

METHODS = tuple(STYLES)
SIZES = (1,3,5)
SPLITS = ("MNIST","NotMNIST")
BLUES = ("#6baed6","#3182bd","#084594")
REDS = ("#fb9272","#de2d26","#99000d")


def save(fig, root, name):
    root.mkdir(parents=True,exist_ok=True)
    for ext in ("pdf","png"):
        fig.savefig(root/f"{name}.{ext}", dpi=250)


def preview_data(pixels, digits, letters):
    return np.stack([[pixels[s][np.flatnonzero(labels==label)[0]].numpy() for label in classes]
                     for s,labels,classes in (("MNIST",digits,range(10)),("NotMNIST",letters,list("ABCDEFGHIJ")))])


def preview(images, root):
    fig=Figure(figsize=(10,2.6),constrained_layout=True)
    for i, row in enumerate(fig.subplots(2,10)):
        for j, ax in enumerate(row):
            ax.imshow(images[i,j],cmap="gray",vmin=0,vmax=255)
            ax.set_title(str(j) if i==0 else "ABCDEFGHIJ"[j],fontsize=10)
            ax.set(xticks=[],yticks=[])
        row[0].set_ylabel(SPLITS[i])
    save(fig,root,"dataset_preview")


def save_example_pixels(out,pixels,digits,letters):
    # Rank the first outer seed's five-member standard ensemble on each dataset.
    rows, images = [], []
    for split in SPLITS:
        with np.load(out/"scores"/f"ensemble_42_{split}.npz") as data:
            h=data["entropy"][-1]
            for rank,criterion in (("low",h),("high",-h)):
                for i in np.argsort(criterion,kind="stable")[:3]:
                    rows.append(dict(dataset=split,rank=rank,index=int(i),
                                     annotation=str((digits if split=="MNIST" else letters)[i]),
                                     digit=int(data["digit"][-1,i]),entropy=float(h[i]),
                                     msp=float(data["msp"][-1,i]),disagreement=float(data["disagreement"][-1,i])))
                    images.append(pixels[split][int(i)].numpy())
    pd.DataFrame(rows).to_csv(out/"examples.csv",index=False)
    np.savez_compressed(out/"display_pixels.npz",preview=preview_data(pixels,digits,letters),examples=np.stack(images))


def render(out):
    root=out/"figures"
    h=pd.read_csv(out/"histograms.csv")
    ds=pd.read_csv(out/"dataset_mean_std.csv")
    det=pd.read_csv(out/"detection_mean_std.csv")
    fig=Figure(figsize=(13,6.1),constrained_layout=True)
    axes=fig.subplots(2,4,sharex=True,sharey="row")
    for row, split in enumerate(SPLITS):
        colors = BLUES if row==0 else REDS
        for col, method in enumerate(METHODS):
            ax=axes[row,col]
            for m,color,style in zip(SIZES,colors,(":","--","-"),strict=True):
                group=h[(h.dataset==split)&(h.method==method)&(h.M==m)].groupby(["left","right"]).density.mean()
                edges=np.r_[group.index.get_level_values(0).to_numpy(),group.index[-1][1]]
                ax.stairs(group,edges,color=color,linestyle=style,linewidth=1.7,label=f"M={m}")
            ax.set_xlim(0,np.log(10))
            ax.set_ylim(bottom=0)
            ax.grid(axis="y",alpha=.2)
            if row==0:
                ax.set_title(STYLES[method][0]+(" (0.1)" if method=="mc_dropout" else ""))
            if col==0:
                ax.set_ylabel(f"{split}\nDensity")
            if col==3:
                ax.legend(frameon=False,fontsize=8)
    fig.supxlabel("Predictive entropy (nats)")
    fig.suptitle("Predictive uncertainty on known digits and unseen letters",fontsize=15)
    save(fig,root,"figure3a")

    for name,label in (("mean_entropy","Mean predictive entropy (nats)"),("entropy_auroc","OOD AUROC"),
                       ("entropy_gap","Mean OOD − ID entropy (nats)")):
        fig=Figure(figsize=(9.6,4) if name=="mean_entropy" else (6.2,4),constrained_layout=True)
        panels=fig.subplots(1,2,sharey=True) if name=="mean_entropy" else [fig.subplots()]
        for j,ax in enumerate(panels):
            frame=ds[ds.dataset==SPLITS[j]] if name=="mean_entropy" else det
            key="entropy_mean" if name=="mean_entropy" else name
            for method in METHODS:
                g=frame[frame.method==method].sort_values("M")
                title,color,marker=STYLES[method]
                ax.errorbar(g.M,g[key+"_mean"],yerr=g[key+"_std"],label=title,color=color,marker=marker,capsize=3)
            ax.set(xticks=SIZES,xlabel="Ensemble members / MC passes")
            if name=="mean_entropy": ax.set_title(SPLITS[j])
            if j==0: ax.set_ylabel(label)
            ax.grid(axis="y",alpha=.2)
            if j==len(panels)-1: ax.legend(frameon=False,fontsize=8)
        save(fig,root,name)

    with np.load(out/"display_pixels.npz") as pixels:
        preview(pixels["preview"],root)
        ex=pd.read_csv(out/"examples.csv")
        fig=Figure(figsize=(9,7.7),constrained_layout=True)
        for (i,r),ax,image in zip(ex.iterrows(),fig.subplots(4,3).flat,pixels["examples"],strict=True):
            ax.imshow(image,cmap="gray",vmin=0,vmax=255)
            ax.set(xticks=[],yticks=[])
            ax.set_title(f"{r.annotation} → {r.digit}    p={r.msp:.3f}    H={r.entropy:.3f}",fontsize=9)
            if i%3==0: ax.set_ylabel(f"{r.dataset}\n{r['rank']} entropy")
        fig.suptitle("Entropy extremes · standard ensemble, seed 42, M=5")
        save(fig,root,"entropy_examples")
    write_report(out,ds,det,h)


def write_report(out,ds,det,h):
    from .run_figure3a import RUN
    config=json.loads((out/"config.json").read_text())
    rt=json.loads((out/"runtime.json").read_text())
    meta=config["notmnist"]
    known=ds.set_index(["method","M","dataset"])
    metrics=det.set_index(["method","M"])
    raw=pd.read_csv(out/"detection_per_seed.csv").set_index(["method","M","seed"])
    dsraw=pd.read_csv(out/"dataset_per_seed.csv").set_index(["method","M","dataset","seed"])
    seeds=(42,123,2026)
    lines=["# Uncertainty on known digits and unseen letters", "",
           f"The 48 existing Figure 2(a) networks were evaluated on {rt['n_id']:,} clean MNIST test digits and "
           f"{rt['n_ood']:,} NotMNIST small glyphs. All inferences used {config['backend']['gpu_model'] or rt['device']}. "
           f"Prediction passes took {rt['inference_seconds']:.1f} s in total. Model fitting and parameter selection were completed previously.",
           "", "![Mean entropy densities](figures/figure3a.png)", "",
           "For each image we compute H(p) = −Σₖ pₖ ln(pₖ) after averaging the class probabilities of M members "
           "or stochastic passes. Entropy ranges from 0 to ln(10) nats. Disagreement is the predictive entropy "
           "minus the mean of the individual entropies. Every panel averages three separately normalized seed "
           "histograms (48 common bins, no smoothing). Each row has a shared vertical scale.",
           "", "## Five-member or five-pass results", "",
           "| Method | ID entropy | OOD entropy | Gap (nats) | Entropy AUROC | AUPR-Out | FPR95 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    def interval(row,k):
        return f"{row[k+'_mean']:.4f} ± {row[k+'_std']:.4f}"
    for method in METHODS:
        q=metrics.loc[method,5]
        values=[interval(known.loc[method,5,s],"entropy_mean") for s in SPLITS]
        values += [interval(q,k) for k in ("entropy_gap","entropy_auroc","entropy_aupr_out","entropy_fpr95")]
        lines.append("| "+ " | ".join([STYLES[method][0],*values])+" |")
    lines+=["","These are means ± sample SD across three outer seeds. Across-image SDs are recorded separately. "
            f"NotMNIST is positive ({rt['n_ood']/(rt['n_id']+rt['n_ood']):.3%} prevalence). AUPR-Out is average precision. "
            "FPR95 is the first observed ID false-positive rate reaching at least 95% OOD recall, with tied scores grouped. "
            "We also report all three detection metrics using 1−MSP. These rankings use individual images. "
            "The detection statistics supplement the paper's density visualization.", "",
            "## Paired evidence", "",
            f"Mean OOD entropy exceeded mean ID entropy in {int((raw.entropy_gap>0).sum())}/36 method–size–seed comparisons. "
            "Gap measures a difference in means, whereas detection metrics also depend on distribution overlap.", "",
            "| Method | OOD entropy M=1 → 3 → 5 | Seeds increasing at both steps | Entropy AUROC M=1 → 3 → 5 |",
            "|---|---|---:|---|"]
    for m in METHODS:
        vals=[known.loc[m,k,"NotMNIST"].entropy_mean_mean for k in SIZES]
        auc=[metrics.loc[m,k].entropy_auroc_mean for k in SIZES]
        cnt=sum(all(dsraw.loc[m,b,"NotMNIST",s].entropy_mean>dsraw.loc[m,a,"NotMNIST",s].entropy_mean for a,b in ((1,3),(3,5))) for s in seeds)
        lines.append(f"| {STYLES[m][0]} | "+ " → ".join(f"{v:.4f}" for v in vals)+f" | {cnt}/3 | "+" → ".join(f"{v:.4f}" for v in auc)+" |")
    lines+=["","For entropy AUROC at M=5, the following paired differences use identical images for both methods.", ""]
    for a,b in (("ensemble","mc_dropout"),("fgsm","ensemble"),("fgsm","random"),("random","ensemble")):
        diff=[raw.loc[a,5,s].entropy_auroc-raw.loc[b,5,s].entropy_auroc for s in seeds]
        lines.append(f"- {STYLES[a][0]} minus {STYLES[b][0]}: {np.mean(diff):+.4f} mean AUROC, positive in {sum(x>0 for x in diff)}/3 seeds.")
    mc=known.loc["mc_dropout",5,"NotMNIST"]
    frac=mc.fraction_entropy_below_0_1_mean
    modes=h[(h.method=="mc_dropout")&(h.M==5)&(h.dataset=="NotMNIST")].groupby(["left","right"]).density.mean()
    a,b=modes.idxmax()
    letters=pd.read_csv(out/"letters.csv")
    ranked=letters[(letters.method=="ensemble")&(letters.M==5)].groupby("letter").agg(
        H=("entropy_mean","mean"), low=("fraction_entropy_below_0_1","mean")).sort_values("H")
    letter=ranked.index[0]
    examples=letters[(letters.method=="ensemble")&(letters.M==5)&(letters.letter==letter)]
    modal_left = {}
    for method in ("ensemble", "fgsm"):
        selected = h[(h.method == method) & (h.dataset == "NotMNIST")]
        modal_left[method] = [selected[selected.M == m].groupby("left").density.mean().idxmax() for m in SIZES]
    deltas = pd.read_csv(out/"figure2a_metric_deltas.csv")
    lines+=["",f"With five MC passes, {frac:.2%} of letters on average had entropy below 0.1 nats. "
            f"The highest mean-density bin was [{a:.3f}, {b:.3f}] nats. The five-member standard ensemble "
            f"assigned entropy below 0.1 to {known.loc['ensemble',5,'NotMNIST'].fraction_entropy_below_0_1_mean:.2%} of letters.",
            "",f"For the five-member standard ensemble, {', '.join(ranked.index[:3])} had the lowest mean entropies. "
            f"The lowest, {letter}, had H={ranked.iloc[0].H:.3f} nats and {ranked.iloc[0].low:.1%} below 0.1. "
            f"Its most frequent predicted digits by seed were {examples.sort_values('seed').most_predicted_digit.tolist()}. "
            "These are digit predictions on glyphs, not letter-class accuracy. The examples panel shows the lowest "
            "and highest three entropies on each dataset under the same model, breaking ties by manifest order.",
            "", "## Comparison with Figure 3(a)", "",
            f"The mean letter entropy gain from one to five members was "
            f"{known.loc['ensemble',5,'NotMNIST'].entropy_mean_mean-known.loc['ensemble',1,'NotMNIST'].entropy_mean_mean:.3f} nats "
            f"for the standard ensemble and {known.loc['mc_dropout',5,'NotMNIST'].entropy_mean_mean-known.loc['mc_dropout',1,'NotMNIST'].entropy_mean_mean:.3f} "
            "for dropout. The faster growth for the standard ensemble and the near-zero dropout mode reproduce the paper's qualitative observations "
            "in this M3 Pro experiment. Random perturbation had the largest five-member mean gap, while FGSM had the highest mean entropy AUROC. "
            "The highest-density OOD bins started at "
            + ", ".join(f"{x:.3f}" for x in modal_left["ensemble"]) + " nats for standard and "
            + ", ".join(f"{x:.3f}" for x in modal_left["fgsm"]) + " for FGSM at M=1, 3, 5. "
            "With these bins the faster FGSM modal shift described in the paper was not reproduced. "
            "A low boundary peak can coexist with substantial mass at higher entropies.",
            "",
            f"Consistency with the previous classification run: maximum absolute discrepancies across the 36 "
            f"ID comparisons were {deltas.accuracy.abs().max():.3g} in accuracy, "
            f"{deltas.nll.abs().max():.3g} in NLL and {deltas.brier_score.abs().max():.3g} in Brier score. "
            "Only the MNIST digits have classification targets for these checks.",
            "", "## Reference protocol and limitations", "",
            "Section 3.5 compares MNIST digits with unseen letters and reports that ensemble entropy grows faster "
            "than MC Dropout entropy on unfamiliar inputs, with some highly confident dropout predictions. "
            "It also discusses the entropy mode for adversarial training. We use M=1,3,5 (the original used 1,5,10), "
            "our validation-selected 20-epoch MLPs and the small NotMNIST archive. A shared-bin histogram is sensitive "
            "to bin width; the sign and magnitude of a change in the mode can differ from those of the mean. "
            "Three seeds and one semantic shift limit generalization. Entropy combines several sources of uncertainty. "
            "[Original paper, §3.5 and Figure 3(a)](https://arxiv.org/pdf/1612.01474)", "",
            f"The archive contained {meta['files_discovered']:,} files, with {len(meta['skipped'])} skipped. "
            "All decoded glyphs were kept. Both datasets use 28×28 grayscale, float32 in [0,1], with no extra normalization, "
            "inversion, augmentation or perturbation. Letter annotations serve only diagnostics. "
            "[Bulatov’s dataset](https://yaroslavvb.blogspot.com/2011/09/notmnist-dataset.html) · "
            "[Verified distribution](https://zenodo.org/records/8274268)", "",
            "## Reproduction", "",
            "From the repository root, place the archive at data/notMNIST_small.zip and use:", "",
            "```bash","curl -fL https://zenodo.org/records/8274268/files/notMNIST_small.zip -o data/notMNIST_small.zip",
            "python3 -m src.mnist.run_figure3a --device mps --final results/mac_m3_pro/mnist_final_figure2a --output results/mac_m3_pro/"+RUN,
            "python3 -m src.mnist.run_figure3a --report-only --output results/mac_m3_pro/"+RUN,"```","",
            "An existing archive can be supplied with --archive. For CUDA or CPU change --device and supply the final "
            "checkpoint directory, config.json, per_seed.csv and the local torchvision MNIST test data. "
            "Scores store M=1,3,5 rows and columns in dataset manifest order. The saved tables, histogram densities and "
            "diagnostic pixels suffice to regenerate all figures offline."]
    (out/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
