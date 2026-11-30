"""Write the supplementary report from the verified paired results."""
import json

import numpy as np
import pandas as pd

from .lr_density import OUT, METHODS, SEEDS, LABEL


def markdown_table(cols, rows):
    return "\n".join(["| "+" | ".join(cols)+" |","|"+"|".join(["---"]*len(cols))+"|"]+
                     ["| "+" | ".join(map(str,r))+" |" for r in rows])


def summary():
    def read(name):
        return pd.read_csv(OUT/(name+".csv"))
    stats=read("combined_relative_shifts_average_density").query("dataset=='NotMNIST'")
    seeds=read("combined_relative_shifts_per_seed").query("dataset=='NotMNIST'")
    ds=read("dataset_mean_std")
    det=read("detection_mean_std")
    cls=read("classification_mean_std")
    measured=read("checkpoint_manifest")
    paired=read("detection_paired_lr_per_seed")
    modes=read("combined_modes_average_density").query("dataset=='NotMNIST' and setting=='hist48'")
    dataset_effect=read("dataset_interaction_mean_std").query("M==5 and dataset=='NotMNIST'").iloc[0]
    det_effect=read("detection_interaction_mean_std").query("M==5").iloc[0]
    assert len(measured)==30 and (measured.epoch==20).all()
    def uncertainty(row,k,precision=4):
        return f"{row[k+'_mean']:.{precision}f} ± {row[k+'_std']:.{precision}f}"
    performance,uncertainty_rows,mode_rows,changes=[],[],[],[]
    for method in METHODS:
        for rate in (.001,.1):
            key=(method,rate,5)
            c=cls.set_index(["method","lr","M"]).loc[key]
            d=det.set_index(["method","lr","M"]).loc[key]
            datasets=ds.set_index(["method","lr","M","dataset"])
            performance.append([LABEL[method],rate,uncertainty(c,"classification_error",3),uncertainty(c,"nll"),
                                uncertainty(c,"brier_score",6)])
            uncertainty_rows.append([LABEL[method],rate,uncertainty(datasets.loc[(*key,"MNIST")],"entropy_mean"),
                    uncertainty(datasets.loc[(*key,"NotMNIST")],"entropy_mean"),uncertainty(d,"entropy_gap"),
                    uncertainty(d,"entropy_auroc"),uncertainty(d,"entropy_aupr_out"),uncertainty(d,"entropy_fpr95")])
            v=modes[(modes.method==method)&(modes.lr==rate)].sort_values("M")["mode"].tolist()
            mode_rows.append([LABEL[method],rate,*[f"{x:.4f}" for x in v],f"{v[-1]-v[0]:+.4f}"])
        change=[]
        for frame, metric in ((cls,"classification_error"),(cls,"nll"),(cls,"brier_score"),(ds.query("dataset=='NotMNIST'"),"entropy_mean"),(det,"entropy_auroc")):
            vals=frame[(frame.method==method)&(frame.M==5)].set_index("lr")[metric+"_mean"]
            change.append(vals[.1]-vals[.001])
        changes.append([LABEL[method],*[f"{x:+.6f}" for x in change]])
    contrast=stats.pivot(index="setting",columns="lr",values="shift15")
    sensitivity=[[k,f"{x[.001]:+.4f}",f"{x[.1]:+.4f}",f"{x[.1]-x[.001]:+.4f}"] for k,x in contrast.iterrows()]
    primary=contrast.loc["hist48"]
    seed_rows=[]
    for rate in (.001,.1):
        s=seeds[(seeds.lr==rate)&(seeds.setting=="hist48")].set_index("seed").loc[list(SEEDS)]
        seed_rows.append([rate,*[f"{v:+.4f}" for v in s.shift15]])
    direction=("faster" if primary[.1]>1e-8 else "equally fast" if abs(primary[.1])<1e-8 else "slower")
    seed_count=int((seeds.query("lr==0.1 and setting=='hist48'").shift15>1e-8).sum())
    conclusion=("Raising the rate recovers the direction of the paper’s observation for the primary histogram in this setup."
                if primary[.1]>1e-8 else "Raising the rate to 0.1 does not recover the paper’s faster AT shift for the primary histogram.")
    density_notes=[]
    for rate in (.001,.1):
        values=contrast[rate].to_numpy()
        eps=1e-8
        counts=[int(np.sum(values>eps)),int(np.sum(np.abs(values)<=eps)),int(np.sum(values< -eps))]
        densities=[]
        for seed in SEEDS:
            with np.load(OUT/"scores"/f"lr_{rate}"/f"fgsm_{seed}_NotMNIST.npz") as f:
                densities.append(np.histogram(f["entropy"][2],bins=np.linspace(0,np.log(10),49),density=True)[0])
        density=np.mean(densities,axis=0)
        top=np.argsort(-density,kind="stable")[:2]
        density_notes.append(f"At LR {rate}, {counts[0]} of 12 predefined estimators gave a larger AT shift, "
            f"{counts[1]} an equal shift and {counts[2]} a smaller shift. At M=5, the two highest AT bins "
            f"had lower edges {top[0]*np.log(10)/48:.3f} and {top[1]*np.log(10)/48:.3f} nats "
            f"with densities {density[top[0]]:.3f} and {density[top[1]]:.3f} per nat.")
    changes_by_size=[]
    for method in METHODS:
        fragments=[]
        for frame,col,name in ((cls,"classification_error","error (pp)"),(det,"entropy_auroc","AUROC")):
            w=frame[frame.method==method].pivot(index="M",columns="lr",values=col+"_mean")
            fragments.append(name+" "+", ".join(f"{v:+.4f}" for v in w[.1]-w[.001]))
        changes_by_size.append(LABEL[method]+" (M=1, 3, 5 respectively): "+"; ".join(fragments)+".")
    lines=["# Learning rate and the entropy mode on unseen letters",
        "## Question and controlled comparison",
        "Section 3.5 of the original study describes a slightly faster increase in the entropy mode for adversarial ensembles on unseen classes. "
        "Section 3.1 gives a general fixed Adam rate of 0.1 and feature-wise perturbation ranges. Section 3.4 uses a three-hidden-layer, 200-unit MNIST MLP with BatchNorm and ReLU. "
        "The published histograms display M=1,5,10. Our previous 48-bin result at 0.001 motivated this study. [Original paper](https://arxiv.org/pdf/1612.01474)",
        "All 30 new members trained from their paired initializations at a fixed rate of 0.1 for 20 full epochs on 60,000 MNIST training images. "
        "Each method used five members per seed (42, 123, 2026). Ordered prefixes use arithmetic means of probabilities. "
        "Adam settings, batch size 100, global FGSM epsilon 0.01, clipping and summed clean/adversarial loss follow the previous experiment. "
        "All 15 continued standard baseline members have audited 10-epoch source hashes, matching histories, Adam steps and saved CPU, GPU and shuffle RNG states. "
        "The continuation path restores those states. Final shuffle states and initial-weight digests match member by member across rates.",
        "## Primary mode and estimator sensitivity",
        markdown_table(["Method","LR","Mode M=1","Mode M=3","Mode M=5","Shift 1→5"],mode_rows),
        "Modes above use the lower edge of the highest of 48 common entropy bins in the equal-weight average of the three seed densities. Values are nats. "
        "Positive relative shifts below mean that AT moved farther to the right than standard. The last column is the method-by-rate interaction for this modal shift.",
        markdown_table(["Estimator","Relative shift at 0.001","Relative shift at 0.1","Interaction"],sensitivity),
        " ".join(density_notes),
        "Primary relative shifts computed within each individual seed:",
        markdown_table(["LR","42","123","2026"],seed_rows),
        f"At 0.1 the aggregate primary mode moved {direction} under AT. Faster AT movement appeared in {seed_count}/3 paired seeds. "
        "Averaging modes and taking the mode of averaged densities can give different answers. The paired seed and average-density CSVs include both increments (1→3 and 3→5) and the total.",
        "## MNIST classification, five members",
        markdown_table(["Method","LR","Error (%)","NLL","Brier / class"],performance),
        "## Predictive entropy and OOD detection, five members",
        markdown_table(["Method","LR","ID mean H","OOD mean H","OOD–ID gap","AUROC","AUPR-Out","FPR95"],uncertainty_rows),
        "Entries are means ± sample SD over outer seeds. The entropy gap is the OOD mean minus the ID mean; "
        "the mode localizes a density peak. AUROC measures the ranking of individual letters above digits by entropy. "
        "NotMNIST is positive; lower FPR95, classification error, NLL and Brier are favorable. Higher AUROC and AUPR-Out are favorable.",
        "Mean within-seed changes when raising the rate, M=5:",
        markdown_table(["Method","Error (pp)","NLL","Brier / class","OOD mean H (nats)","Entropy AUROC"],changes),
        "Paired changes across ensemble sizes. "+" ".join(changes_by_size),
        f"At M=5 the rate-induced change in the AT advantage (AT minus standard) was {det_effect.entropy_auroc_mean:+.5f} AUROC "
        f"(paired SD {det_effect.entropy_auroc_std:.5f}) and {dataset_effect.entropy_mean_mean:+.5f} nats for mean OOD entropy "
        f"(paired SD {dataset_effect.entropy_mean_std:.5f}). "
        +"Across seeds 42, 123, 2026, the M=5 AUROC changes were "+
        "; ".join(LABEL[m]+" "+", ".join(f"{v:+.5f}" for v in paired[(paired.method==m)&(paired.M==5)].sort_values("seed").entropy_auroc) for m in METHODS)+".",
        "## Interpretation and limitations",
        conclusion+" The baseline contrast alone changes sign across histogram and KDE specifications. "
        "The tables identify how much of the observation depends on the estimator, including the boundary treatment near zero. "
        "Three outer seeds describe repeatability with the fixed images. They provide limited evidence for generalization to other seeds or OOD populations. "
        "The scalar epsilon, chosen epoch budget, software stack, maximum ensemble size and NotMNIST archive also limit attribution of differences from the paper. "
        "No test or OOD score was used for training or tuning.",
        "See phase_a.md for estimator details. Figures A–G, raw per-example arrays, timing, per-seed results, differences and interactions accompany this report."]
    (OUT/"summary.md").write_text("\n\n".join(lines)+"\n")
    bounds=read("inference_timing")
    (OUT/"runtime.json").write_text(json.dumps(dict(environment=json.loads((OUT/"config.json").read_text())["ensemble"]["environment"],
        training_epoch_seconds=float(measured.training_seconds.sum()),ood_inference_pass_seconds=float(bounds.seconds.sum()),
        training_process=json.loads((OUT/"train_runtime.json").read_text()),
        evaluation_process=json.loads((OUT/"evaluate_runtime.json").read_text()),
        classification_timing="Cumulative prediction passes in classification_per_seed.csv; prefixes overlap."),indent=2))


if __name__=="__main__":
    summary()

