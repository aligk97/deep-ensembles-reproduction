"""Plot measured Figure 2(a) means and sample standard deviations."""
from matplotlib.figure import Figure

STYLES = {"ensemble": ("Ensemble", "#c43235", "o"), "random": ("Ensemble + R", "#707070", "s"),
          "fgsm": ("Ensemble + AT", "#2166ac", "^"), "mc_dropout": ("MC Dropout", "#17824c", "D")}
PANELS = {"classification_error": "Classification error (%)", "nll": "Negative log-likelihood",
          "brier_score": "Brier score (class-normalized)"}


def draw(ax, rows, metric):
    for method, (label, color, marker) in STYLES.items():
        data = sorted((r for r in rows if r["method"] == method), key=lambda r: r["ensemble_size"])
        ax.errorbar([r["ensemble_size"] for r in data], [r[metric+"_mean"] for r in data],
                    yerr=[r[metric+"_std"] for r in data], label=label, color=color, marker=marker,
                    linewidth=1.6, markersize=5, capsize=3)
    ax.set(xlabel="Ensemble members / MC passes", ylabel=PANELS[metric], xticks=[1, 3, 5], xlim=(0.7, 5.3))
    ax.grid(axis="y", linewidth=0.5, alpha=0.3)


def plot_results(rows, directory):
    directory.mkdir(parents=True, exist_ok=True)
    combined = Figure(figsize=(12.5, 4.1), constrained_layout=True)
    axes = combined.subplots(1, 3)
    for ax, metric in zip(axes, PANELS, strict=True):
        draw(ax, rows, metric)
        individual = Figure(figsize=(5.1, 3.8), constrained_layout=True)
        panel = individual.subplots()
        draw(panel, rows, metric)
        panel.legend(frameon=False, fontsize=8)
        for ext in ("png", "pdf"):
            individual.savefig(directory / f"{metric}.{ext}", dpi=300)
    axes[0].legend(frameon=False, fontsize=8)
    combined.suptitle("MNIST classification · mean ± sample SD across three seeds", fontsize=13)
    for ext in ("png", "pdf"):
        combined.savefig(directory / f"figure2a.{ext}", dpi=300)


def write_summary(rows, aggregate, directory):
    """Report paired seed evidence at fixed M. All differences use measured clean test predictions."""
    from itertools import product
    from statistics import mean

    avg = {(r["method"], r["ensemble_size"]): r for r in aggregate}
    by_seed = {(r["method"], r["ensemble_size"], r["experiment_seed"]): r for r in rows}
    seeds = (42, 123, 2026)
    sizes = (1, 3, 5)
    if set(by_seed) != set(product(STYLES, sizes, seeds)):
        raise ValueError("Expected four methods, three sizes and three paired seeds")
    lines = [
        "# MNIST classification · Figure 2(a)", "",
        "All four methods used the official 60,000 training images and the same clean 10,000 test images. "
        "The validation-based OAT study fixed the settings before these comparisons. "
        "Each point summarizes the three outer seeds 42, 123 and 2026. Intervals are sample standard deviations.",
        "", "## Clean test results", "",
        "| Method | M | Accuracy (%) | Error (%) | NLL | Brier (/10) | Train (s) | Predict (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method, size in product(STYLES, sizes):
        r = avg[method, size]
        values = []
        for key, scale, digits in (("accuracy",100,2), ("classification_error",1,2), ("nll",1,5),
                                   ("brier_score",1,6), ("training_seconds",1,1), ("inference_seconds",1,3)):
            values.append(f"{scale*r[key+'_mean']:.{digits}f} ± {scale*r[key+'_std']:.{digits}f}")
        lines.append("| " + " | ".join([STYLES[method][0],str(size),*values]) + " |")
    lines += ["", "## Effect of increasing the prediction count", "",
              "Each cell counts seeds with a strictly lower score for the larger prefix. "
              "A score of 3/3 means improvement for every paired seed.", "",
              "| Method | Prefixes | Lower error | Lower NLL | Lower Brier |", "|---|---|---:|---:|---:|"]
    for m in STYLES:
        for first,last in ((1,3),(3,5),(1,5)):
            wins = [sum(by_seed[m,last,s][k] < by_seed[m,first,s][k] for s in seeds) for k in PANELS]
            lines.append(f"| {STYLES[m][0]} | {first} → {last} | " + " | ".join(f"{w}/3" for w in wins) + " |")
    lines += ["", "## Paired method comparisons", "",
              "Each cell gives the first method minus the second in the three-seed mean, "
              "followed by the number of seeds where the first method scored lower. "
              "Error differences are percentage points. NLL and Brier differences are absolute.", "",
              "| First versus second | M | Error Δ (wins) | NLL Δ (wins) | Brier Δ (wins) |",
              "|---|---:|---:|---:|---:|"]
    for a,b in (("fgsm","ensemble"),("random","ensemble"),("fgsm","random"),
                ("ensemble","mc_dropout"),("fgsm","mc_dropout"),("random","mc_dropout")):
        for m in sizes:
            cells = []
            for metric in PANELS:
                diffs = [by_seed[a,m,s][metric]-by_seed[b,m,s][metric] for s in seeds]
                cells.append(f"{mean(diffs):+.6f} ({sum(d<0 for d in diffs)}/3)")
            lines.append(f"| {STYLES[a][0]} vs {STYLES[b][0]} | {m} | " + " | ".join(cells) + " |")
    best = min(STYLES, key=lambda m: avg[m,5]["nll_mean"])
    decreases = sum(all(by_seed[m,1,s][k] > by_seed[m,3,s][k] > by_seed[m,5,s][k]
                        for k in PANELS) for m,s in product(STYLES,seeds))
    at_wins = sum(all(by_seed["fgsm",m,s][k] < by_seed[other,m,s][k] for k in PANELS)
                  for m,s,other in product(sizes,seeds,("ensemble","random")))
    standard = avg["ensemble",5]
    at = avg["fgsm",5]
    random = avg["random",5]
    mc = avg["mc_dropout",5]
    mc_single_wins = sum(by_seed["ensemble",1,s]["nll"] < by_seed["mc_dropout",1,s]["nll"] for s in seeds)
    lines += ["", "## Measured findings", "",
              f"In {decreases}/12 method–seed combinations, every error metric decreased successively at "
              f"M=1, 3 and 5. {STYLES[best][0]} achieved the lowest five-prediction mean NLL "
              f"({avg[best,5]['nll_mean']:.5f}). FGSM improved all three scores in {at_wins}/18 paired "
              "comparisons against the standard and random ensembles across seeds and sizes.",
              "",
              f"At M=5, FGSM changed error by {at['classification_error_mean']-standard['classification_error_mean']:+.3f} "
              f"percentage points and NLL by {100*(at['nll_mean']/standard['nll_mean']-1):+.1f}% relative to standard. "
              f"The corresponding relative NLL change for random signs was {100*(random['nll_mean']/standard['nll_mean']-1):+.1f}%. "
              f"A five-member FGSM ensemble used {at['training_seconds_mean']/standard['training_seconds_mean']:.2f}× "
              "the cumulative training time of standard. MC Dropout required one model per seed, using "
              f"{mc['training_seconds_mean']/standard['training_seconds_mean']:.2f}× its training time.",
              "",
              f"At M=1 the standard model had lower NLL than MC Dropout for {mc_single_wins}/3 seeds. "
              f"The mean NLL differences (standard minus dropout) were "
              f"{avg['ensemble',1]['nll_mean']-avg['mc_dropout',1]['nll_mean']:+.5f} at M=1 and "
              f"{standard['nll_mean']-mc['nll_mean']:+.5f} at M=5. Seed-level reversals matter when "
              "interpreting small differences between those methods.",
              "", "## Protocol and interpretation", "",
              "The original Figure 2(a) reports gains from larger ensembles and adversarial training, "
              "compares gradient-directed versus random signs, and reports an advantage over MC Dropout. "
              "The paired tables show exactly where those directional findings held in this run. "
              "The limited number of seeds and the shared finite test set constrain statistical conclusions. "
              "[Lakshminarayanan et al., Algorithm 1 and §3.4](https://arxiv.org/pdf/1612.01474)",
              "",
              "The model is 784 → 200 → 200 → 200 → 10 with Linear → BatchNorm → ReLU hidden blocks. "
              "The optimizer is Adam with fixed LR 0.001, betas (0.9, 0.999), epsilon 1e-8 and zero weight decay. "
              "Each model trained for 20 epochs with batch size 100. The paper gives a general LR of 0.1 "
              "and no MNIST-specific epoch count. Our range ends at five members or passes. Figure 2(a) extends to 15.",
              "",
              "In the earlier local OAT analysis, three-seed M=5 validation NLL was 0.04448 at LR 0.001 "
              "and 0.06356 at LR 0.1. Batch 64 reduced validation NLL to 0.04397 while increasing mean training "
              "time from 251 to 379 seconds. Among the four durations, 20 epochs had the lowest mean validation "
              "error and NLL. Weight decay 1e-5 and 1e-4 both increased mean NLL relative to zero. "
              "[Validation measurements](../metrics/mnist/phase3_oat/678c8f4612b74a8f7b4f49ce/reports/combined/mean_std.csv)",
              "",
              "Both perturbation methods sum clean and perturbed cross-entropies and update BatchNorm once "
              "per forward on each batch. We use a scalar epsilon of 0.01 from the global [0,1] input range "
              "and clip both variants to that range. The paper describes feature-wise training-data ranges. "
              "FGSM differentiates the clean loss w.r.t. the input and detaches the perturbation. "
              "Random training samples an independent sign per pixel. Each perturbed method therefore processes "
              "two versions of every image per update. FGSM also computes an input gradient.",
              "",
              "MC Dropout trains one model per seed with p=0.1 after each hidden ReLU. At test time, "
              "only Dropout is active and BatchNorm statistics are frozen. Its five stochastic passes form "
              "nested prefixes, using inference seed outer_seed + 2000000000. The ensemble members have "
              "independent initialization and shuffle streams and see all training images. We average class "
              "probabilities in log space. NLL uses the true-class mixture probability. Brier is normalized by ten classes.",
              "",
              "Training times sum the measured epoch durations of models required for each prefix, including "
              "previous compatible epochs for the standard method. Inference times cover sequential prediction "
              "passes including data loading, model forward and transfer of log probabilities. They exclude checkpoint "
              "I/O and final score aggregation. Single-run inference timings are sensitive to hardware load. "
              "MC reuses one training cost at every M.",
              "", "## Reproduction and artifacts", "",
              "From the repository root on the M3 Pro:", "",
              "`python3 -u -m src.mnist.run_figure2a --device mps --results-dir results/mac_m3_pro`",
              "", "Repeat the command to resume. Use `--evaluate-only` to score compatible final checkpoints. "
              "In a clean Colab or Kaggle GPU checkout with matching torch/torchvision, run "
              "`python -m src.mnist.run_figure2a --device cuda --download`. This trains fresh CUDA models "
              "when compatible CUDA checkpoints are absent. GPU runtime differences can change results.",
              "", "[Per-seed metrics](per_seed.csv) · [Aggregates](mean_std.csv) · "
              "[Configuration](config.json) · [Figure 2(a)](figures/figure2a.pdf) · "
              "[Histories](histories/) · [Model checkpoints](checkpoints/)"]
    (directory / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
