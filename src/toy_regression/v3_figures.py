"""Coverage, optimization-budget and common-axis Figure 1 figures."""
from pathlib import Path
import shutil

import numpy as np

from .evaluate import LEVELS
from .models import CONDITIONS
from .plotting import figure_row, plt, save_figure, seed_figures
from .v2_baseline import SEEDS
from .v3_analysis import REFERENCE_ARMS
from .verify import verify_figures

COLORS = dict(zip(CONDITIONS, ("#464a56", "#1965a3", "#c66d17", "#187b64")))
INTERVAL = dict(zip(CONDITIONS, ("proxy_gaussian", "gaussian", "gaussian", "exact_mixture")))


def seed_plots(seed_dir, config, metrics, intervals):
    seed_figures(seed_dir, config, metrics)
    folder = seed_dir / "figures"
    if any(m["condition"] == "nll_ensemble_5" for m in metrics):
        for ext in ("png", "pdf"):
            shutil.copyfile(folder / f"uncertainty_decomposition.{ext}", folder / f"aleatoric_epistemic.{ext}")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for ax, (condition, title) in zip(axes.flat, CONDITIONS.items()):
        for path in sorted((seed_dir / condition / "histories").glob("member_*.csv")):
            h = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True,
                                           usecols=("global_optimizer_step", "total_loss")))
            ax.plot(h["global_optimizer_step"], h["total_loss"], lw=.75, label=path.stem)
        ax.set(title=title, xlabel="Adam updates", ylabel="Training loss", yscale="symlog")
        if ax.lines:
            ax.legend(fontsize=7)
    save_figure(fig, folder, "loss_vs_optimizer_steps")
    if not intervals:
        return
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(10, 3.8), layout="constrained")
    for ax, (region, title) in zip(axes, (("in", "In-domain"), ("ood_left", "Left OOD"), ("ood_right", "Right OOD"))):
        ax.plot([50, 95], [50, 95], "--", color="0.6", lw=.8)
        for condition, name in CONDITIONS.items():
            r = [row for row in intervals if row["condition"] == condition and row["region"] == region
                 and row["interval"] == INTERVAL[condition]]
            if r:
                ax.plot([row["level"] for row in r], [100*row["coverage"] for row in r], "o-",
                        label=name + (" proxy" if condition == "mse_ensemble_5" else ""), color=COLORS[condition])
        ax.set(title=title, xlabel="Nominal coverage (%)", ylim=(0, 103))
    axes[0].set_ylabel("Empirical coverage (%)")
    axes[0].legend(fontsize=7)
    save_figure(fig, folder, "coverage_by_region")


def axis_comparison(out, descriptions, rows, seed, zoom=False):
    labels = list(descriptions) if not zoom else ["V1", "V2-A", "A", "C", "E", "F", "K", "L"]
    fig, axes = plt.subplots(len(labels), 4, figsize=(13, 2.05*len(labels)), sharey=True, squeeze=False)
    for label, aa in zip(labels, axes):
        desc = descriptions[label]
        available = {r["condition"] for r in rows if r["label"] == label and r["seed"] == seed
                     and r["status"] == "completed"}
        figure_row(aa, desc["path"] / f"seed_{seed}", desc["config"], available)
        aa[0].set_ylabel(label + (" (mixed)" if desc["exploratory"] else "") + " · y")
        for ax in aa:
            ax.set_xlabel("")
    for ax in axes[-1]:
        ax.set_xlabel("x")
    if zoom:
        axes[0,0].set_ylim(-240, 240)
    offset = .42 / (2.05*len(labels))
    fig.tight_layout(rect=(0, offset, 1, 1-offset))
    title = "zoom y=±240; tails outside axes are clipped" if zoom else "common unclipped axes"
    fig.suptitle(f"Toy Figure 1 comparison · seed {seed} · {title}", fontsize=13)
    handles, legend = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="lower center", frameon=False, ncol=4, fontsize=8)
    name = f"figure1_comparison_by_seed_{seed}" + ("_zoom" if zoom else "")
    save_figure(fig, out, name)


def comparison_plots(out, descriptions, summary, source_rows, params):
    lookup = {(row["label"], row["condition"], row["metric"]): row for row in summary}
    labels = list(descriptions)
    params_by_label = {row["label"]: row for row in params}

    def get(arm, condition, key):
        return lookup.get((arm, condition, key), {}).get("mean")

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.3), sharey=True, layout="constrained")
    for region, ax_row in zip(("in", "ood"), axes):
        for ax, (condition, title) in zip(ax_row, CONDITIONS.items()):
            ax.axhline(95, ls=":", lw=.8, color="0.5")
            method = INTERVAL[condition]
            for arm in labels:
                name = "N*" if arm == "N" else arm
                x = [get(arm, condition, f"{method}_width{level}_{region}") for level in LEVELS]
                y = [get(arm, condition, f"{method}_coverage{level}_{region}") for level in LEVELS]
                if any(v is None for v in [*x, *y]):
                    continue
                color = "#999999" if arm in REFERENCE_ARMS else COLORS[condition]
                ax.plot(x, 100*np.asarray(y), alpha=.18, color=color, lw=.9)
                ax.scatter(x[-1], 100*y[-1], s=8, color=color)
                ax.annotate(name, (x[-1], 100*y[-1]), xytext=(2, 2), textcoords="offset points", fontsize=6)
            ax.set(title=f"{title} · {region}", xlabel="Mean interval width", ylim=(-3, 111))
    fig.suptitle("Central 50, 80, 90 and 95% intervals · labels at 95% · N* mixed LR")
    axes[0,0].set_ylabel("Empirical coverage (%)")
    axes[1,0].set_ylabel("Empirical coverage (%)")
    save_figure(fig, out, "coverage_vs_width")

    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), sharex=True, layout="constrained")
    for j, (condition, title) in enumerate(CONDITIONS.items()):
        for ax, metric, name, scale in ((axes[0,j], "rmse_noisy_ood", "OOD RMSE", 1),
                                         (axes[1,j], "predictive_nll_ood", "OOD NLL", 1)):
            for arm in labels:
                value = get(arm, condition, metric)
                if value is None:
                    continue
                x = params_by_label[arm]["steps_per_model"]
                ax.scatter(x, value*scale, s=12, color=COLORS[condition],
                           marker="x" if arm in REFERENCE_ARMS else "o")
                ax.annotate(arm, (x, value*scale), xytext=(2, 2), textcoords="offset points", fontsize=6)
            ax.set(title=f"{title} · {name}", xscale="log")
            if metric == "predictive_nll_ood":
                ax.set(yscale="symlog", xlabel="Adam updates / model")
    save_figure(fig, out, "optimizer_steps_vs_metrics")

    groups = {
        "epoch_effect": (("I", "H", "A", "M", "K", "V2-A"), "B5 · epochs 200, 300, 500, 600, 2500, 3000"),
        "batch_effect": (("C", "A", "J"), "500 epochs · batch 1, 5, 20"),
        "weight_decay_effect": (("D", "F", "V2-A", "L"), "Weight decay pairs · D/F and V2-A/L"),
    }
    for filename, (order, title) in groups.items():
        fig, axes = plt.subplots(3, 4, figsize=(14, 8), layout="constrained")
        for col, (condition, method) in enumerate(CONDITIONS.items()):
            for idx, (metric, name) in enumerate((("rmse_noisy", "RMSE"), ("predictive_nll", "NLL"),
                                                   ("coverage95", "95% coverage (%)"))):
                ax = axes[idx,col]
                for region, color, offset in (("in", "#27669b", -.10), ("ood", "#b75820", .10)):
                    for i, arm in enumerate(order):
                        s = lookup[arm, condition, f"{metric}_{region}"]
                        scale = 100 if metric == "coverage95" else 1
                        if s["mean"] is not None:
                            ax.errorbar(i+offset, scale*s["mean"], yerr=scale*(s["sample_sd"] or 0), color=color,
                                        fmt="o", capsize=3, label=region if i == 0 else "")
                ax.set(title=f"{method} · {name}", xticks=range(len(order)), xticklabels=order)
                if metric == "predictive_nll":
                    ax.set_yscale("symlog")
                if metric == "coverage95":
                    ax.axhline(95, color=".6", ls=":", lw=.8)
        axes[0,0].legend(fontsize=8)
        fig.suptitle(title + " · mean ± sample SD")
        save_figure(fig, out, filename)

    order = ("I", "H", "A", "M", "K", "V2-A")
    palette = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.8), layout="constrained")
    for col, (condition, method) in enumerate(CONDITIONS.items()):
        for i, label in enumerate(order):
            desc = descriptions[label]
            histories = []
            for seed in SEEDS:
                for history in sorted((desc["path"] / f"seed_{seed}" / condition / "histories").glob("*.csv")):
                    h = np.atleast_1d(np.genfromtxt(history, delimiter=",", names=True, usecols=("epoch", "total_loss")))
                    if len(h) == desc["config"]["max_epochs"]:
                        histories.append(h["total_loss"])
            if not histories:
                continue
            epochs = np.arange(1, 1+len(histories[0]))
            steps = epochs * params_by_label[label]["steps_per_epoch"]
            for ax, x in zip(axes[:,col], (epochs, steps)):
                ax.plot(x, np.mean(histories, axis=0), color=palette[i], alpha=.72, lw=.8, label=label)
        for ax, label in zip(axes[:,col], ("Epoch", "Adam updates")):
            ax.set(title=method, xlabel=label, ylabel="Mean training loss", yscale="symlog")
    axes[0,0].legend(ncol=2, fontsize=7)
    save_figure(fig, out, "epoch_training_curves")

    for seed in SEEDS:
        axis_comparison(out, descriptions, source_rows, seed)
        axis_comparison(out, descriptions, source_rows, seed, zoom=True)
    verify_figures(out, (*groups, "optimizer_steps_vs_metrics", "coverage_vs_width", "epoch_training_curves",
                         *(f"figure1_comparison_by_seed_{seed}{suffix}" for seed in SEEDS for suffix in ("", "_zoom"))))
