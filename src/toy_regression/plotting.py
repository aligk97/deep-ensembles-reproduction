"""Figure 1 recreation and diagnostics from persisted experiment arrays."""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .evaluate import LEVELS
from .models import CONDITIONS

CAPTION = (
    "Yeniden üretilen Figure 1. Mavi çizgi y=x³, kırmızı noktalar 20 gürültülü eğitim "
    "gözlemi, koyu gri çizgi tahmin ortalaması, açık gri bant ortalama ±3 tahmin standart "
    "sapmasıdır. MSE paneli üye ayrışmasını, NLL ensemble paneli karışımın momentlerini "
    "kullanır. Her satırda ortak y ekseni kullanılmıştır."
)


def save_figure(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def figure_row(axes, seed_dir, config, available=None):
    with np.load(seed_dir / "data/train.npz") as train:
        x_train, y_train = train["x"].ravel(), train["y_noisy"].ravel()
    for axis, (condition, title) in zip(axes, CONDITIONS.items()):
        prediction_file = seed_dir / condition / "predictions_grid.npz"
        if available is not None and condition not in available:
            axis.set(title=title, xlabel="x", xlim=(config["plot_min"], config["plot_max"]))
            axis.text(0.5, 0.5, "Condition failed", transform=axis.transAxes, ha="center")
            continue
        with np.load(prediction_file) as saved:
            x, truth, mean, std = [saved[key].ravel() for key in ("x", "y_true", "mean", "std")]
        width = config["plot_sigma_multiplier"] * std
        axis.fill_between(x, mean - width, mean + width, color="0.8",
                          label=f"±{config['plot_sigma_multiplier']:g}σ predictive band")
        axis.plot(x, mean, color="0.28", label="Predictive mean")
        axis.plot(x, truth, color="#1763b2", label="Ground truth")
        axis.scatter(x_train, y_train, s=14, color="#c83232", zorder=5, label="Training data")
        for bound in (config["train_x_min"], config["train_x_max"]):
            axis.axvline(bound, color="0.85", ls=":", lw=0.8)
        axis.set(title=title, xlabel="x", xlim=(config["plot_min"], config["plot_max"]))
    axes[0].set_ylabel(f"y · seed {seed_dir.name.removeprefix('seed_')}")


def figure_comparison(seed_dirs, config, folder, name, available=None):
    fig, axes = plt.subplots(len(seed_dirs), 4, sharey="row", squeeze=False,
                             figsize=(13, 3.4 * len(seed_dirs)))
    for row, seed_dir in zip(axes, seed_dirs):
        figure_row(row, seed_dir, config, available)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.14 / len(seed_dirs), 1, 1))
    save_figure(fig, folder, name)


def seed_figures(seed_dir, config, metrics):
    folder = seed_dir / "figures"
    available = {row["condition"] for row in metrics}
    figure_comparison([seed_dir], config, folder, "figure1_four_panels", available)

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for axis, (condition, title) in zip(axes.flat, CONDITIONS.items()):
        for file in sorted((seed_dir / condition / "histories").glob("member_*.csv")):
            h = np.genfromtxt(file, names=True, delimiter=",", usecols=(0, 1, 2, 3))
            h = np.atleast_1d(h)
            axis.plot(h["epoch"], h["total_loss"], label=file.stem.replace("_", " "), lw=0.9)
            if condition == "nll_single_at":
                axis.plot(h["epoch"], h["clean_loss"], label="clean NLL", alpha=0.7)
                axis.plot(h["epoch"], h["adversarial_loss"], label="adversarial NLL", alpha=0.7)
        axis.set(xlabel="Epoch", ylabel="Training loss (symlog)", title=title, yscale="symlog")
        axis.legend(fontsize=7)
    save_figure(fig, folder, "loss_curves")

    if "nll_ensemble_5" in available:
        fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
        with np.load(seed_dir / "nll_ensemble_5/predictions_grid.npz") as p:
            for key, title in (("total_variance", "Total"), ("aleatoric", "Aleatoric"), ("epistemic", "Epistemic")):
                axis.plot(p["x"], p[key], label=title)
        for bound in (config["train_x_min"], config["train_x_max"]):
            axis.axvline(bound, color="0.5", lw=1, ls=":")
        axis.set(xlabel="x", ylabel="Predictive variance", title="NLL ensemble variance decomposition")
        axis.legend()
        save_figure(fig, folder, "uncertainty_decomposition")

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 4), layout="constrained")
    for axis, region in zip(axes, ("in", "ood")):
        axis.plot([0, 100], [0, 100], ls="--", color="0.6")
        for row in metrics:
            name = CONDITIONS[row["condition"]]
            if row["condition"] == "mse_ensemble_5":
                name += " proxy"
            axis.plot(LEVELS, [100 * row[f"coverage{n}_{region}"] for n in LEVELS], "o-", label=name)
        axis.set(xlabel="Nominal central coverage (%)", title="In-domain" if region == "in" else "OOD",
                 xlim=(45, 100), ylim=(0, 102))
    axes[0].set_ylabel("Empirical coverage (%)")
    axes[0].legend(fontsize=8)
    save_figure(fig, folder, "coverage_comparison")

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 4), layout="constrained")
    for axis, condition in zip(axes, ("mse_ensemble_5", "nll_ensemble_5")):
        path = seed_dir / condition / "predictions_grid.npz"
        if condition not in available:
            axis.set(title=CONDITIONS[condition], xlabel="x")
            axis.text(0.5, 0.5, "Condition failed", transform=axis.transAxes, ha="center")
            continue
        with np.load(path) as p:
            for member, mean in enumerate(p["member_means"]):
                axis.plot(p["x"], mean, label=f"Member {member}", lw=1, alpha=0.85)
        axis.set(xlabel="x", title=CONDITIONS[condition])
        axis.legend(fontsize=8)
    axes[0].set_ylabel("Member predictive mean")
    save_figure(fig, folder, "predictions_by_member")


def metrics_comparison(folder, rows):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    specs = [("rmse_noisy", "Noisy test RMSE", list(CONDITIONS)),
             ("coverage95", "95% predictive coverage", list(CONDITIONS)),
             ("predictive_nll", "Gaussian / mixture NLL", list(CONDITIONS)[1:]),
             ("predictive_nll", "MSE Gaussian-proxy NLL", ["mse_ensemble_5"])]
    lookup = {(row["condition"], row["metric"]): row for row in rows}
    for axis, (key, title, conditions) in zip(axes.flat, specs):
        x = np.arange(len(conditions))
        for region, offset, label in (("in", -0.16, "In-domain"), ("ood", 0.16, "OOD")):
            stats = [lookup[c, f"{key}_{region}"] for c in conditions]
            axis.bar(x + offset, [s["mean"] for s in stats], width=0.3,
                     yerr=[s["sample_std"] or 0 for s in stats], capsize=3, label=label)
        labels = [CONDITIONS[c] + (" proxy" if key == "coverage95" and c == "mse_ensemble_5" else "")
                  for c in conditions]
        axis.set(xticks=x, xticklabels=labels, title=title)
        axis.tick_params(axis="x", labelsize=8)
        if key == "coverage95":
            axis.axhline(0.95, color="0.35", ls=":", lw=1)
        axis.legend(fontsize=8)
    save_figure(fig, folder, "metrics_comparison")
