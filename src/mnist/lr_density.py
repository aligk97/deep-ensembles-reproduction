"""Entropy density estimators and modal contrasts for the learning-rate experiment."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[2] / "results/mac_m3_pro"
OLD = ROOT / "mnist_notmnist_figure3a"
FINAL = ROOT / "mnist_final_figure2a"
OUT = ROOT / "mnist_ood_lr_sensitivity"
LIMIT = np.log(10)
GRID = np.linspace(0, LIMIT, 2049)
DX = GRID[1]
SIZES = (1, 3, 5)
SEEDS = (42, 123, 2026)
METHODS = ("ensemble", "fgsm")
ALL_METHODS = (*METHODS, "random", "mc_dropout")
DATASETS = ("MNIST", "NotMNIST")
LABEL = dict(ensemble="Standard", fgsm="Ensemble + AT", random="Random perturbation", mc_dropout="MC dropout")
RULES = {"Scott": 1., "Silverman": (4/3)**.2, "Scott x0.5": .5, "Scott x2": 2.}


def savefig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "figures" / f"{name}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def densities(h):
    if not np.isfinite(h).all() or h.min() < 0 or h.max() > LIMIT:
        raise ValueError("Entropy outside its support")
    for bins in (24, 48, 96, 128):
        edges = np.linspace(0, LIMIT, bins+1)
        d, _ = np.histogram(h, bins=edges, density=True)
        yield f"hist{bins}", edges[:-1]+np.diff(edges)/2, d, np.nan
    # Linear mass assignment to grid nodes, even extension about both endpoints.
    # Endpoints have two coincident reflected masses. mirror mode is whole-sample symmetric.
    loc = h/DX
    left = np.minimum(loc.astype(int), len(GRID)-2)
    frac = loc-left
    mass = (np.bincount(left, weights=1-frac, minlength=len(GRID)) +
            np.bincount(left+1, weights=frac, minlength=len(GRID))) / (len(h)*DX)
    reflected = mass.copy()
    reflected[[0,-1]] *= 2
    for rule, scale in RULES.items():
        bw = max(DX, scale * h.std(ddof=1) * len(h)**(-.2))
        for name, v, mode in (("reflected", reflected, "mirror"), ("uncorrected", mass, "constant")):
            d = gaussian_filter1d(v, bw/DX, mode=mode, truncate=6.)
            if name == "reflected":
                np.testing.assert_allclose(np.trapezoid(d, GRID), 1., atol=1e-9)
            yield f"{name} {rule}", GRID, d, bw


def modal(setting, x, d):
    i = d.argmax()
    hist = setting.startswith("hist")
    width = LIMIT/int(setting[4:]) if hist else 0.
    return dict(mode=x[i]-width/2 if hist else x[i], center=x[i], lower=x[i]-width/2 if hist else np.nan,
                upper=x[i]+width/2 if hist else np.nan, max_density=d[i])


def descriptives(h):
    return dict(entropy_mean=h.mean(), entropy_median=np.median(h), fraction_below_0_1=(h<.1).mean())


def analyze(rate, scores, methods):
    per, avg, curves = [], [], {}
    for method in methods:
        for dataset in DATASETS:
            arrays = []
            for seed in SEEDS:
                with np.load(scores / f"{method}_{seed}_{dataset}.npz") as f:
                    arrays.append(f["entropy"])
            for i, m in enumerate(SIZES):
                common = dict(lr=rate, method=method, dataset=dataset, M=m)
                groups = {}
                for seed, arr in zip(SEEDS, arrays, strict=True):
                    h = arr[i]
                    desc = descriptives(h)
                    for setting, x, d, bw in densities(h):
                        per.append(dict(**common, seed=seed, setting=setting, bandwidth=bw, **modal(setting,x,d), **desc))
                        groups.setdefault(setting, []).append((x,d))
                desc = descriptives(np.concatenate([a[i] for a in arrays]))
                for setting, parts in groups.items():
                    x = parts[0][0]
                    d = np.mean([p[1] for p in parts],axis=0)
                    avg.append(dict(**common, setting=setting, **modal(setting,x,d), **desc))
                    curves[method,dataset,m,setting] = (x,d)
    return pd.DataFrame(per), pd.DataFrame(avg), curves


def shifts(frame):
    ix = [c for c in ("lr","dataset","setting","seed","method") if c in frame]
    wide = frame[frame.method.isin(METHODS)].pivot(index=ix, columns="M", values="mode")
    s = pd.DataFrame(dict(mode1=wide[1],mode3=wide[3],mode5=wide[5],shift13=wide[3]-wide[1],
                          shift35=wide[5]-wide[3],shift15=wide[5]-wide[1]))
    delta = s.xs("fgsm",level="method") - s.xs("ensemble",level="method")
    return s.reset_index(), delta.reset_index()


def write_density(per, avg, prefix):
    per.to_csv(OUT/f"{prefix}_modes_per_seed.csv",index=False)
    avg.to_csv(OUT/f"{prefix}_modes_average_density.csv",index=False)
    keys = ["lr","method","dataset","M","setting"]
    per.groupby(keys)["mode"].agg(["mean","std"]).to_csv(OUT/f"{prefix}_seed_mode_mean_std.csv")
    for level, frame in (("per_seed",per),("average_density",avg)):
        s, relative = shifts(frame)
        s.to_csv(OUT/f"{prefix}_shifts_{level}.csv",index=False)
        relative.to_csv(OUT/f"{prefix}_relative_shifts_{level}.csv",index=False)


def sensitivity_figs(curves):
    for kind, settings in (("A_hist", [f"hist{n}" for n in (24,48,96,128)]),
                           ("B_KDE_reflected", ["reflected "+r for r in RULES]),
                           ("B_KDE_uncorrected", ["uncorrected "+r for r in RULES])):
        for dataset in DATASETS:
            fig, axes = plt.subplots(4,4,sharex=True,sharey="row",figsize=(13,9),layout="constrained")
            for axrow, method in zip(axes, ALL_METHODS):
                for ax, setting in zip(axrow, settings):
                    for m in SIZES:
                        x,d=curves[method,dataset,m,setting]
                        if kind=="A_hist":
                            ax.stairs(d,np.linspace(0,LIMIT,len(d)+1),label=f"M={m}")
                        else:
                            ax.plot(x,d,label=f"M={m}")
                    ax.set_xlim(0,LIMIT)
                    if method==ALL_METHODS[0]: ax.set_title(setting)
                    if setting==settings[0]: ax.set_ylabel(LABEL[method]+"\ndensity")
            axes[0,-1].legend()
            fig.supxlabel("Predictive entropy (nats)")
            fig.suptitle(f"{dataset} · mean seed density · LR 0.001")
            savefig(fig,kind+"_"+dataset)


def phase_a():
    per,avg,curves = analyze(.001, OLD/"scores", ALL_METHODS)
    old = pd.read_csv(OLD/"histograms.csv")
    for (method,dataset,m), group in old.groupby(["method","dataset","M"]):
        d = group.groupby("left").density.mean()
        np.testing.assert_allclose(curves[method,dataset,m,"hist48"][1], d, atol=1e-12)
    for method, target in zip(METHODS, [[.196777,.686864,.802616],[.404036,.742061,.820969]]):
        vals=avg.query("method==@method and dataset=='NotMNIST' and setting=='hist48'").sort_values("M")
        np.testing.assert_allclose(vals.entropy_mean,target,atol=5.1e-7)
    write_density(per,avg,"phase_a")
    sensitivity_figs(curves)
    _, delta=shifts(avg)
    rows = delta[delta.dataset=="NotMNIST"][["setting","shift13","shift35","shift15"]]
    positive = rows[rows.shift15>1e-9].setting.tolist()
    (OUT/"phase_a.md").write_text("# Baseline density sensitivity\n\nEqual-weight average of the three seed densities. "
        "Positive contrasts indicate faster AT modal movement. The primary 48-bin histogram uses the lower edge. "
        "KDE uses 2049 nodes on [0, ln(10)], linear mass assignment and Gaussian convolution with a six-sigma cutoff. "
        "Reflection mirrors both boundaries. Uncorrected estimates are displayed on support with their original normalization. "
        "Bandwidth uses each seed’s sample standard deviation and a one-grid-step floor for degeneracy. "
        "Histogram ties and grid ties select the leftmost maximum. Aggregate medians pool equal-sized samples.\n\n"
        +rows.to_string(index=False)+"\n\nSettings yielding faster AT movement on NotMNIST: "+(", ".join(positive) or "none")
        +". Zero means equal displacement under that estimator. Per-seed shifts and the mode of the average density are tabulated separately.\n")


if __name__ == "__main__":
    phase_a()

