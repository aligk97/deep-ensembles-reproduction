"""Diagnostics over persisted predictions, shared by historical and V3 arms."""
from statistics import NormalDist

import numpy as np
import torch

from .evaluate import LEVELS, mixture_quantile
from .verify import load_npz, require


def coverage_width(y, lo, hi, selection):
    inside = ((y >= lo) & (y <= hi))[selection]
    return float(inside.mean()), float((hi - lo)[selection].mean())


def interval_diagnostics(directory, condition, variance_floor, train_min=-4, train_max=4):
    metrics, intervals, variance_rows, endpoints = {}, [], [], []
    for split in ("test_in", "test_ood"):
        saved = load_npz(directory / f"predictions_{split}.npz")
        x, target, truth, mu, raw = (saved[k].ravel() for k in
                                       ("x", "y_noisy", "y_true", "mean", "total_variance"))
        variance = raw.clip(min=variance_floor) if condition == "mse_ensemble_5" else raw
        require((variance > 0).all(), f"Nonpositive interval variance at {directory}")
        regions = {"in" if split == "test_in" else "ood": np.ones(len(x), dtype=bool)}
        if split == "test_ood":
            regions.update(ood_left=x < train_min, ood_right=x > train_max)
        method = ("proxy_gaussian" if condition == "mse_ensemble_5" else
                  "moment_matched" if condition == "nll_ensemble_5" else "gaussian")
        for level in LEVELS:
            p = .5 + level / 200
            radius = NormalDist().inv_cdf(p) * np.sqrt(variance)
            bounds = {method: (mu - radius, mu + radius)}
            if condition == "nll_ensemble_5":
                means = torch.from_numpy(saved["member_means"])
                member_var = torch.from_numpy(saved["member_variances"])
                bounds["exact_mixture"] = tuple(
                    mixture_quantile(means, member_var, q).numpy().ravel() for q in (1-p, p))
            for interval_method, (lo, hi) in bounds.items():
                for region, selection in regions.items():
                    coverage, width = coverage_width(target, lo, hi, selection)
                    intervals.append(dict(region=region, level=level, interval=interval_method,
                                          samples=int(selection.sum()), coverage=coverage, width=width))
                    metrics[f"{interval_method}_coverage{level}_{region}"] = coverage
                    metrics[f"{interval_method}_width{level}_{region}"] = width
        for region, mask in regions.items():
            metrics[f"rmse_clean_test_{region}"] = float(np.sqrt(np.mean((mu[mask] - truth[mask])**2)))
            metrics[f"rmse_noisy_test_{region}"] = float(np.sqrt(np.mean((mu[mask] - target[mask])**2)))
            for interval_method in bounds:
                errors = [abs(metrics[f"{interval_method}_coverage{level}_{region}"] * 100 - level)
                          for level in LEVELS]
                metrics[f"{interval_method}_calibration_mae_pp_{region}"] = float(np.mean(errors))
            if "aleatoric" in saved:
                v = saved["aleatoric"][mask]
                metrics.update({f"aleatoric_{label}_{region}": float(value) for label, value in (
                    ("mean", v.mean()), ("median", np.median(v)), ("std", v.std()),
                    ("fraction_lt_4_5", (v < 4.5).mean()), ("fraction_gt_18", (v > 18).mean()))})
            variance_rows.extend(variance_diagnostics(saved, region, mask, variance_floor))
    grid = load_npz(directory / "predictions_grid.npz")
    x = grid["x"].ravel()
    in_region = (x >= train_min) & (x <= train_max)
    for region, mask in (("grid_in", in_region), ("grid_ood", ~in_region)):
        variance_rows.extend(variance_diagnostics(grid, region, mask, variance_floor))
    for index in (0, -1):
        mu, std, truth = (float(grid[k][index, 0]) for k in ("mean", "std", "y_true"))
        lower, upper = mu - 3 * std, mu + 3 * std
        endpoints.append(dict(x=float(x[index]), y_true=truth, mean=mu, lower=lower,
                              upper=upper, truth_inside=lower <= truth <= upper))
    return metrics, intervals, variance_rows, endpoints


def variance_diagnostics(saved, region, mask, floor):
    components = {"predictive_total": saved["total_variance"][mask]}
    if "member_variances" in saved:
        components["member_aleatoric"] = saved["member_variances"][:, mask, :]
    if "epistemic" in saved:
        components["epistemic"] = saved["epistemic"][mask]
    for component, values in components.items():
        yield dict(region=region, component=component, samples=int(values.size), floor_threshold=10 * floor,
                   minimum=float(values.min()), maximum=float(values.max()), p01=float(np.quantile(values, .01)),
                   mean=float(values.mean()), count_le_10x_floor=int((values <= 10 * floor).sum()),
                   fraction_le_10x_floor=float((values <= 10 * floor).mean()))
