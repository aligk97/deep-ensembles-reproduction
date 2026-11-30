"""Held-out probability scores and central predictive intervals."""
from statistics import NormalDist

import numpy as np
from scipy.special import ndtr
import torch

from .losses import gaussian_nll, mixture_nll

LEVELS = (50, 80, 90, 95)


def mixture_quantile(means, variances, probability):
    means, scales = means.numpy(), variances.sqrt().numpy()
    member_quantiles = means + NormalDist().inv_cdf(probability) * scales
    lower, upper = member_quantiles.min(axis=0), member_quantiles.max(axis=0)
    for _ in range(48):
        midpoint = (lower + upper) / 2
        below = ndtr((midpoint - means) / scales).mean(axis=0) < probability
        lower = np.where(below, midpoint, lower)
        upper = np.where(below, upper, midpoint)
    return torch.from_numpy((lower + upper) / 2)


def coverage(target, low, high):
    return ((target >= low) & (target <= high)).double().mean().item()


def evaluate(predictions, data, config, condition, seed, device):
    mixture = condition == "nll_ensemble_5"
    proxy = condition == "mse_ensemble_5"
    metric_type = ("proxy_gaussian_nll" if proxy else
                   "exact_gaussian_mixture_nll" if mixture else "gaussian_nll")
    metrics = dict(seed=seed, condition=condition, device=device, metric_type=metric_type,
                   coverage_type=("proxy_gaussian" if proxy else "exact_mixture" if mixture else "gaussian"),
                   n_test_in=len(data["test_in"]["x"]), n_test_ood=len(data["test_ood"]["x"]),
                   n_grid=len(data["grid"]["x"]),
                   proxy_variance_floor=config["variance_floor"] if proxy else None)
    for region in ("in", "ood"):
        split = "test_" + region
        target = data[split]["y_noisy"].double()
        p = predictions[split]
        mean, raw_var = p["mean"], p["total_variance"]
        var = raw_var.clamp_min(config["variance_floor"]) if proxy else raw_var
        normal_nll = gaussian_nll(mean, var, target).item()
        score = mixture_nll(p["member_means"], p["member_variances"], target).item() if mixture else normal_nll
        metrics[f"rmse_noisy_{region}"] = (target - mean).square().mean().sqrt().item()
        metrics[f"predictive_nll_{region}"] = score
        metrics[f"moment_matched_nll_{region}"] = normal_nll if mixture else None
        metrics[f"proxy_floor_count_{region}"] = (raw_var < config["variance_floor"]).sum().item() if proxy else None
        for label, key in (("pred_variance", "total_variance"), ("aleatoric", "aleatoric"), ("epistemic", "epistemic")):
            value = p[key]
            metrics[f"mean_{label}_{region}"] = value.mean().item() if value is not None else None
        for level in LEVELS:
            upper_p = 0.5 + level / 200
            width = NormalDist().inv_cdf(upper_p) * var.sqrt()
            normal_coverage = coverage(target, mean - width, mean + width)
            if mixture:
                lower, upper = [
                    mixture_quantile(p["member_means"], p["member_variances"], probability)
                    for probability in (1 - upper_p, upper_p)
                ]
                metrics[f"coverage{level}_{region}"] = coverage(target, lower, upper)
            else:
                metrics[f"coverage{level}_{region}"] = normal_coverage
            metrics[f"moment_matched_coverage{level}_{region}"] = normal_coverage if mixture else None

    grid = data["grid"]
    plot = predictions["grid"]
    inside = (grid["x"] >= config["train_x_min"]) & (grid["x"] <= config["train_x_max"])
    errors = (plot["mean"] - grid["y_true"].double()).square()
    metrics["rmse_clean_grid"] = errors.mean().sqrt().item()
    for name, mask in (("train_region", inside), ("outside_region", ~inside)):
        epi = plot["epistemic"]
        metrics[f"mean_epistemic_{name}"] = epi[mask].mean().item() if epi is not None else None
        metrics[f"rmse_clean_grid_{name}"] = errors[mask].mean().sqrt().item()
        metrics[f"mean_band_width_{name}"] = (2 * config["plot_sigma_multiplier"] * plot["std"][mask]).mean().item()
    return metrics
