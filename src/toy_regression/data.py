"""Independent CPU generators for training and held-out noisy observations."""
from pathlib import Path

import numpy as np
import torch

from .utils import write_json


def uniform(n, low, high, generator):
    return low + (high - low) * torch.rand((n, 1), generator=generator)


def observations(x, noise_std, generator):
    clean = x.pow(3)
    noisy = clean + noise_std * torch.randn(x.shape, generator=generator)
    return dict(x=x, y_true=clean, y_noisy=noisy)


def make_data(config, seed):
    c = config
    train_rng = torch.Generator().manual_seed(seed)
    eval_rng = torch.Generator().manual_seed(100_000 + seed)
    low, high = c["train_x_min"], c["train_x_max"]
    train = observations(uniform(c["train_size"], low, high, train_rng), c["noise_std"], train_rng)
    x_in = uniform(c["n_test_in"], low, high, eval_rng)
    half = c["n_test_ood"] // 2
    x_ood = torch.cat([
        uniform(half, c["plot_min"], low, eval_rng).clamp_max(
            np.nextafter(np.float32(low), np.float32(-np.inf)).item()),
        uniform(half, high, c["plot_max"], eval_rng).clamp_min(
            np.nextafter(np.float32(high), np.float32(np.inf)).item()),
    ])
    grid = torch.linspace(c["plot_min"], c["plot_max"], c["plot_points"]).reshape(-1, 1)
    return {
        "train": train,
        "test_in": observations(x_in, c["noise_std"], eval_rng),
        "test_ood": observations(x_ood, c["noise_std"], eval_rng),
        "grid": dict(x=grid, y_true=grid.pow(3)),
    }


def save_data(path: Path, splits, config, seed, epsilon):
    path.mkdir(parents=True, exist_ok=True)
    for name, arrays in splits.items():
        np.savez_compressed(path / f"{name}.npz", **{
            key: tensor.detach().cpu().numpy() for key, tensor in arrays.items()
        })
    write_json(path / "generation.json", dict(
        outer_seed=seed, eval_seed=100_000 + seed, noise_std=config["noise_std"],
        noise_variance=config["noise_std"] ** 2, dtype="float32",
        train_support=[config["train_x_min"], config["train_x_max"]],
        grid_bounds=[config["plot_min"], config["plot_max"]],
        sample_counts={name: len(values["x"]) for name, values in splits.items()},
        ood_sampling="Equal counts left and right of training support",
        epsilon=epsilon, epsilon_is_zero=epsilon == 0,
    ))
