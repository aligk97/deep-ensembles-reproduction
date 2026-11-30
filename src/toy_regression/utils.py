"""Configuration, atomic persistence, and runtime provenance."""
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys

import torch
import yaml


CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def load_config(path):
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must contain a mapping: {path}")
    preset = config.pop("preset", None)
    if preset:
        config = {**load_config(path.parent / preset), **config}
    return config


def validate_config(c):
    expected = load_config(CONFIG_DIR / "toy_default.yaml")
    if c.keys() != expected.keys():
        raise ValueError(f"Unknown keys: {sorted(c.keys() - expected.keys())}; "
                         f"missing keys: {sorted(expected.keys() - c.keys())}")
    for key in ("train_size", "hidden_dim", "ensemble_size", "max_epochs", "batch_size",
                "plot_points", "n_test_in", "n_test_ood", "checkpoint_interval", "progress_interval"):
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("learning_rate", "variance_floor", "weight_decay", "noise_std",
                "plot_sigma_multiplier", "fgsm_epsilon_fraction", "plot_min", "plot_max",
                "train_x_min", "train_x_max"):
        if type(c[key]) not in (int, float) or not math.isfinite(c[key]):
            raise ValueError(f"{key} must be a finite number")
    for key in ("learning_rate", "variance_floor", "noise_std", "plot_sigma_multiplier"):
        if c[key] <= 0:
            raise ValueError(f"{key} must be positive")
    for key in ("weight_decay", "fgsm_epsilon_fraction"):
        if c[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    for key in ("smoke", "shuffle", "deterministic", "save_checkpoints", "save_per_member_predictions"):
        if type(c[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    if c["gradient_clip"] is not None and (
        type(c["gradient_clip"]) not in (int, float)
        or not math.isfinite(c["gradient_clip"]) or c["gradient_clip"] <= 0
    ):
        raise ValueError("gradient_clip must be null or a finite positive number")
    if not c["plot_min"] < c["train_x_min"] < c["train_x_max"] < c["plot_max"] or c["plot_points"] < 3:
        raise ValueError("Grid must extend on both sides of the training interval and have at least three points")
    if not c["save_checkpoints"] or not c["save_per_member_predictions"]:
        raise ValueError("The archive requires checkpoints and member predictions")
    if c["ensemble_size"] != 5 or c["optimizer"] != "adam":
        raise ValueError("Figure 1 requires five ensemble members and the trainer supports Adam")
    if c["n_test_ood"] % 2:
        raise ValueError("n_test_ood must be even for balanced evaluation")
    seeds = c["outer_seeds"]
    if (not isinstance(seeds, list) or not seeds
            or any(type(s) is not int or not 0 <= s < 10**12 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("outer_seeds must be a nonempty list of distinct nonnegative integers below 10^12")
    if c["device"] not in ("auto", "cpu", "mps", "cuda"):
        raise ValueError("device must be auto, cpu, mps, or cuda")


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def make_run_dir(base, digest):
    prefix = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + digest[:8]
    base.mkdir(parents=True, exist_ok=True)
    for index in range(10000):
        path = base / (f"{prefix}_{index}" if index else prefix)
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise RuntimeError("Could not allocate a unique run ID")


def git_metadata():
    root = Path(__file__).resolve().parents[2]
    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return dict(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")))
    except (OSError, subprocess.CalledProcessError):
        return dict(commit=None, dirty=None)


def environment():
    cpu_query = ["sysctl", "-n", "machdep.cpu.brand_string"]
    cpu = platform.processor()
    if sys.platform == "darwin":
        try:
            cpu = subprocess.check_output(cpu_query, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return dict(
        os=platform.platform(), architecture=platform.machine(), cpu=cpu,
        logical_cpu_count=os.cpu_count(), python=sys.version, executable=sys.executable,
        packages={name: metadata.version(name) for name in
                  ("torch", "numpy", "matplotlib", "pandas", "PyYAML", "scipy", "pytest")},
        cuda_build=torch.version.cuda, mps_built=torch.backends.mps.is_built(),
        mps_available=torch.backends.mps.is_available(),
        mps_environment_fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0"),
        torch_threads=torch.get_num_threads(),
    )
