"""Reopen and validate experiment archives."""
import csv
from math import ceil, isclose
from statistics import stdev

import numpy as np
from PIL import Image
import torch

from .evaluate import evaluate
from .models import CONDITIONS, make_model, member_count
from .predict import predict
from .utils import config_hash, read_json

SEED_FIGURES = ("figure1_four_panels", "loss_curves", "uncertainty_decomposition",
                "coverage_comparison", "predictions_by_member")


def require(test, message):
    if not test:
        raise ValueError(message)


def verify_figures(folder, names):
    for name in names:
        with Image.open(folder / f"{name}.png") as png:
            require(min(png.size) > 300 and abs(png.info["dpi"][0] - 300) < 1, f"Invalid PNG: {name}")
            png.verify()
        pdf = (folder / f"{name}.pdf").read_bytes()
        require(pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF"), f"Invalid PDF: {name}")


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    for key, value in arrays.items():
        if np.issubdtype(value.dtype, np.number):
            require(np.isfinite(value).all(), f"Non-finite {path}/{key}")
    return arrays


def verify_conditions(run, config, manifest, *, partial=False):
    trainings = 0
    counts = {"train": config["train_size"], "test_in": config["n_test_in"],
              "test_ood": config["n_test_ood"], "grid": config["plot_points"]}
    seeds = config["outer_seeds"]
    require(set(manifest["completed"]) == {str(seed) for seed in seeds}, "Completed seed mismatch")
    require({p.name for p in run.glob("seed_*")} == {f"seed_{seed}" for seed in seeds}, "Seed folder mismatch")
    for seed in seeds:
        seed_dir = run / f"seed_{seed}"
        available = set(manifest["completed"][str(seed)])
        require(available <= set(CONDITIONS) if partial else available == set(CONDITIONS),
                f"Invalid condition completion set for seed {seed}")
        require({p.name for p in seed_dir.iterdir() if p.is_dir()} ==
                set(CONDITIONS) | {"data", "figures"}, f"Unexpected folders for seed {seed}")
        data = {}
        generation = read_json(seed_dir / "data/generation.json")
        require(generation["sample_counts"] == counts and generation["eval_seed"] == 100000 + seed,
                f"Generation metadata mismatch for seed {seed}")
        for split, count in counts.items():
            arrays = load_npz(seed_dir / "data" / f"{split}.npz")
            require(all(array.shape == (count, 1) for array in arrays.values()), f"Bad {split} shape")
            np.testing.assert_allclose(arrays["y_true"], arrays["x"] ** 3, rtol=2e-7, atol=1e-6)
            data[split] = {key: torch.from_numpy(arr) for key, arr in arrays.items()}
        low, high = config["train_x_min"], config["train_x_max"]
        for split in ("train", "test_in"):
            x = data[split]["x"]
            require(bool(((x >= low) & (x <= high)).all()), f"Bad support of {split}")
        ood = data["test_ood"]["x"]
        require(int((ood < low).sum()) == int((ood > high).sum()) == len(ood) // 2, "Unbalanced OOD")
        for condition in CONDITIONS:
            if condition not in available:
                continue
            directory = seed_dir / condition
            count = member_count(condition, config)
            models = []
            initial_hashes = set()
            require(len(list((directory / "models").glob("*.pt"))) == count, f"Bad model count at {directory}")
            require(len(list((directory / "histories").glob("*.csv"))) == count, f"Bad history count at {directory}")
            for member in range(count):
                checkpoint = torch.load(directory / "models" / f"member_{member}.pt",
                                        map_location="cpu", weights_only=True)
                require(checkpoint["completed"] and checkpoint["epoch"] == config["max_epochs"]
                        and checkpoint["condition"] == condition and checkpoint["outer_seed"] == seed
                        and checkpoint["member"] == member and checkpoint["model_seed"] == seed * 1000 + member
                        and checkpoint["config_hash"] == manifest["config_hash"],
                        f"Bad checkpoint metadata at {directory} member {member}")
                optimizer_state = checkpoint["optimizer_state_dict"]["state"]
                expected_updates = config["max_epochs"] * ceil(config["train_size"] / config["batch_size"])
                require(len(optimizer_state) == len(checkpoint["model_state_dict"]), "Bad optimizer state count")
                require(all(state["step"].item() == expected_updates and
                            all(torch.isfinite(t).all().item() for t in state.values())
                            for state in optimizer_state.values()), "Invalid Adam update count or state")
                initial_hashes.add(checkpoint["initial_state_sha256"])
                with (directory / "histories" / f"member_{member}.csv").open() as stream:
                    history = list(csv.DictReader(stream))
                require(len(history) == len(checkpoint["history"]) == config["max_epochs"], "History length mismatch")
                for index, (row, saved) in enumerate(zip(history, checkpoint["history"]), 1):
                    require(int(row["epoch"]) == saved["epoch"] == index and row["finite"] == "True",
                            "Invalid epoch history")
                    for key in ("total_loss", "clean_loss", "adversarial_loss", "learning_rate", "duration_seconds"):
                        require((row[key] == "" and saved[key] is None) or
                                (row[key] != "" and np.isfinite(float(row[key])) and float(row[key]) == saved[key]),
                                f"Invalid epoch {key}")
                    require(bool(row["adversarial_loss"]) == (condition == "nll_single_at"),
                            "Invalid adversarial history")
                model = make_model(condition, config)
                model.load_state_dict(checkpoint["model_state_dict"])
                models.append(model.eval())
                trainings += 1
            require(len(initial_hashes) == count, "Ensemble initializations must be distinct")
            predictions = {}
            for split in ("grid", "test_in", "test_ood"):
                saved = load_npz(directory / f"predictions_{split}.npz")
                for key, value in data[split].items():
                    np.testing.assert_array_equal(saved[key], value.numpy())
                require(saved["condition"].item() == condition and saved["seed"].item() == seed,
                        "Prediction metadata mismatch")
                computed = predict(models, data[split]["x"], "cpu")
                predictions[split] = {}
                for key, value in computed.items():
                    if value is not None:
                        np.testing.assert_allclose(saved[key], value.numpy(), rtol=5e-4, atol=5e-4)
                        predictions[split][key] = torch.from_numpy(saved[key])
                    else:
                        require(key not in saved, f"Undefined prediction unexpectedly present: {key}")
                        predictions[split][key] = None
            metrics = read_json(directory / "metrics.json")
            recomputed = evaluate(predictions, data, config, condition, seed, metrics["device"])
            for key, value in recomputed.items():
                other = metrics[key]
                require(isclose(value, other, rel_tol=1e-10, abs_tol=1e-10)
                        if isinstance(value, float) else value == other, f"Metric mismatch: {condition}/{key}")
            with (directory / "metrics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            require(rows == [{k: "" if v is None else str(v) for k, v in metrics.items()}], "Invalid condition CSV")
        if available:
            with (seed_dir / "seed_summary.csv").open() as stream:
                require({r["condition"] for r in csv.DictReader(stream)} == available, "Invalid summary CSV")
        figures = tuple(name for name in SEED_FIGURES if name != "uncertainty_decomposition"
                        or "nll_ensemble_5" in available)
        verify_figures(seed_dir / "figures", figures)
    return trainings


def verify_aggregate(run, config, trainings):
    folder = run / "aggregate"
    summary = read_json(folder / "metrics_mean_std.json")
    require(summary["ddof"] == 1 and summary["smoke"] == config["smoke"]
            and summary["outer_seeds"] == config["outer_seeds"], "Aggregate metadata mismatch")
    with (folder / "metrics_by_seed.csv").open() as stream:
        by_seed = list(csv.DictReader(stream))
    require({(int(r["seed"]), r["condition"]) for r in by_seed} ==
            {(seed, condition) for seed in config["outer_seeds"] for condition in CONDITIONS},
            "Missing or extra per-seed aggregate rows")
    with (folder / "metrics_mean_std.csv").open() as stream:
        table = list(csv.DictReader(stream))
    require(len(table) == len(summary["metrics"]), "Aggregate CSV/JSON count mismatch")
    for row, csv_row in zip(summary["metrics"], table):
        values = [float(r[row["metric"]]) for r in by_seed
                  if r["condition"] == row["condition"] and r[row["metric"]] != ""]
        average = sum(values) / len(values) if values else None
        deviation = stdev(values) if len(values) > 1 else None
        require(row["n"] == len(values) and row["condition"] == csv_row["condition"]
                and row["metric"] == csv_row["metric"], "Invalid aggregate key/count")
        for key, expected in (("mean", average), ("sample_std", deviation)):
            got = row[key]
            require(got is None and csv_row[key] == "" if expected is None else
                    isclose(got, expected, rel_tol=1e-12, abs_tol=1e-12) and got == float(csv_row[key]),
                    f"Invalid aggregate {key} for {row['metric']}")
    verify_figures(folder / "figures", ("metrics_comparison", "figure1_seed_comparison"))
    for name in ("report_table.tex", "report_table.csv", "report_figure_caption.txt", "findings_tr.md"):
        require(bool((folder / name).read_text().strip()), f"Empty {name}")
    return dict(validated=True, smoke=config["smoke"], config_hash=config_hash(config),
                seeds=config["outer_seeds"], conditions=list(CONDITIONS), trainings=trainings,
                epochs_per_training=config["max_epochs"], aggregate_ddof=1)
