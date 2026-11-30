"""Verify a paired ablation and compare saved distributions across outer seeds."""
import argparse
import csv
from math import ceil, isfinite
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np
import torch

from .cli import run_lock
from .models import CONDITIONS, member_count
from .utils import config_hash, load_config, read_json, write_csv, write_json
from .v2_baseline import (ARMS, SEEDS, SNAPSHOT, archive_hashes, load_paired_data, reference_config,
                          resolve_recorded_baseline, sha256)
from .verify import SEED_FIGURES, load_npz, require, verify_aggregate, verify_conditions, verify_figures

BASELINE = "v1_reference"
EXPERIMENTS = {BASELINE: "V1", **dict(zip(ARMS, ("V2-A", "V2-B", "V2-C")))}
CORE_METRICS = ("rmse_noisy_in", "rmse_noisy_ood", "predictive_nll_in", "predictive_nll_ood",
                "coverage95_in", "coverage95_ood")


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def validate_training(run, baseline, manifest):
    torch.set_num_threads(1)
    base_config = reference_config(baseline)
    snapshot = run / "baseline_v1"
    hashes = read_json(snapshot / "reference_hashes.json")["sha256"]
    require(archive_hashes(baseline) == hashes, "V1 archive differs from its read-only snapshot")
    for path in SNAPSHOT:
        require(sha256(snapshot / Path(path).name) == hashes[path], f"V1 snapshot mismatch: {path}")
    base_manifest = read_json(snapshot / "manifest.json")
    require(verify_conditions(baseline, base_config, base_manifest) == 36, "Invalid baseline model count")
    configs, failures, counts, source_status = {}, [], {}, {}
    for arm, (lr, batch) in ARMS.items():
        arm_dir = run / arm
        cfg = load_config(arm_dir / "config_resolved.yaml")
        configs[arm] = cfg
        require(cfg == {**base_config, "experiment": arm, "learning_rate": lr,
                        "batch_size": batch, "device": manifest["device_requested"]},
                f"Unplanned configuration change in {arm}")
        record = manifest["arms"][arm]
        arm_manifest = read_json(arm_dir / "manifest.json")
        expected_steps = ceil(cfg["train_size"] / batch)
        require(record["config_hash"] == arm_manifest["config_hash"] == config_hash(cfg)
                and record["results"] == arm_manifest["results"] and record["status"] == arm_manifest["status"]
                and record["optimizer_steps_per_epoch"] == expected_steps
                and record["effective_batch_size"] == min(batch, cfg["train_size"]), f"Bad manifest: {arm}")
        counts[arm] = 0
        source_status[arm] = arm_manifest["results"]
        for seed in SEEDS:
            seed_dir = arm_dir / f"seed_{seed}"
            splits = load_paired_data(baseline, seed_dir / "data", seed, hashes, copy_missing=False)
            require(len(splits["train"]["x"]) == 20, "Invalid paired training set")
            results = record["results"][str(seed)]
            require(set(results) == set(CONDITIONS), f"Invalid condition set: {arm}/{seed}")
            for condition, result in results.items():
                directory = seed_dir / condition
                count = member_count(condition, cfg)
                require(set(result["members"]) == set(map(str, range(count))), f"Invalid member set: {directory}")
                if result["status"] == "failed":
                    require(bool(result["failures"]) and all((run / f).is_file() for f in result["failures"]),
                            f"Missing failure diagnostics: {directory}")
                    failures.append(dict(arm=arm, seed=seed, condition=condition, **result))
                else:
                    require(result["status"] == "completed" and result["actual_final_epoch"] == 3000,
                            f"Invalid completed condition: {directory}")
                for index, member in result["members"].items():
                    if member["status"] != "completed":
                        require(member["status"] == "failed" and (run / member["failure"]).exists(),
                                f"Missing failed member record: {directory}/{index}")
                        trace = directory / "diagnostics" / f"member_{index}_loss_trace.csv"
                        if read_json(run / member["failure"]).get("numerical"):
                            require(csv_rows(trace)[-1]["finite"] == "False", f"No nonfinite trace: {trace}")
                            failed_file = directory / "diagnostics" / f"member_{index}_failed.pt"
                            checkpoint = torch.load(failed_file, weights_only=True, map_location="cpu")
                            require(checkpoint["failed_epoch"] == member["attempted_epoch"]
                                    and checkpoint["epoch"] == member["actual_final_epoch"], "Bad failed checkpoint")
                        continue
                    file = Path("models") / f"member_{index}.pt"
                    ckpt = torch.load(directory / file, weights_only=True, map_location="cpu")
                    v1 = torch.load(baseline / f"seed_{seed}" / condition / file,
                                    weights_only=True, map_location="cpu")
                    for field in ("model_seed", "shuffle_seed", "architecture", "initial_state_sha256"):
                        require(ckpt[field] == v1[field], f"V1 member pairing mismatch: {directory}/{index}/{field}")
                    require(ckpt["epoch"] == member["actual_final_epoch"] == 3000 and ckpt["completed"]
                            and ckpt["config_hash"] == config_hash(cfg) and ckpt["device"] == record["device"]
                            and all(p["lr"] == lr for p in ckpt["optimizer_state_dict"]["param_groups"])
                            and all(state["step"].item() == 3000 * expected_steps
                                    for state in ckpt["optimizer_state_dict"]["state"].values()),
                            f"Invalid final optimization state: {directory}/{index}")
                    history = csv_rows(directory / "histories" / f"member_{index}.csv")
                    require(len(history) == 3000 and
                            all(int(row["epoch"]) == epoch and row["finite"] == "True" and
                                float(row["learning_rate"]) == lr and isfinite(float(row["total_loss"]))
                                for epoch, row in enumerate(history, 1)), f"Invalid history: {directory}/{index}")
                    counts[arm] += 1
        if record["status"] == "completed":
            require(counts[arm] == verify_conditions(arm_dir, cfg, arm_manifest) == 36, f"Incomplete arm: {arm}")
            require(verify_aggregate(arm_dir, cfg, 36) == read_json(arm_dir / "validation.json"),
                    f"Invalid arm aggregate: {arm}")
        else:
            require(record["status"] == "failed", f"Invalid status: {arm}")
            verify_conditions(arm_dir, cfg, arm_manifest, partial=True)
    require(config_hash(configs) == manifest["configuration_hash"], "V2 config digest mismatch")
    require(bool(failures) == (manifest["status"] == "completed_with_failures"), "Top-level failure status mismatch")
    return base_config, source_status, dict(
        validated=True, baseline_run_id=baseline.name, baseline_files_sha256_verified=len(hashes),
        baseline_and_v2_arrays_identical=True, completed_models_by_arm=counts,
        completed_models=sum(counts.values()), planned_models=108, seeds=list(SEEDS),
        optimizer_updates_completed_models=sum(counts[arm] * 3000 * manifest["arms"][arm]["optimizer_steps_per_epoch"]
                                               for arm in ARMS),
        epochs_per_completed_training=3000, failures=failures,
        science_complete=not failures, aggregate_ddof=1,
    )


def read_measurements(run, baseline, config, statuses):
    reference_rows = {(int(r["seed"]), r["condition"]): r
                      for r in csv_rows(run / "baseline_v1/metrics_by_seed.csv")}
    rows, bands, diagnostics, endpoints = [], [], [], []
    for arm in EXPERIMENTS:
        base = baseline if arm == BASELINE else run / arm
        for seed in SEEDS:
            for condition in CONDITIONS:
                keys = dict(arm=arm, seed=seed, condition=condition)
                directory = base / f"seed_{seed}" / condition
                status = "completed" if arm == BASELINE else statuses[arm][str(seed)][condition]["status"]
                if status != "completed":
                    rows.append(dict(**keys, status=status))
                    continue
                values = read_json(directory / "metrics.json")
                if arm == BASELINE:
                    require({k: "" if v is None else str(v) for k, v in values.items()}
                            == reference_rows[seed, condition], f"V1 CSV/JSON disagreement: {seed}/{condition}")
                rows.append(dict(arm=arm, status=status, **values))
                bands.append(dict(**keys, grid_in=values["mean_band_width_train_region"],
                                  grid_ood=values["mean_band_width_outside_region"]))
                for split in ("test_in", "test_ood", "grid"):
                    arrays = load_npz(directory / f"predictions_{split}.npz")
                    if split == "grid":
                        x = arrays["x"].ravel()
                        in_domain = (x >= config["train_x_min"]) & (x <= config["train_x_max"])
                        for region, mask in (("grid_in", in_domain), ("grid_ood", ~in_domain)):
                            diagnostics.extend(variance_rows(keys, arrays, region, mask))
                        for idx in (0, -1):
                            mean_y, std, truth = (float(arrays[key][idx, 0]) for key in ("mean", "std", "y_true"))
                            width = config["plot_sigma_multiplier"] * std
                            endpoints.append(dict(**keys, x=float(x[idx]), y_true=truth, mean=mean_y, std=std,
                                                  lower=mean_y - width, upper=mean_y + width,
                                                  clean_inside=mean_y - width <= truth <= mean_y + width))
                    else:
                        diagnostics.extend(variance_rows(keys, arrays, split, slice(None)))
    template = list(rows[0])
    return [{k: r.get(k) for k in template} for r in rows], bands, diagnostics, endpoints


def variance_rows(keys, arrays, region, mask):
    epistemic = arrays["epistemic"][mask] if "epistemic" in arrays else None
    stats = {f"{title}_epistemic": float(fn(epistemic)) if epistemic is not None else None
             for title, fn in (("min", np.min), ("max", np.max), ("mean", np.mean))}
    for component, data in (("predictive_total", arrays["total_variance"][mask]),
                            ("member_aleatoric", arrays["member_variances"][:, mask, :]
                             if "member_variances" in arrays else None)):
        if data is not None:
            yield dict(**keys, region=region, component=component, n_values=int(data.size),
                       min_variance=float(data.min()), p01_variance=float(np.quantile(data, .01)),
                       percent_variance_le_1e4=float(100 * np.mean(data <= 1e-4)), **stats)


def loss_stability(run, baseline):
    for arm in EXPERIMENTS:
        root = baseline if arm == BASELINE else run / arm
        for seed in SEEDS:
            for condition in CONDITIONS:
                folder = root / f"seed_{seed}" / condition / "histories"
                for csv_path in sorted(folder.glob("member_*.csv")):
                    rows = csv_rows(csv_path)
                    late = [(int(r["epoch"]), float(r["total_loss"])) for r in rows if int(r["epoch"]) > 500]
                    if late:
                        epoch, peak = max(late, key=lambda item: item[1])
                        yield dict(arm=arm, seed=seed, condition=condition, member=csv_path.stem,
                                   recorded_epochs=len(rows), max_loss_after_500=peak, peak_epoch=epoch,
                                   median_loss_after_500=median(value for _, value in late))


def paired_statistics(rows):
    numeric_keys = [key for key, value in rows[0].items()
                    if key not in ("seed", "n_test_in", "n_test_ood", "n_grid")
                    and (isinstance(value, (int, float)) or value is None)]
    reference = {(row["seed"], row["condition"]): row for row in rows if row["arm"] == BASELINE}
    groups, deltas = {}, []
    for row in rows:
        condition, arm = row["condition"], row["arm"]
        baseline = reference[row["seed"], condition]
        for metric in numeric_keys:
            value, ref = row[metric], baseline[metric]
            delta = value - ref if value is not None and ref is not None else None
            if arm != BASELINE:
                deltas.append(dict(arm=arm, seed=row["seed"], condition=condition, metric=metric,
                                   metric_type=baseline["metric_type"], coverage_type=baseline["coverage_type"],
                                   status=row["status"], v1=ref, v2=value, delta_v2_minus_v1=delta))
            observed, differences = groups.setdefault((arm, condition, metric), ([], []))
            if value is not None:
                require(isfinite(value), f"Nonfinite metric: {arm}/{condition}/{metric}")
                observed.append(value)
            if delta is not None:
                differences.append(delta)
    summary = []
    for (arm, condition, metric), (values, differences) in groups.items():
        labels = reference[SEEDS[0], condition]
        summary.append(dict(arm=arm, condition=condition, metric=metric, metric_type=labels["metric_type"],
                            coverage_type=labels["coverage_type"], n=len(values), mean=mean(values) if values else None,
                            sample_std=stdev(values) if len(values) > 1 else None,
                            n_paired=0 if arm == BASELINE else len(differences),
                            mean_paired_delta=mean(differences) if differences and arm != BASELINE else None,
                            sample_std_paired_delta=stdev(differences) if len(differences) > 1 and arm != BASELINE else None))
    return summary, deltas


def validate_comparison(folder, rows, summary, deltas):
    for name, expected_rows in (("comparison_by_seed", rows), ("comparison_mean_std", summary),
                                ("paired_deltas", deltas)):
        observed = csv_rows(folder / f"{name}.csv")
        expected = [{k: "" if v is None else str(v) for k, v in r.items()} for r in expected_rows]
        require(observed == expected, f"Invalid comparison file: {name}")
    require(len(rows) == 48 and {(r["arm"], r["seed"], r["condition"]) for r in rows}
            == {(arm, seed, c) for arm in EXPERIMENTS for seed in SEEDS for c in CONDITIONS}, "Missing comparison rows")
    summary_lookup = {(r["arm"], r["condition"], r["metric"]): r for r in summary}
    for delta in deltas:
        value, baseline = delta["v2"], delta["v1"]
        require(delta["delta_v2_minus_v1"] == (value - baseline if value is not None and baseline is not None else None),
                "Incorrect paired delta")
    for arm in EXPERIMENTS:
        for condition in CONDITIONS:
            group = [row for row in rows if row["arm"] == arm and row["condition"] == condition]
            for key in CORE_METRICS:
                values = [row[key] for row in group if row[key] is not None]
                stat = summary_lookup[arm, condition, key]
                require(stat["n"] == len(values) and stat["mean"] == (mean(values) if values else None)
                        and stat["sample_std"] == (stdev(values) if len(values) > 1 else None), "Incorrect seed aggregate")
    verify_figures(folder, ("v1_vs_v2_metrics", *(f"v1_vs_v2_figure1_seed_{seed}" for seed in SEEDS)))


def compare(run, baseline=None):
    run = run.resolve()
    with run_lock(run):
        manifest = read_json(run / "manifest.json")
        require(manifest["status"] in ("completed", "completed_with_failures") and manifest["smoke"] is False,
                "V2 execution must finish before comparison")
        baseline = resolve_recorded_baseline(run, manifest) if baseline is None else baseline.resolve()
        config, statuses, validation = validate_training(run, baseline, manifest)
        rows, bands, diagnostics, endpoints = read_measurements(run, baseline, config, statuses)
        summary, deltas = paired_statistics(rows)
        stability = list(loss_stability(run, baseline))
        folder = run / "comparisons"
        folder.mkdir(exist_ok=True)
        for name, contents in (("comparison_by_seed", rows), ("comparison_mean_std", summary),
                               ("paired_deltas", deltas), ("uncertainty_band_widths", bands),
                               ("variance_collapse_diagnostics", diagnostics), ("endpoint_bands", endpoints),
                               ("loss_stability", stability)):
            write_csv(folder / f"{name}.csv", contents)
        from .v2_report import figures, report
        figures(folder, run, baseline, config, summary, statuses)
        report(folder, manifest, rows, summary, diagnostics, endpoints, stability, validation)
        validate_comparison(folder, rows, summary, deltas)
        for name, contents in (("uncertainty_band_widths", bands), ("variance_collapse_diagnostics", diagnostics),
                               ("endpoint_bands", endpoints), ("loss_stability", stability)):
            require(len(csv_rows(folder / f"{name}.csv")) == len(contents), f"Invalid diagnostics table: {name}")
        validation.update(comparison_rows=len(rows), paired_delta_rows=len(deltas),
                          endpoint_rows=len(endpoints), variance_diagnostic_rows=len(diagnostics),
                          loss_stability_rows=len(stability))
        write_json(run / "validation.json", validation)
    return validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path, help="Override the recorded location if the V1 archive moved")
    args = parser.parse_args()
    result = compare(args.run_dir, args.baseline_run)
    print(f"Verified {result['completed_models']}/108 completed models. Comparisons: {args.run_dir / 'comparisons'}")
