"""Validate, aggregate and archive V3 outputs and read-only V1/V2 comparisons."""
import argparse
from itertools import combinations
import json
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from .cli import run_lock
from .models import CONDITIONS, member_count
from .utils import config_hash, load_config, read_json, utc_now, write_csv, write_json
from .v2_baseline import SEEDS, archive_hashes, sha256
from .v2_compare import csv_rows, validate_training
from .v3_metrics import interval_diagnostics
from .v3_run import LABELS, OUTPUT_ROOT, condition_config
from .verify import load_npz, require, verify_conditions, verify_figures

REFERENCE_ARMS = {"V1": None, "V2-A": "v2_lr_only", "V2-B": "v2_batch_only",
                  "V2-C": "v2_paper_default_probe"}
EXCLUDED_METRICS = {"seed", "n_grid", "n_test_in", "n_test_ood", "proxy_variance_floor"}
CORE = ("rmse_noisy_in", "rmse_noisy_ood", "predictive_nll_in", "predictive_nll_ood",
        "coverage95_in", "coverage95_ood")


def references(run, matrix, manifest):
    refs = {name: read_json(run / "baselines" / f"{name}_reference.json") for name in ("v1", "v2")}
    v1, v2 = (Path(refs[name]["path"]) for name in ("v1", "v2"))
    for name, ref in refs.items():
        require(archive_hashes(Path(ref["path"])) == ref["sha256"], f"{name} archive mutated")
    csv_path = v2 / "comparisons/comparison_by_seed.csv"
    measures = csv_rows(csv_path)
    v1_cfg, _, verified_v2 = validate_training(v2, v1, read_json(v2 / "manifest.json"))
    require(verified_v2["completed_models"] == 108, "V2 no longer complete")
    for label, wanted in (("v1_reference", (.7625, .03433333333333333)),
                          ("v2_lr_only", (.958, .5188333333333334))):
        rows = [row for row in measures if row["arm"] == label and row["condition"] == "nll_ensemble_5"]
        require(len(rows) == len(SEEDS), f"Missing historical data for {label}")
        require(all(isclose(mean(float(r[k]) for r in rows), v, abs_tol=.0001)
                    for k, v in zip(("coverage95_in", "coverage95_ood"), wanted)), f"Unexpected historical results {label}")
    require(config_hash(matrix) == manifest["config_hash"], "V3 matrix checksum mismatch")
    require(tuple(arm["label"] for arm in matrix["arms"].values()) == LABELS, "V3 arms missing")
    descriptions = {label: dict(path=v1 if named is None else v2 / named,
                                config=v1_cfg if named is None else load_config(v2 / named / "config_resolved.yaml"),
                                exploratory=False, source="historical", arm=named or "v1_reference")
                    for label, named in REFERENCE_ARMS.items()}
    for path, arm in matrix["arms"].items():
        cfg = arm["config"]
        description = dict(**arm, path=run / "arms" / path, arm=path)
        require(cfg["outer_seeds"] == list(SEEDS) and not cfg["smoke"], "Invalid scientific seed set")
        require(load_config(description["path"] / "config_resolved.yaml") == arm, "Conflicting arm YAML")
        allowed = {"experiment", "device", "learning_rate", "batch_size", "max_epochs", "weight_decay",
                   "checkpoint_interval", "progress_interval"}
        require(all(cfg[k] == v for k, v in v1_cfg.items() if k not in allowed), "V1 methodology changed")
        descriptions[arm["label"]] = description
    return refs, descriptions


def inspect_member(path, baseline, condition, index, info, arm, source_hash, dataset):
    cfg = condition_config(arm, condition)
    filename = f"member_{index}"
    if info["status"] == "failed":
        failure = read_json(path / info["failure"])
        if failure.get("numerical"):
            diagnostics = path / "diagnostics"
            trace = csv_rows(diagnostics / f"{filename}_loss_trace.csv")
            checkpoint = torch.load(diagnostics / f"{filename}_failed.pt", weights_only=True, map_location="cpu")
            require(trace[-1]["finite"] == "False" and
                    checkpoint["failed_epoch"] == info["attempted_epoch"], f"Missing failed trace: {path}/{filename}")
        return None
    require(info["status"] == "completed", f"Invalid member state: {path}/{filename}")
    new = torch.load(path / "models" / f"{filename}.pt", weights_only=True, map_location="cpu")
    old = torch.load(baseline / condition / "models" / f"{filename}.pt", weights_only=True, map_location="cpu")
    for field in ("model_seed", "shuffle_seed", "initial_state_sha256", "architecture"):
        require(old[field] == new[field], f"Historical initialization mismatch: {path}/{filename}/{field}")
    epoch = cfg["max_epochs"]
    stride = ceil(cfg["train_size"] / cfg["batch_size"])
    steps, samples = epoch * stride, epoch * cfg["train_size"]
    require(new["epoch"] == info["actual_final_epoch"] == epoch and new["completed"]
            and new["global_optimizer_step"] == info["optimizer_updates"] == steps
            and new["samples_seen"] == info["samples_seen"] == samples and new["config_hash"] == config_hash(arm),
            f"Invalid checkpoint budget: {path}/{filename}")
    require(new["training_context"] == {"train_sha256": dataset, "source_hash": source_hash, "arm": cfg["experiment"]},
            f"Invalid checkpoint data/code fingerprints: {path}/{filename}")
    require(all(g["lr"] == cfg["learning_rate"] and g["weight_decay"] == cfg["weight_decay"]
                for g in new["optimizer_state_dict"]["param_groups"]), f"Invalid Adam settings: {path}/{filename}")
    records = csv_rows(path / "histories" / f"{filename}.csv")
    require(len(records) == epoch and len(new["history"]) == epoch, "Incomplete history")
    for i, (row, saved) in enumerate(zip(records, new["history"]), 1):
        require(int(row["epoch"]) == i and int(row["global_optimizer_step"]) == saved["global_optimizer_step"] == i*stride
                and int(row["samples_seen"]) == saved["samples_seen"] == i*cfg["train_size"]
                and row["finite_last_batch_gradients"] == "True" and isfinite(float(row["total_loss"])),
                f"Invalid training budget/gradient at {path}/{filename} epoch {i}")
    window = records[min(50, len(records)-1):]
    peak = max(window, key=lambda row: float(row["total_loss"]))
    return dict(condition=condition, member=index, maximum_loss_after_50=float(peak["total_loss"]),
                peak_epoch=int(peak["epoch"]), median_loss_after_50=median(float(r["total_loss"]) for r in window),
                final_loss=float(records[-1]["total_loss"]))


def merge_metrics(persisted, recomputed):
    for key in persisted.keys() & recomputed.keys():
        require(persisted[key] == recomputed[key], f"Recomputed metric mismatch: {key}")
    return persisted | recomputed


def collect(run, matrix, manifest, descriptions, refs):
    from .v3_figures import seed_plots
    by_seed, interval_rows, variance_rows, endpoints, budgets, stability, failures = ([] for _ in range(7))
    source_hash = config_hash(manifest["source_sha256"])
    history_base = Path(refs["v1"]["path"])
    for label, desc in descriptions.items():
        path, config = desc["path"], desc["config"]
        historical = label in REFERENCE_ARMS
        meta = None if historical else manifest["arms"][desc["arm"]]
        verify_manifest = dict(config_hash=config_hash(matrix["arms"][desc["arm"]]) if not historical
                               else config_hash(config), completed={})
        for seed in SEEDS:
            keys = dict(label=label, arm=desc["arm"], seed=seed, exploratory=desc["exploratory"])
            seed_dir = path / f"seed_{seed}"
            available, seed_intervals = [], []
            if not historical:
                states = meta["seeds"][str(seed)]
                verify_manifest["completed"][str(seed)] = {}
                for name, data in read_json(seed_dir / "data_references.json").items():
                    actual = sha256(seed_dir / "data" / f"{name}.npz")
                    expected = refs["v1"]["sha256"][f"seed_{seed}/data/{name}.npz"]
                    require(actual == expected == data["sha256"], f"Paired data changed: {seed_dir}/{name}")
                train_hash = refs["v1"]["sha256"][f"seed_{seed}/data/train.npz"]
            for condition in CONDITIONS:
                prefix = {**keys, "condition": condition}
                directory = seed_dir / condition
                state = "completed" if historical else states[condition]["status"]
                if not historical:
                    result = read_json(directory / "status.json")
                    require(result == states[condition], f"Condition manifest mismatch: {directory}")
                    infos = result["members"]
                    require(set(infos) == set(map(str, range(member_count(condition, config)))), "Unexpected model count")
                    for index, info in infos.items():
                        diagnostic = inspect_member(directory, history_base / f"seed_{seed}", condition,
                                                    index, info, matrix["arms"][desc["arm"]], source_hash, train_hash)
                        budgets.append(dict(**prefix, member=index, **info))
                        if diagnostic is not None:
                            stability.append(dict(**keys, **diagnostic))
                    if state != "completed":
                        failures.append(prefix)
                    else:
                        verify_manifest["completed"][str(seed)][condition] = {}
                if state != "completed":
                    by_seed.append(dict(**prefix, status=state))
                    continue
                metrics = read_json(directory / "metrics.json")
                require(metrics.pop("seed") == seed and metrics.pop("condition") == condition,
                        f"Prediction source mismatch {directory}")
                diagnostic, intervals, variance, points = interval_diagnostics(directory, condition, config["variance_floor"])
                method = metrics["coverage_type"]
                for region in ("in", "ood"):
                    for level in (50, 80, 90, 95):
                        require(diagnostic[f"{method}_coverage{level}_{region}"] == metrics[f"coverage{level}_{region}"],
                                f"Recomputed coverage mismatch: {directory}/{region}/{level}")
                by_seed.append(dict(**prefix, status=state, **merge_metrics(metrics, diagnostic)))
                available.append(dict(condition=condition, **metrics))
                seed_intervals.extend(dict(**prefix, **row) for row in intervals)
                variance_rows.extend(dict(**prefix, **row) for row in variance)
                endpoints.extend(dict(**prefix, **row) for row in points)
            interval_rows.extend(seed_intervals)
            if not historical:
                seed_plots(seed_dir, config, available, seed_intervals)
        if not historical:
            verify_conditions(path, config, verify_manifest, partial=meta["status"] != "completed")
            for seed in SEEDS:
                required = ["loss_vs_optimizer_steps"]
                if verify_manifest["completed"][str(seed)]:
                    required.append("coverage_by_region")
                if "nll_ensemble_5" in verify_manifest["completed"][str(seed)]:
                    required.append("aleatoric_epistemic")
                verify_figures(path / f"seed_{seed}/figures", required)
    expected = len(descriptions) * len(SEEDS) * len(CONDITIONS)
    require(len(by_seed) == expected and len(budgets) == 504, "V3 scientific row count mismatch")
    metrics = list(dict.fromkeys(k for row in by_seed for k, v in row.items()
                                if type(v) in (int, float) and k not in EXCLUDED_METRICS))
    keys = list(dict.fromkeys(k for row in by_seed for k in row))
    budgets_keys = list(dict.fromkeys(k for row in budgets for k in row))
    return ([{k: r.get(k) for k in keys} for r in by_seed], metrics, interval_rows, variance_rows, endpoints,
            [{k: r.get(k) for k in budgets_keys} for r in budgets], stability, failures)


def summarize(rows, metric_names):
    groups = {}
    for r in rows:
        groups.setdefault((r["label"], r["condition"]), []).append(r)
    for (label, method), members in groups.items():
        for metric in metric_names:
            values = [r[metric] for r in members if r[metric] is not None]
            yield dict(label=label, condition=method, metric=metric, n=len(values),
                       mean=mean(values) if values else None, sample_sd=stdev(values) if len(values)>1 else None,
                       median=median(values) if values else None, minimum=min(values, default=None),
                       maximum=max(values, default=None))


def paired_differences(matrix, rows, metrics):
    lookup = {(r["label"], r["condition"], r["seed"]): r for r in rows}
    comparisons = {**matrix["comparisons"], "versus_V2_A": ["V2-A", *LABELS],
                   "versus_V1": ["V1", *LABELS], "historical_batch": ["V2-A", "V2-C", "V1", "V2-B"]}
    for group, members in comparisons.items():
        pairs = [(member, members[0]) for member in members[1:]] if group.startswith("versus_") else list(combinations(members, 2))
        for left, right in pairs:
            for condition in CONDITIONS:
                for metric in metrics:
                    values = []
                    relevant = False
                    for seed in SEEDS:
                        a, b = (lookup[label, condition, seed][metric] for label in (left, right))
                        relevant = relevant or a is not None or b is not None
                        values.append(a - b if a is not None and b is not None else None)
                    paired = [v for v in values if v is not None]
                    if relevant:
                        yield dict(comparison=group, left=left, right=right, condition=condition, metric=metric,
                                   delta_42=values[0], delta_123=values[1], delta_2026=values[2], n=len(paired),
                                   mean_delta=mean(paired) if paired else None,
                                   sample_sd=stdev(paired) if len(paired)>1 else None)


def verify_mixed_lr(descriptions, rows):
    lookup = {(r["label"], r["condition"], r["seed"]): r for r in rows}
    equivalent = 0
    for seed in SEEDS:
        for condition in list(CONDITIONS)[1:]:
            if any(lookup[label, condition, seed]["status"] != "completed" for label in "CN"):
                continue
            dirs = [descriptions[label]["path"] / f"seed_{seed}" / condition for label in "CN"]
            for member in range(member_count(condition, descriptions["C"]["config"])):
                a, b = (torch.load(directory / "models" / f"member_{member}.pt", weights_only=True,
                                   map_location="cpu")["model_state_dict"] for directory in dirs)
                require(a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a),
                        f"C versus N Gaussian weights differ at {seed}/{condition}/{member}")
            for split in ("grid", "test_in", "test_ood"):
                a, b = (load_npz(directory / f"predictions_{split}.npz") for directory in dirs)
                require(a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a),
                        f"C versus N Gaussian predictions differ at {seed}/{condition}/{split}")
            equivalent += 1
    return equivalent


def member_predictions(descriptions, rows):
    for row in rows:
        if row["status"] != "completed":
            continue
        label, condition, seed = (row[k] for k in ("label", "condition", "seed"))
        directory = descriptions[label]["path"] / f"seed_{seed}" / condition
        for region in ("in", "ood"):
            predictions = load_npz(directory / f"predictions_test_{region}.npz")
            variances = predictions.get("member_variances")
            for i, mu in enumerate(predictions["member_means"]):
                error = mu - predictions["y_noisy"]
                yield dict(label=label, seed=seed, condition=condition, region=region, member=i,
                           rmse_noisy=float(np.sqrt(np.mean(error**2))),
                           mean_aleatoric=float(variances[i].mean()) if variances is not None else None)


def export_zip(run, path):
    entries = [f for f in (run / "comparisons").rglob("*") if f.is_file()]
    entries += list((run / "arms").glob("*/config_resolved.yaml"))
    entries += list((run / "arms").glob("*/seed_*/figures/figure1_four_panels.pdf"))
    entries += [run / f for f in ("config_resolved.yaml", "source_references.json", "provenance.md", "validation.json")]
    tmp = path.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        for file in sorted(entries):
            archive.write(file, file.relative_to(run))
    with ZipFile(tmp) as archive:
        require(archive.testzip() is None, "ZIP CRC validation failed")
    tmp.replace(path)


def analyze(run):
    from .v3_figures import comparison_plots
    from .v3_report import write_report
    torch.set_num_threads(1)
    with run_lock(run):
        manifest_path = run / "manifest.json"
        manifest = read_json(manifest_path)
        require(not manifest["smoke"] and manifest["status"] in ("training_finished", "partial", "completed")
                and all(a["status"] in ("completed", "failed") for a in manifest["arms"].values()),
                "V3 training has not reached all arms")
        start = perf_counter()
        matrix = load_config(run / "config_resolved.yaml")
        refs, descriptions = references(run, matrix, manifest)
        out = run / "comparisons"
        out.mkdir(exist_ok=True)
        rows, metrics, intervals, variances, endpoints, budgets, stability, failures = collect(
            run, matrix, manifest, descriptions, refs)
        summary = list(summarize(rows, metrics))
        for stat in summary:
            if stat["metric"] not in CORE:
                continue
            values = [row[stat["metric"]] for row in rows if row["label"] == stat["label"]
                      and row["condition"] == stat["condition"] and row[stat["metric"]] is not None]
            require(len(values) == stat["n"] and (not values or isclose(np.mean(values), stat["mean"]))
                    and (len(values) < 2 or isclose(np.std(values, ddof=1), stat["sample_sd"])),
                    f"Unexpected aggregate statistics: {stat}")
        deltas = list(paired_differences(matrix, rows, metrics))
        mixed = verify_mixed_lr(descriptions, rows)
        members = list(member_predictions(descriptions, rows))
        params = []
        for label, desc in descriptions.items():
            cfg = desc["config"]
            stride = ceil(cfg["train_size"] / cfg["batch_size"])
            params.append(dict(label=label, arm=desc["arm"], source=desc["source"], exploratory=desc["exploratory"],
                               gaussian_lr=cfg["learning_rate"], mse_lr=desc.get("mse_learning_rate", cfg["learning_rate"]),
                               configured_batch=cfg["batch_size"], effective_batch=min(cfg["batch_size"], cfg["train_size"]),
                               epochs=cfg["max_epochs"], weight_decay=cfg["weight_decay"], steps_per_epoch=stride,
                               steps_per_model=stride*cfg["max_epochs"], samples_per_model=cfg["train_size"]*cfg["max_epochs"],
                               runtime_seconds=manifest["arms"].get(desc["arm"], {}).get("runtime_seconds")))
            if label not in REFERENCE_ARMS:
                agg = desc["path"] / "aggregate"
                agg.mkdir(exist_ok=True)
                write_csv(agg / "metrics_by_seed.csv", [r for r in rows if r["label"] == label])
                write_csv(agg / "metrics_mean_std.csv", [r for r in summary if r["label"] == label])
        completed = sum(r["status"] == "completed" for r in budgets)
        validation = dict(verified=True, smoke=False, models_completed=completed, models_expected=504,
                          arms_completed=sum(a["status"] == "completed" for a in manifest["arms"].values()),
                          optimizer_steps_completed_models=sum(r["optimizer_updates"] for r in budgets if r["status"] == "completed"),
                          historical_files_sha256={k: len(ref["sha256"]) for k, ref in refs.items()},
                          mixed_lr_gaussian_conditions_identical=mixed, failed_conditions=failures,
                          seed_rows=len(rows), paired_rows=len(deltas), ddof=1)
        tables = {
            "all_arms_metrics_by_seed": rows, "all_arms_mean_std": summary, "paired_differences": deltas,
            "optimizer_step_accounting": budgets, "source_parameter_matrix": params,
            "v1_v2_v3_summary": [s for s in summary if s["metric"] in CORE],
            "interval_coverage_width": intervals, "variance_diagnostics": variances,
            "endpoint_bands": endpoints, "loss_stability": stability,
            "member_prediction_diagnostics": members,
        }
        for name, content in tables.items():
            write_csv(out / f"{name}.csv", content)
            reopened = csv_rows(out / f"{name}.csv")
            require(reopened == [{k: "" if v is None else str(v) for k, v in r.items()} for r in content],
                    f"CSV did not round-trip: {name}")
        comparison_plots(out, descriptions, summary, rows, params)
        write_report(out, manifest, validation, params, rows, summary, deltas, variances, endpoints, stability, members)
        for name in ("findings_tr.md", "limitations_tr.md", "report_table.tex"):
            require(bool((out / name).read_text().strip()), f"Missing report artifact {name}")
        for ref in refs.values():
            require(archive_hashes(Path(ref["path"])) == ref["sha256"], "Historical files changed during analysis")
        validation["analysis_seconds"] = perf_counter()-start
        write_json(run / "validation.json", validation)
        export_zip(run, run / "toy_v3_report_export.zip")
        complete = completed == 504 and not failures and mixed == 9 and validation["arms_completed"] == 14
        manifest.update(status="completed" if complete else "partial", validation=validation, finished_utc=utc_now())
        write_json(manifest_path, manifest)
        print(f"V3 {manifest['status']}: {completed}/504 models; {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--run-dir", type=Path)
    choice.add_argument("--run-id")
    args = parser.parse_args()
    run = (args.run_dir or OUTPUT_ROOT / args.run_id).resolve()
    try:
        analyze(run)
    except Exception:
        manifest_path = run / "manifest.json"
        if manifest_path.is_file():
            with run_lock(run):
                manifest = read_json(manifest_path)
                if not manifest["smoke"] and manifest["status"] in ("training_finished", "partial"):
                    manifest["status"] = "partial"
                    error = dict(stage="analysis", timestamp_utc=utc_now(), traceback=traceback.format_exc())
                    with (run / "logs/failures.jsonl").open("a", encoding="utf-8") as failure_log:
                        failure_log.write(json.dumps(error) + "\n")
                    write_json(manifest_path, manifest)
        raise
