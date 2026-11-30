"""Paired Toy Regression ablation runner using the original V1 training path."""
import argparse
from math import ceil
from pathlib import Path
import shlex
import sys
from time import perf_counter

import torch
import yaml

from .cli import ROOT, provenance, record_failure, run_lock, run_logger, save_predictions
from .aggregate import aggregate
from .findings import write_findings
from .models import CONDITIONS, member_count
from .plotting import seed_figures
from .train import select_device, train_member
from .utils import (CONFIG_DIR, config_hash, environment, git_metadata, load_config, make_run_dir, read_json,
                    utc_now, validate_config, write_csv, write_json)
from .v2_baseline import (ARMS, BASELINE_ID, BASELINE_ROOT, SEEDS, archive_hashes, arm_configs,
                          discover_baseline, load_paired_data, reference_config, resolve_recorded_baseline,
                          snapshot_reference)
from .verify import verify_aggregate, verify_conditions

def member_record(folder, member):
    model_file = folder / "models" / f"member_{member}.pt"
    failed_file = folder / "diagnostics" / f"member_{member}_failed.pt"
    record = dict(status="skipped", actual_final_epoch=0, attempted_epoch=0)
    if failed_file.exists():
        saved = torch.load(failed_file, weights_only=True, map_location="cpu")
        return dict(status="failed", actual_final_epoch=saved["epoch"], attempted_epoch=saved["failed_epoch"])
    if model_file.exists():
        saved = torch.load(model_file, weights_only=True, map_location="cpu")
        record.update(status="completed" if saved["completed"] else "skipped",
                      actual_final_epoch=saved["epoch"], attempted_epoch=saved["epoch"])
    return record


def device_failure(exc, device):
    return device == "mps" and (isinstance(exc, FloatingPointError) or any(
        word in str(exc).lower() for word in ("mps", "metal", "not implemented", "deterministic implementation")))


def run_condition(run, directory, condition, seed, splits, epsilon, config, device, log):
    directory.mkdir(exist_ok=True)
    results = {}
    models = []
    for member in range(member_count(condition, config)):
        failure_dir = directory / "diagnostics" / f"member_{member}"
        failed = (failure_dir / "failure.json").exists()
        if not failed:
            try:
                models.append(train_member(directory, condition, member, seed, splits["train"],
                                          epsilon, config, config_hash(config), device, log,
                                          diagnose_failure=True))
            except (FloatingPointError, RuntimeError, NotImplementedError) as exc:
                failure_dir.mkdir(parents=True, exist_ok=True)
                record_failure(run, log, failure_dir, dict(seed=seed, condition=condition, member=member,
                                                           numerical=isinstance(exc, FloatingPointError),
                                                           device=device, learning_rate=config["learning_rate"]))
                if device_failure(exc, device):
                    raise
                failed = True
        results[str(member)] = member_record(directory, member)
        if failed:
            results[str(member)].update(status="failed", failure=str((failure_dir / "failure.json").relative_to(run)))
    record = dict(status="completed", device=device, members=results,
                  actual_final_epoch=min(row["actual_final_epoch"] for row in results.values()),
                  failures=[row["failure"] for row in results.values() if "failure" in row])
    if record["failures"]:
        record["status"] = "failed"
    else:
        try:
            save_predictions(directory, condition, seed, splits, config, device, models)
        except (FloatingPointError, RuntimeError, NotImplementedError) as exc:
            if device_failure(exc, device):
                raise
            record.update(status="failed", failures=[record_failure(run, log, directory, dict(
                seed=seed, condition=condition, stage="prediction/evaluation", device=device))])
    return record


def run_arm(run, arm_dir, config, baseline, hashes, device, log):
    manifest_path = arm_dir / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else dict(
        experiment=config["experiment"], config_hash=config_hash(config), command=read_json(run / "manifest.json")["command"],
        smoke=False, selected_device=device, status="running", completed={}, results={}, elapsed_seconds=0)
    if manifest["selected_device"] != device or manifest["config_hash"] != config_hash(config):
        raise ValueError(f"Arm resume settings changed: {arm_dir}")
    start = perf_counter()
    try:
        for seed in SEEDS:
            seed_dir = arm_dir / f"seed_{seed}"
            splits = load_paired_data(baseline, seed_dir / "data", seed, hashes)
            x = splits["train"]["x"]
            epsilon = config["fgsm_epsilon_fraction"] * (x.max() - x.min()).item()
            results = manifest["results"].setdefault(str(seed), {})
            completed = manifest["completed"].setdefault(str(seed), {})
            for condition in CONDITIONS:
                if condition not in results:
                    results[condition] = run_condition(run, seed_dir / condition, condition, seed, splits,
                                                        epsilon, config, device, log)
                    result = results[condition]
                    if result["status"] == "completed":
                        completed[condition] = dict(device=device, members=len(result["members"]),
                                                    epochs=result["actual_final_epoch"])
                    write_json(manifest_path, manifest)
            metrics = [read_json(seed_dir / c / "metrics.json") for c in completed]
            if metrics:
                write_csv(seed_dir / "seed_summary.csv", metrics)
            seed_figures(seed_dir, config, metrics)
        failed_count = sum(r["status"] == "failed" for seed in manifest["results"].values() for r in seed.values())
        if failed_count:
            manifest["status"] = "failed"
            aggregate_folder = arm_dir / "aggregate"
            aggregate_folder.mkdir(exist_ok=True)
            partial = [read_json(arm_dir / f"seed_{seed}" / c / "metrics.json")
                       for seed in SEEDS for c in manifest["completed"][str(seed)]]
            if partial:
                write_csv(aggregate_folder / "metrics_by_seed.csv", partial)
            write_json(aggregate_folder / "status.json", dict(status="failed", failed_conditions=failed_count,
                       available_metrics=len(partial), complete_three_seed_aggregate=False))
        else:
            trainings = verify_conditions(arm_dir, config, manifest)
            rows = aggregate(arm_dir, config)
            verification = f"python -m src.toy_regression.scripts.compare_toy_v1_v2 --run-dir {shlex.quote(str(run))}"
            write_findings(arm_dir, config, rows, verification_command=verification)
            write_json(arm_dir / "validation.json", verify_aggregate(arm_dir, config, trainings))
            manifest["status"] = "completed"
    finally:
        manifest["elapsed_seconds"] += perf_counter() - start
        write_json(manifest_path, manifest)
    return manifest


def initialize(run, baseline, configs, device):
    write_json(run / "environment.json", {**environment(), "git": git_metadata()})
    hashes = snapshot_reference(baseline, run / "baseline_v1")
    for seed in SEEDS:
        load_paired_data(baseline, None, seed, hashes)
    manifest = dict(run_id=run.name, baseline_run_id=baseline.name, baseline_path=str(baseline),
                    command=shlex.join([sys.executable, *sys.argv]), timestamp_utc=utc_now(),
                    configuration_hash=config_hash(configs), smoke=False, outer_seeds=list(SEEDS),
                    status="running", device_requested=device, selected_device=None, git=git_metadata(),
                    planned_models=108, early_stopping=False, arms={}, events=[])
    for arm, config in configs.items():
        arm_dir = run / arm
        arm_dir.mkdir()
        validate_config(config)
        (arm_dir / "config_resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        provenance(arm_dir, config)
        manifest["arms"][arm] = dict(status="skipped", config_hash=config_hash(config),
                                    effective_batch_size=min(config["batch_size"], config["train_size"]),
                                    optimizer_steps_per_epoch=ceil(config["train_size"] / config["batch_size"]),
                                    planned_epochs=config["max_epochs"], results={})
    write_json(run / "manifest.json", manifest)
    (run / "provenance.md").write_text(
        "# V2 kontrollü Toy Regression ablasyonu\n\n"
        "DE2017 §3.1: “Unless otherwise specified”, Adam için LR 0.1 ve batch 100. "
        "§3.2’de toy deneyine özgü LR, batch, epoch ve seed sayısı doğrulanamıyor. "
        "[Makale, §3.1–3.2](https://arxiv.org/pdf/1612.01474v3#page=5).\n\n"
        f"V1 referansı {baseline.name}, LR 0.001 ve batch 5. V2-A yalnız LR 0.1, "
        "V2-B yalnız batch 100, V2-C her ikisini uygular. Batch 100 ile efektif batch 20. "
        "Her kol 3000 epoch, 42/123/2026 seed’leri, sabit Adam LR, kapalı gradient clipping ve early stopping. "
        "V1 veri ve değerlendirme dosyaları byte düzeyinde eşlenir. "
        "Üye başlangıçları, shuffle seed’leri ve kayıplar V1 ile ortaktır.\n",
        encoding="utf-8")
    return manifest


def execute(args):
    torch.set_num_threads(1)
    if args.resume:
        run = args.resume.resolve()
        preliminary = read_json(run / "manifest.json")
        baseline = resolve_recorded_baseline(run, preliminary)
        configs = {arm: load_config(run / arm / "config_resolved.yaml") for arm in ARMS}
        requested = preliminary["device_requested"]
    else:
        baseline = args.baseline_run
        if baseline is None:
            root = args.baseline_root
            baseline = root / BASELINE_ID
            if args.discover_baseline or not baseline.exists():
                baseline = discover_baseline(root)
        baseline = baseline.resolve()
        requested = args.device
        configs = arm_configs(reference_config(baseline), args.config_dir, requested)
        output_root = args.output_root.resolve()
        if output_root.is_relative_to(baseline) or output_root.is_relative_to(baseline.parent):
            raise ValueError("V2 output root must be outside the V1 archive directory")
        run = make_run_dir(output_root, config_hash(configs))
    with run_lock(run), run_logger(run) as log:
        log.info("V2 run directory: %s", run)
        manifest_path = run / "manifest.json"
        manifest = read_json(manifest_path) if args.resume else initialize(run, baseline, configs, requested)
        if manifest["status"] in ("completed", "completed_with_failures"):
            raise ValueError("Training is already finished. Use the compare_toy_v1_v2 command to verify it.")
        if manifest["configuration_hash"] != config_hash(configs):
            raise ValueError("Resolved arm configurations do not match the V2 manifest")
        hashes = read_json(run / "baseline_v1/reference_hashes.json")["sha256"]
        if archive_hashes(baseline) != hashes:
            raise ValueError("V1 archive hashes changed after the snapshot")
        start = perf_counter()
        manifest["status"] = "running"
        try:
            if manifest["selected_device"] is None:
                selected, timings = select_device(requested, reference_config(baseline), log)
                manifest.update(selected_device=selected, probe_seconds=timings)
                write_json(manifest_path, manifest)
            for arm, config in configs.items():
                record = manifest["arms"][arm]
                if record["status"] in ("completed", "failed"):
                    continue
                arm_dir = run / arm
                device = record.setdefault("device", manifest["selected_device"])
                record["status"] = "running"
                write_json(manifest_path, manifest)
                log.info("Starting %s on %s, LR=%s, batch=%s", arm, device, config["learning_rate"], config["batch_size"])
                torch.use_deterministic_algorithms(config["deterministic"])
                try:
                    arm_result = run_arm(run, arm_dir, config, baseline, hashes, device, log)
                except (FloatingPointError, RuntimeError, NotImplementedError) as exc:
                    if not device_failure(exc, device):
                        raise
                    fallback = run / "failed_attempts"
                    fallback.mkdir(exist_ok=True)
                    archive = fallback / f"{arm}_mps"
                    arm_dir.rename(archive)
                    failure = record_failure(run, log, archive, dict(arm=arm, device=device,
                                              recovery="Restart entire arm on CPU with identical hyperparameters"))
                    manifest["events"].append(failure)
                    record["device"] = "cpu"
                    arm_dir.mkdir()
                    for name in ("config_resolved.yaml", "provenance.md"):
                        (arm_dir / name).write_bytes((archive / name).read_bytes())
                    write_json(manifest_path, manifest)
                    arm_result = run_arm(run, arm_dir, config, baseline, hashes, "cpu", log)
                record.update(status=arm_result["status"], results=arm_result["results"],
                              elapsed_seconds=arm_result["elapsed_seconds"])
                write_json(manifest_path, manifest)
                log.info("Arm %s %s in %.2f seconds", arm, record["status"], record["elapsed_seconds"])
            manifest["status"] = ("completed" if all(r["status"] == "completed" for r in manifest["arms"].values())
                                  else "completed_with_failures")
            manifest["finished_utc"] = utc_now()
        except (Exception, KeyboardInterrupt) as exc:
            manifest["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            manifest["events"].append(record_failure(run, log, run, dict(status=manifest["status"])))
            raise
        finally:
            manifest["elapsed_seconds"] = manifest.get("elapsed_seconds", 0) + perf_counter() - start
            write_json(manifest_path, manifest)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", type=Path, help="Read-only full V1 reference archive")
    parser.add_argument("--baseline-root", type=Path, default=BASELINE_ROOT)
    parser.add_argument("--discover-baseline", action="store_true", help="Report candidates and require one match")
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/toy_regression_v2")
    parser.add_argument("--resume", type=Path, help="Resume an interrupted V2 invocation")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--run-all-arms", action="store_true", help="Run all three arms (default)")
    args = parser.parse_args()
    if args.baseline_run and args.discover_baseline:
        parser.error("Use either --baseline-run or --discover-baseline")
    if args.resume and (args.baseline_run or args.discover_baseline):
        parser.error("--resume uses the saved baseline")
    execute(args)
