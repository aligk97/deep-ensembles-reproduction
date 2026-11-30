"""Execute the V3 matrix on immutable paired data through the common trainer."""
import argparse
from math import ceil
from pathlib import Path
import json
import shlex
import sys
from time import perf_counter
import traceback

import numpy as np
import torch
import yaml

from .cli import ROOT, run_lock, run_logger, save_predictions
from .models import CONDITIONS, member_count
from .train import select_device, train_member
from .utils import (CONFIG_DIR, config_hash, environment, git_metadata, load_config, make_run_dir,
                    read_json, utc_now, validate_config, write_csv, write_json)
from .v2_baseline import (BASELINE_ID, BASELINE_ROOT, SEEDS, SPLITS, archive_hashes, load_paired_data,
                          reference_config, sha256)
from .v2_run import device_failure, member_record

OUTPUT_ROOT = ROOT / "results/toy_regression_v3"
V2_ROOT = ROOT / "results/toy_regression_v2/20261118_133543_5d8d6017"
LABELS = tuple("ABCDEFGHIJKLMN")
SOURCE_FILES = ("models.py", "losses.py", "data.py", "train.py", "predict.py", "evaluate.py", "cli.py",
                "v2_baseline.py", "v2_run.py", "v3_run.py")


def source_hashes():
    return {name: sha256(Path(__file__).with_name(name)) for name in SOURCE_FILES}


def resolved_matrix(path, baseline, device, smoke=False):
    raw = load_config(path)
    names = raw["arms"]
    labels = [name.split("_")[1].upper() for name in names]
    if tuple(labels) != LABELS or raw["outer_seeds"] != list(SEEDS):
        raise ValueError("The V3 matrix requires ordered arms A–N and seeds 42, 123, 2026")
    configs = {}
    for label, (arm, spec) in zip(labels, names.items()):
        overrides = {key: value for key, value in spec.items()
                     if key not in ("source", "mse_learning_rate", "exploratory")}
        if set(overrides) - {"batch_size", "max_epochs", "weight_decay"}:
            raise ValueError(f"Unexpected overrides for {arm}: {overrides}")
        c = dict(baseline, **dict(experiment=arm, learning_rate=.1, device=device, smoke=smoke,
                                 checkpoint_interval=raw["checkpoint_interval"],
                                 progress_interval=raw["progress_interval"]))
        c.update(overrides)
        if smoke:
            c.update(max_epochs=1, outer_seeds=[42], checkpoint_interval=1, progress_interval=1)
        validate_config(c)
        if c["batch_size"] not in (1, 5, 20):
            raise ValueError(f"Invalid V3 batch size: {arm}")
        mixed_lr = spec.get("mse_learning_rate", c["learning_rate"])
        exploratory = spec.get("exploratory", False)
        if (exploratory, mixed_lr) != ((True, .01) if label == "N" else (False, .1)):
            raise ValueError(f"Unexpected model-family LR for {arm}")
        configs[arm] = dict(label=label, source=spec["source"], exploratory=exploratory,
                            mse_learning_rate=mixed_lr, config=c)
    return dict(version=3, smoke=smoke, comparisons=raw["comparisons"], arms=configs)


def condition_config(arm, condition):
    cfg = arm["config"].copy()
    if condition == "mse_ensemble_5":
        cfg["learning_rate"] = arm["mse_learning_rate"]
    return cfg


def baseline_references(v1, v2):
    cfg = reference_config(v1)
    manifest = read_json(v2 / "manifest.json")
    validation = read_json(v2 / "validation.json")
    if (manifest["status"] != "completed" or manifest["smoke"] or manifest["baseline_run_id"] != v1.name
            or not validation["science_complete"] or validation["completed_models"] != 108):
        raise ValueError(f"V2 must be the completed matched comparison: {v2}")
    v1_hash = archive_hashes(v1)
    recorded = read_json(v2 / "baseline_v1/reference_hashes.json")["sha256"]
    if v1_hash != recorded:
        raise ValueError("Current V1 files differ from the original V2 snapshot")
    for arm, settings in zip(("v2_lr_only", "v2_batch_only", "v2_paper_default_probe"),
                             ((.1, 5), (.001, 100), (.1, 100))):
        ac = load_config(v2 / arm / "config_resolved.yaml")
        if (ac["learning_rate"], ac["batch_size"]) != settings or ac["max_epochs"] != 3000 or ac["smoke"]:
            raise ValueError(f"Invalid V2 baseline arm settings: {arm}")
        for seed in SEEDS:
            load_paired_data(v1, v2 / arm / f"seed_{seed}/data", seed, v1_hash, copy_missing=False)
        (v2 / arm / "provenance.md").read_text()
    (v1 / "provenance.md").read_text()
    (v2 / "provenance.md").read_text()
    for path in (v1 / "aggregate/metrics_by_seed.csv", v2 / "comparisons/comparison_by_seed.csv"):
        if not path.read_text().strip():
            raise ValueError(f"Missing historical score table: {path}")
    return cfg, {name: dict(path=str(path), run_id=path.name, sha256=hashes)
                 for name, path, hashes in (("v1", v1, v1_hash), ("v2", v2, archive_hashes(v2)))}


def paired_seed(run, baseline, seed, directory):
    splits = load_paired_data(Path(baseline["path"]), directory / "data", seed, baseline["sha256"])
    refs = {}
    for name in SPLITS:
        path = directory / "data" / f"{name}.npz"
        arrays = splits[name]
        expected_n = {"train": 20, "test_in": 2000, "test_ood": 2000, "grid": 601}[name]
        expected_keys = {"x", "y_true"} if name == "grid" else {"x", "y_true", "y_noisy"}
        if set(arrays) != expected_keys or any(
            value.dtype != torch.float32 or value.shape != (expected_n, 1) for value in arrays.values()
        ):
            raise ValueError(f"Invalid baseline split shape or dtype: {seed}/{name}")
        refs[name] = dict(path=f"{baseline['path']}/seed_{seed}/data/{name}.npz",
                          local=path.relative_to(run).as_posix(), sha256=sha256(path),
                          shape=[expected_n, 1], dtype="float32")
    write_json(directory / "data_references.json", refs)
    return splits, refs["train"]["sha256"]


def fail(run, log, target, context):
    payload = {**context, "timestamp_utc": utc_now(), "traceback": traceback.format_exc()}
    write_json(target, payload)
    with (run / "logs/failures.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({**payload, "artifact": target.relative_to(run).as_posix()}) + "\n")
    log.error("%s\n%s", target, payload["traceback"])


def actual_member(path, index, cfg):
    record = member_record(path, index)
    epoch = record["actual_final_epoch"]
    steps = ceil(cfg["train_size"] / cfg["batch_size"])
    return {**record, "optimizer_updates": epoch * steps, "samples_seen": epoch * cfg["train_size"],
            "attempted_optimizer_updates": record["attempted_epoch"] * steps}


def run_condition(run, directory, name, seed, splits, data_hash, arm, device, fingerprint, log):
    directory.mkdir(exist_ok=True)
    cfg = condition_config(arm, name)
    digest = config_hash(arm)
    context = dict(train_sha256=data_hash, source_hash=fingerprint, arm=cfg["experiment"])
    epsilon = cfg["fgsm_epsilon_fraction"] * float(splits["train"]["x"].max() - splits["train"]["x"].min())
    progress = directory / "status.json"
    record = read_json(progress) if progress.exists() else dict(
        status="pending", members={str(i): dict(status="pending") for i in range(member_count(name, cfg))})
    if record["status"] in ("completed", "failed"):
        return record
    record.update(status="running", device=device, learning_rate=cfg["learning_rate"])
    models = []
    for index in range(member_count(name, cfg)):
        key = str(index)
        info = record["members"][key]
        if info["status"] == "failed":
            continue
        failure_path = directory / f"member_{index}_failure.json"
        checkpoint = directory / "models" / f"member_{index}.pt"
        if failure_path.exists():
            info.update(actual_member(directory, index, cfg), status="failed", failure=failure_path.name)
            continue
        start = perf_counter()
        info.setdefault("started_utc", utc_now())
        if info["status"] != "completed":
            info["status"] = "running"
            write_json(progress, record)
        try:
            model = train_member(directory, name, index, seed, splits["train"], epsilon, cfg, digest, device, log,
                                 diagnose_failure=True, checkpoint_context=context)
        except (FloatingPointError, RuntimeError, NotImplementedError) as exc:
            fail(run, log, failure_path, dict(arm=cfg["experiment"], seed=seed, condition=name, member=index,
                                            device=device, numerical=isinstance(exc, FloatingPointError)))
            info.update(actual_member(directory, index, cfg), status="failed", failure=failure_path.name)
            if device_failure(exc, device):
                write_json(progress, record)
                raise
        else:
            models.append(model)
            if info["status"] != "completed":
                info.update(actual_member(directory, index, cfg), checkpoint=checkpoint.name)
        if "finished_utc" not in info:
            info.update(finished_utc=utc_now(), runtime_seconds=perf_counter() - start)
        write_json(progress, record)
    if any(info["status"] == "failed" for info in record["members"].values()):
        record["status"] = "failed"
    else:
        try:
            save_predictions(directory, name, seed, splits, cfg, device, models)
        except (FloatingPointError, RuntimeError, NotImplementedError) as exc:
            fail(run, log, directory / "inference_failure.json",
                 dict(arm=cfg["experiment"], seed=seed, condition=name, device=device, stage="inference"))
            record["status"] = "failed"
            if device_failure(exc, device):
                raise
        else:
            record["status"] = "completed"
    write_json(progress, record)
    return record


def run_arm(run, directory, arm, baseline, device, fingerprint, log):
    cfg = arm["config"]
    results = {}
    for seed in cfg["outer_seeds"]:
        seed_dir = directory / f"seed_{seed}"
        splits, data_hash = paired_seed(run, baseline, seed, seed_dir)
        results[str(seed)] = {}
        for condition in CONDITIONS:
            results[str(seed)][condition] = run_condition(
                run, seed_dir / condition, condition, seed, splits, data_hash, arm, device, fingerprint, log)
        available = [read_json(seed_dir / c / "metrics.json") for c, r in results[str(seed)].items()
                     if r["status"] == "completed"]
        if available:
            write_csv(seed_dir / "seed_summary.csv", available)
        write_json(seed_dir / "metrics.json", dict(available=available, statuses=results[str(seed)]))
    return results


def execute(args):
    torch.set_num_threads(1)
    if args.resume:
        run = args.resume.resolve()
        matrix = load_config(run / "config_resolved.yaml")
    else:
        v1, v2 = args.v1.resolve(), args.v2.resolve()
        baseline, refs = baseline_references(v1, v2)
        matrix = resolved_matrix(args.config, baseline, args.device, args.smoke)
        root = args.output_root.resolve()
        if any(root.is_relative_to(source) for source in (v1.parent, v2.parent)):
            raise ValueError("V3 outputs must be outside the historical archive roots")
        run = make_run_dir(root / "_preflight" if args.smoke else root, config_hash(matrix))
    with run_lock(run), run_logger(run) as log:
        manifest_path = run / "manifest.json"
        if args.resume:
            manifest = read_json(manifest_path)
            refs = {name: read_json(run / "baselines" / f"{name}_reference.json") for name in ("v1", "v2")}
            if manifest["status"] == "completed":
                raise ValueError("This training and analysis already completed")
        else:
            (run / "config_resolved.yaml").write_text(yaml.safe_dump(matrix, sort_keys=False))
            (run / "baselines").mkdir()
            for name, ref in refs.items():
                write_json(run / "baselines" / f"{name}_reference.json", ref)
            (run / "arms").mkdir()
            for name, arm in matrix["arms"].items():
                directory = run / "arms" / name
                directory.mkdir()
                (directory / "config_resolved.yaml").write_text(yaml.safe_dump(arm, sort_keys=False))
            manifest = dict(run_id=run.name, status="pending", smoke=matrix["smoke"],
                            command=shlex.join([sys.executable, "-m", "src.toy_regression.scripts.run_toy_v3",
                                                *sys.argv[1:]]),
                            started_utc=utc_now(), git=git_metadata(), source_sha256=source_hashes(),
                            config_hash=config_hash(matrix), selected_device=None,
                            arms={name: dict(status="pending") for name in matrix["arms"]})
            (run / "logs/failures.jsonl").touch()
            write_json(run / "source_references.json", load_config(CONFIG_DIR / "toy_v3_sources.yaml"))
            paper = "https://arxiv.org/pdf/1612.01474v3#page=5"
            (run / "provenance.md").write_text(
                f"# V3 deney kaynakları\n\n[DE2017 §3.1–3.2 ve Figure 1]({paper}). "
                "LR 0.1 ve batch 100 genel varsayılanlardır. Toy eğitim takvimi belirtilmez. "
                "V3 üçüncü taraf optimizasyon örneklerini ortak yerel mimari, kayıp ve FGSM ile sınar. "
                "Ayarlar sabittir. N kolu keşifseldir. V1/V2 dosyaları SHA-256 ile korunur.\n",
                encoding="utf-8")
            write_json(manifest_path, manifest)
        if manifest["source_sha256"] != source_hashes() or manifest["config_hash"] != config_hash(matrix):
            raise ValueError("Checkpoint source/config digest differs from the initialized run")
        for ref in refs.values():
            if archive_hashes(Path(ref["path"])) != ref["sha256"]:
                raise ValueError(f"Historical archive changed: {ref['path']}")
        log.info("V3 run directory: %s", run)
        start = perf_counter()
        manifest["status"] = "running"
        try:
            if manifest["selected_device"] is None:
                cfg = next(iter(matrix["arms"].values()))["config"]
                device, timing = select_device(cfg["device"], cfg, log)
                manifest.update(selected_device=device, device_probe_seconds=timing)
                # sysctl may be restricted. Preserve the independently detected architecture in that case.
                write_json(run / "environment.json", dict(**environment(), selected_device=device, git=git_metadata()))
                write_json(manifest_path, manifest)
            for name, arm in matrix["arms"].items():
                record = manifest["arms"][name]
                if record["status"] in ("completed", "failed"):
                    continue
                directory = run / "arms" / name
                device = record.setdefault("device", manifest["selected_device"])
                record.update(status="running")
                record.setdefault("started_utc", utc_now())
                write_json(manifest_path, manifest)
                cfg = arm["config"]
                log.info("Starting %s on %s: epochs=%d batch=%d", name, device, cfg["max_epochs"], cfg["batch_size"])
                torch.use_deterministic_algorithms(cfg["deterministic"])
                arm_start = perf_counter()
                try:
                    results = run_arm(run, directory, arm, refs["v1"], device,
                                      config_hash(manifest["source_sha256"]), log)
                except (FloatingPointError, RuntimeError, NotImplementedError) as exc:
                    if not device_failure(exc, device):
                        raise
                    archive = run / "failed_attempts" / f"{name}_mps"
                    archive.parent.mkdir(exist_ok=True)
                    directory.rename(archive)
                    fail(run, log, archive / "failure.json", dict(arm=name, device=device, retry="whole arm CPU"))
                    directory.mkdir()
                    (directory / "config_resolved.yaml").write_bytes((archive / "config_resolved.yaml").read_bytes())
                    record["device"] = "cpu"
                    write_json(manifest_path, manifest)
                    results = run_arm(run, directory, arm, refs["v1"], "cpu",
                                      config_hash(manifest["source_sha256"]), log)
                status = "completed" if all(r["status"] == "completed" for s in results.values() for r in s.values()) else "failed"
                record.update(status=status, seeds=results, finished_utc=utc_now(), runtime_seconds=perf_counter() - arm_start)
                write_json(manifest_path, manifest)
                log.info("Arm %s %s in %.2f seconds", name, status, record["runtime_seconds"])
            manifest["status"] = "training_finished"
            manifest["training_finished_utc"] = utc_now()
        except (Exception, KeyboardInterrupt):
            manifest["status"] = "partial"
            fail(run, log, run / "failure.json", {"stage": "runner"})
            raise
        finally:
            manifest["training_seconds"] = manifest.get("training_seconds", 0) + perf_counter() - start
            write_json(manifest_path, manifest)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "toy_v3.yaml")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--v1", type=Path, default=BASELINE_ROOT / BASELINE_ID)
    parser.add_argument("--v2", type=Path, default=V2_ROOT)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--all", action="store_true", help="Execute all configured arms (default)")
    parser.add_argument("--resume", type=Path, help="Resume the same archive and frozen code/config")
    args = parser.parse_args()
    if args.resume and args.smoke:
        parser.error("--resume uses the archived smoke/full setting")
    execute(args)
