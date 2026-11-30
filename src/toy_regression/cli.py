"""Run, resume, and verify the Figure 1 experiment."""
import argparse
from contextlib import contextmanager
import fcntl
import logging
import os
from pathlib import Path
import shlex
import sys
from time import perf_counter
import traceback

os.environ.setdefault("MPLCONFIGDIR", str(Path(os.getenv("TMPDIR", "/tmp")) / "toy-regression-mpl"))

import numpy as np
import torch
import yaml

from .aggregate import aggregate
from .data import make_data, save_data
from .evaluate import evaluate
from .findings import write_findings
from .models import CONDITIONS, member_count
from .plotting import seed_figures
from .predict import predict
from .train import select_device, train_member
from .utils import (CONFIG_DIR, config_hash, environment, git_metadata, load_config, make_run_dir,
                    read_json, utc_now, validate_config, write_csv, write_json)
from .verify import verify_aggregate, verify_conditions

ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def run_lock(run):
    with (run / ".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Run is active: {run}") from exc
        yield


@contextmanager
def run_logger(run):
    (run / "logs").mkdir(exist_ok=True)
    log = logging.Logger("toy_regression", level=logging.INFO)
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(run / "logs/run.log")]
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(handler)
    try:
        yield log
    finally:
        for handler in handlers:
            log.removeHandler(handler)
            handler.close()


def provenance(run, config):
    c = config
    notes = f"""# Toy Regression kaynak ve uyarlama kaydı

| Seçim | Kaynak | Gerçek değer | Uyarlama? | Gerekçe |
|---|---|---|---|---|
| Eğitim verisi | DE2017 §3.2 ve PBP §5.3 | {c['train_size']} çift, x³ + Gaussian gürültü, std={c['noise_std']}, varyans={c['noise_std']**2}, Uniform({c['train_x_min']}, {c['train_x_max']}) | x dağılımı referanstan | 20 gözlem ve kübik veri üretimi |
| Mimari | DE2017 §3.2 → PBP §5.3 | 1 ReLU katmanı, {c['hidden_dim']} birim | Genişlik referanstan | Toy veri mimarisi |
| Varyans başlığı | DE2017 §2.2.1 | Softplus + {c['variance_floor']:g} | Sayısal tercih | Pozitif varyans |
| FGSM | DE2017 §2.3 | Aralığın {c['fgsm_epsilon_fraction']:g} katı | Hayır | Yalnız üçüncü panelde temiz ve pertürbe NLL |
| Ensemble | DE2017 §2.4 ve Figure 1 | {c['ensemble_size']} bağımsız üye, aynı tam eğitim kümesi | Hayır | Popülasyon varyansı ve karışım momentleri |
| Optimizasyon | DE2017 §3.1 genel Adam varsayılanı | LR={c['learning_rate']}, batch={c['batch_size']}, {c['max_epochs']} epoch, weight decay={c['weight_decay']}, clip={c['gradient_clip']} | Evet | Birincil preset 5/20 minibatch kullanır. Batch ≥ veri sayısı ise shuffling farklı minibatch gradyan dizileri üretmez. |
| Başlangıç | DE2017 §3.1 | Varsayılan PyTorch Linear | Evet | Özgün Torch (Lua) başlangıcının PyTorch karşılığı |
| Ölçek | Bu çalışma | x ve y özgün birimlerinde | Tercih | Doğrudan Figure 1 karşılaştırması |
| Grid | Figure 1 | [{c['plot_min']}, {c['plot_max']}], {c['plot_points']} nokta, ±{c['plot_sigma_multiplier']}σ | Grid ve ortak y ekseni | Mavi gerçek eğri, kırmızı veri, gri bant |
| Split ve skorlar | Bu çalışma | {c['n_test_in']} in / {c['n_test_ood']} OOD, seed+100000 | Ek değerlendirme | Test etiketi ayarı yapılmadı |
| Tekrarlar | CMP4509 | {c['outer_seeds']}, üye seed’i dış seed × 1000 + indeks | Evet | Dış seed başına aynı veri ve eşlenen model başlangıçları |
| Determinizm | Bu çalışma | deterministic={c['deterministic']} | Ortam tercihi | CPU/MPS/CUDA arasında birebir aynı sonuç beklenmez |

- DE2017 · https://arxiv.org/abs/1612.01474
- PBP 2015 · https://proceedings.mlr.press/v37/hernandez-lobatoc15.html
"""
    (run / "provenance.md").write_text(notes, encoding="utf-8")


def record_failure(run, log, path, context):
    info = dict(context, timestamp_utc=utc_now(), traceback=traceback.format_exc(),
                command=shlex.join(sys.argv), environment=environment())
    failure = path / "failure.json"
    if failure.exists():
        failure = path / f"failure_{utc_now().replace(':', '')}.json"
    write_json(failure, info)
    log.error("Failure recorded at %s\n%s", failure, info["traceback"])
    return str(failure.relative_to(run))


def save_condition(directory, condition, seed, splits, epsilon, config, digest, device, log):
    models = [train_member(directory, condition, member, seed, splits["train"], epsilon,
                           config, digest, device, log) for member in range(member_count(condition, config))]
    return save_predictions(directory, condition, seed, splits, config, device, models)


def save_predictions(directory, condition, seed, splits, config, device, models):
    predictions = {}
    for split in ("grid", "test_in", "test_ood"):
        predictions[split] = predict(models, splits[split]["x"], device)
        arrays = {key: tensor.detach().cpu().numpy()
                  for key, tensor in {**splits[split], **predictions[split]}.items() if tensor is not None}
        np.savez_compressed(directory / f"predictions_{split}.npz", **arrays, seed=seed, condition=condition)
    metrics = evaluate(predictions, splits, config, condition, seed, device)
    write_csv(directory / "metrics.csv", [metrics])
    write_json(directory / "metrics.json", metrics)
    return metrics


def archive_condition(run, directory):
    folder = run / "failed_attempts" / directory.parent.name
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / f"{directory.name}_{utc_now().replace(':', '')}"
    directory.rename(archive)
    return archive


def run_body(run, config, manifest, log):
    selected = manifest["selected_device"]
    digest = manifest["config_hash"]
    for seed in config["outer_seeds"]:
        directory = run / f"seed_{seed}"
        directory.mkdir(exist_ok=True)
        splits = make_data(config, seed)
        x = splits["train"]["x"]
        epsilon = config["fgsm_epsilon_fraction"] * (x.max() - x.min()).item()
        if not (directory / "data/generation.json").exists():
            save_data(directory / "data", splits, config, seed, epsilon)
        else:
            for split, tensors in splits.items():
                with np.load(directory / "data" / f"{split}.npz") as saved:
                    for key, tensor in tensors.items():
                        np.testing.assert_array_equal(saved[key], tensor.numpy())
        log.info("Seed %s, dataset epsilon %.8f", seed, epsilon)
        completed = manifest["completed"].setdefault(str(seed), {})
        devices = manifest["condition_devices"].setdefault(str(seed), {})
        metrics = []
        for condition in CONDITIONS:
            path = directory / condition
            if condition in completed:
                log.info("Reusing completed seed=%s condition=%s", seed, condition)
                metrics.append(read_json(path / "metrics.json"))
                continue
            device = devices.setdefault(condition, selected)
            write_json(run / "manifest.json", manifest)
            path.mkdir(exist_ok=True)
            try:
                result = save_condition(path, condition, seed, splits, epsilon, config, digest, device, log)
            except (RuntimeError, NotImplementedError) as exc:
                unsupported = any(word in str(exc).lower() for word in ("mps", "metal", "not implemented",
                                                                          "deterministic implementation"))
                if device != "mps" or not unsupported:
                    manifest["failures"].append(record_failure(run, log, path, dict(seed=seed, condition=condition, device=device)))
                    raise
                archive = archive_condition(run, path)
                manifest["failures"].append(record_failure(run, log, archive, dict(
                    seed=seed, condition=condition, device=device, recovery="Restart entire condition on CPU")))
                devices[condition] = "cpu"
                write_json(run / "manifest.json", manifest)
                log.info("Restarting seed=%s %s on CPU from initialization", seed, condition)
                path.mkdir()
                try:
                    result = save_condition(path, condition, seed, splits, epsilon, config, digest, "cpu", log)
                except Exception:
                    manifest["failures"].append(record_failure(run, log, path, dict(seed=seed, condition=condition, device="cpu")))
                    raise
            except Exception:
                manifest["failures"].append(record_failure(run, log, path, dict(seed=seed, condition=condition, device=device)))
                raise
            metrics.append(result)
            completed[condition] = {"device": result["device"], "members": member_count(condition, config),
                                    "epochs": config["max_epochs"]}
            write_json(run / "manifest.json", manifest)
        if str(seed) not in manifest["completed_figures"]:
            write_csv(directory / "seed_summary.csv", metrics)
            seed_figures(directory, config, metrics)
            manifest["completed_figures"].append(str(seed))
            write_json(run / "manifest.json", manifest)
    log.info("Validating saved conditions and checkpoints")
    trainings = verify_conditions(run, config, manifest)
    rows = aggregate(run, config)
    write_findings(run, config, rows)
    report = verify_aggregate(run, config, trainings)
    write_json(run / "validation.json", report)
    log.info("Validated %d model trainings, %d epochs each", trainings, config["max_epochs"])


def execute(config, output_dir, resume=None, command=None):
    torch.set_num_threads(1)
    if resume is not None:
        run = Path(resume).resolve()
        config = load_config(run / "config_resolved.yaml")
    validate_config(config)
    digest = config_hash(config)
    run = run if resume is not None else make_run_dir(Path(output_dir).resolve(), digest)
    with run_lock(run), run_logger(run) as log:
        command = command or shlex.join([sys.executable, *sys.argv])
        if resume is not None:
            manifest = read_json(run / "manifest.json")
            if manifest["config_hash"] != digest:
                raise ValueError("Resolved configuration does not match the manifest")
            if manifest["status"] == "completed":
                raise ValueError("Run already completed. Use aggregate_toy.py to verify and reuse its artifacts.")
        else:
            manifest = dict(run_id=run.name, timestamp_utc=utc_now(), git=git_metadata(), command=command,
                            config_hash=digest, smoke=config["smoke"], outer_seeds=config["outer_seeds"],
                            status="initializing", completed={}, completed_figures=[], failures=[],
                            condition_devices={}, selected_device=None, attempts=[])
            (run / "config_resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
            write_json(run / "environment.json", environment())
            provenance(run, config)
        attempt = dict(command=command, started_utc=utc_now(), git=git_metadata())
        manifest["attempts"].append(attempt)
        manifest["status"] = "running"
        write_json(run / "manifest.json", manifest)
        log.info("Run directory: %s", run)
        start = perf_counter()
        torch.use_deterministic_algorithms(config["deterministic"])
        try:
            if manifest["selected_device"] is None:
                device, timings = select_device(config["device"], config, log)
                manifest.update(selected_device=device, probe_seconds=timings)
                write_json(run / "manifest.json", manifest)
            run_body(run, config, manifest, log)
        except (Exception, KeyboardInterrupt) as exc:
            manifest["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            folder = run / "logs" / f"attempt_{len(manifest['attempts'])}"
            folder.mkdir()
            manifest["failures"].append(record_failure(run, log, folder, dict(status=manifest["status"])))
            write_json(run / "failure.json", read_json(folder / "failure.json"))
            raise
        else:
            manifest["status"] = "completed"
            manifest["finished_utc"] = utc_now()
        finally:
            attempt.update(status=manifest["status"], elapsed_seconds=perf_counter() - start)
            write_json(run / "manifest.json", manifest)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--smoke", action="store_true", default=False)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/toy_regression"))
    parser.add_argument("--resume", type=Path, help="Continue an unfinished archive with its saved configuration")
    args = parser.parse_args()
    if args.resume:
        if args.config or args.smoke or args.seeds or args.device:
            parser.error("--resume uses the saved config and device decisions")
        execute(None, args.output_dir, args.resume)
        return
    config = load_config(args.config or CONFIG_DIR / "toy_default.yaml")
    if args.smoke:
        config.update(smoke=True, max_epochs=min(config["max_epochs"], 3),
                      outer_seeds=config["outer_seeds"][:1], n_test_in=min(config["n_test_in"], 40),
                      n_test_ood=min(config["n_test_ood"], 40))
    if args.seeds:
        if config["smoke"] and len(args.seeds) != 1:
            parser.error("Smoke requires one outer seed")
        config["outer_seeds"] = args.seeds
    if args.device:
        config["device"] = args.device
    execute(config, args.output_dir)


def aggregate_main():
    parser = argparse.ArgumentParser(description="Verify and reuse the aggregate of a completed run")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    torch.set_num_threads(1)
    with run_lock(run):
        config = load_config(run / "config_resolved.yaml")
        manifest = read_json(run / "manifest.json")
        if manifest["status"] != "completed" or manifest["smoke"] != config["smoke"] or manifest["config_hash"] != config_hash(config):
            raise ValueError("Manifest does not describe a completed run with this configuration")
        trainings = verify_conditions(run, config, manifest)
        result = verify_aggregate(run, config, trainings)
        if result != read_json(run / "validation.json"):
            raise ValueError("Independent validation differs from the saved result")
        print(f"Verified {trainings} trainings; aggregate: {run / 'aggregate'}")
