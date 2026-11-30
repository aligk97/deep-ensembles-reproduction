"""Validation-only MNIST OAT. Each invocation runs an explicitly selected group."""

import argparse
import json
import math
import platform
from pathlib import Path
from statistics import mean

from filelock import FileLock
import torch
from torch.utils.data import DataLoader, Subset

from ..toy_regression.experiment_io import write_json
from .check_architecture import print_environment
from .ensemble import predict_log_probs, prefix_scores
from .experiment_config import Config, DEVICE_CHOICES, configure_device
from .model import MNISTMLP
from .oat_protocol import (BASE, GRID, SEEDS, SIZES, configurations, identifier, protocol,
                           stability_check, trajectory, validation_split)
from .oat_report import export_report
from .run_ensemble import fit_member, identity, load_member, member_config, snapshot
from .train_baseline import RESULTS


def score_seed(settings, seed, target, folder, loader, device):
    records = []
    model = MNISTMLP().to(device)

    def predictions():
        for index in range(max(SIZES)):
            cfg = member_config(settings, seed, index)
            path = snapshot(folder / f"member_{index + 1}.pth", target)
            state = load_member(path, identity(settings, cfg), complete=False)
            if state["epoch"] != target:
                raise ValueError(f"Expected epoch {target} in {path}")
            model.load_state_dict(state["model_state_dict"])
            history = state["history"]
            records.append(dict(member_index=index, model_seed=cfg.seeds[0], shuffle_seed=cfg.seeds[1],
                                initial_weights_sha256=state["initial_weights_sha256"], checkpoint=path.name,
                                seconds=sum(r["seconds"] for r in history), train_loss=history[-1]["train_loss"]))
            del state
            yield predict_log_probs(model, loader, device)

    individual, prefixes = prefix_scores(predictions(), SIZES)
    if len({r["initial_weights_sha256"] for r in records}) != max(SIZES):
        raise ValueError("Duplicate ensemble member initialization")
    for record, metrics in zip(records, individual, strict=True):
        record["validation"] = {k: v for k, v in metrics.items() if k != "test_samples"}
    return records, prefixes


def run_configuration(common, config, train, valid, device, raw, metrics, evaluate_only):
    settings = trajectory(common, config)
    run_id = settings["run_id"]
    target = config["epochs"]
    experiment_id = f"{run_id}-e{target}"
    folder = raw / run_id / "checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    outputs = metrics / "runs" / experiment_id
    outputs.mkdir(parents=True, exist_ok=True)
    factor = next((k for k in BASE if config[k] != BASE[k]), "reference")
    value = config.get(factor, "reference")
    loader = DataLoader(valid, batch_size=config["batch_size"], shuffle=False, num_workers=common["workers"],
                        pin_memory=device.type == "cuda")
    with FileLock(str(folder.parent / "run.lock"), timeout=0):
        write_json(outputs / "config.json", dict(trajectory=settings, evaluated_config=config,
                                                 experiment_id=experiment_id, parameter_name=factor,
                                                 parameter_value=value))
        for seed in SEEDS:
            members = folder / f"seed_{seed}"
            if not evaluate_only:
                members.mkdir(parents=True, exist_ok=True)
                for index in range(max(SIZES)):
                    path = members / f"member_{index + 1}.pth"
                    cfg = member_config(settings, seed, index)
                    fit_member(settings, cfg, train, device, path, path.with_suffix(".csv"), common["environment"],
                               target_epoch=target, milestones=settings["milestones"])
            records, scores = score_seed(settings, seed, target, members, loader, device)
            rows = []
            for size in SIZES:
                score = dict(scores[size])
                if score.pop("test_samples") != len(valid):
                    raise ValueError("Incomplete validation evaluation")
                rows.append(dict(experiment_id=experiment_id, parameter_name=factor, parameter_value=value,
                                 outer_seed=seed, member_seed_policy=common["member_seed_policy"],
                                 ensemble_size=size, **config, optimizer="Adam", validation_split_id=common["validation_split_id"],
                                 dataset_partition=common["dataset_partition"], device=str(device),
                                 validation_samples=len(valid), **score,
                                 training_loss=mean(r["train_loss"] for r in records[:size]),
                                 training_time_seconds=sum(r["seconds"] for r in records[:size]),
                                 optimizer_updates=size * target * math.ceil(len(train) / config["batch_size"])))
            write_json(outputs / f"seed_{seed}.json", dict(rows=rows, members=records))


def default_results_dir():
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        mac_results = RESULTS / "mac_m3_pro"
        if torch.backends.mps.is_available() and hasattr(torch.backends.mps, "get_name"):
            if torch.backends.mps.get_name() == "Apple M3 Pro":
                return mac_results
        elif (mac_results / "metrics/mnist/phase3_oat").is_dir():
            # Offline reporting can use this checkout's archive without Metal access.
            return mac_results
    return RESULTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "probe", "smoke", "train", "evaluate", "report"))
    parser.add_argument("--group", choices=tuple(GRID))
    parser.add_argument("--value", type=float)
    parser.add_argument("--results-dir", type=Path, default=default_results_dir())
    parser.add_argument("--data-root", type=Path, default=Config.data_root)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--smoke-results", action="store_true", help="Regenerate the smoke report only")
    parser.add_argument("--protocol-id", help="Select an archived protocol for offline reporting")
    args = parser.parse_args()
    if args.workers < 0 or (args.value is not None and args.action not in ("train", "evaluate", "plan")):
        parser.error("Use nonnegative workers and select values only for plan, train or evaluate")
    if args.action in ("train", "evaluate") and args.group is None:
        parser.error("Select an OAT group with --group")
    if args.action != "report" and (args.protocol_id or args.smoke_results):
        parser.error("--protocol-id and --smoke-results are reporting options")
    name = "phase3_oat_smoke" if args.action == "smoke" or args.smoke_results else "phase3_oat"
    raw, metrics, figures = (args.results_dir.resolve() / kind / "mnist" / name
                             for kind in ("raw", "metrics", "figures"))
    if args.action == "report":
        matches = sorted(p.parent for p in metrics.glob("*/protocol.json")
                         if args.protocol_id is None or p.parent.name == args.protocol_id)
        if len(matches) != 1:
            parser.error(f"Choose one --protocol-id from {[p.name for p in matches]}")
        export_report(matches[0], figures / matches[0].name, args.group)
        return
    group = args.group or "learning_rate"
    chosen = configurations(group, args.value)
    if args.action == "plan":
        print(json.dumps(dict(baseline=BASE, matrix=GRID, selected=chosen, seeds=SEEDS, prefixes=SIZES,
                              unique_member_trajectories=(1 if group == "epochs" else len(chosen)) * 15), indent=2))
        return
    device = configure_device(args.device)
    environment = print_environment(device)
    environment.update(platform=platform.platform(), machine=platform.machine())
    print(f"MPS available: {environment['mps_available']}")
    if device.type == "mps" and hasattr(torch.mps, "recommended_max_memory"):
        environment["recommended_working_set_bytes"] = torch.mps.recommended_max_memory()
        print(f"MPS recommended working set: {environment['recommended_working_set_bytes'] / 2**30:.2f} GiB")
    if device.type == "cpu" and args.action == "train":
        print("WARNING: full OAT training on CPU.", flush=True)
    train, valid, split, data_hash = validation_split(args.results_dir.resolve() / "raw/mnist/phase3_oat", device, args.data_root)
    smoke = args.action == "smoke"
    common = protocol(environment, split, data_hash, args.workers, smoke)
    key = identifier(common)
    metrics, raw, figures = metrics / key, raw / key, figures / key
    metrics.mkdir(parents=True, exist_ok=True)
    with FileLock(str(metrics / "protocol.lock")):
        write_json(metrics / "protocol.json", dict(protocol_id=key, protocol=common, baseline=BASE, matrix=GRID))
    probe_path = metrics / "lr_0.1_stability.json"
    needs_probe = any(c["learning_rate"] == 0.1 for c in chosen)
    if args.action == "probe" or (needs_probe and args.action == "train") or (
            needs_probe and args.action == "evaluate" and probe_path.exists()):
        evidence = stability_check(common, train, device, metrics)
        print(f"LR 0.1 stability: {evidence['status']} ({len(evidence['batches'])} steps); {metrics}", flush=True)
        if args.action == "probe":
            return
        if evidence["status"] != "passed":
            chosen = [c for c in chosen if c["learning_rate"] != 0.1]
            print(f"LR 0.1 excluded on this protocol: {evidence['reason']}", flush=True)
    if smoke:
        train, valid = Subset(train, range(200)), Subset(valid, range(100))
        chosen = [dict(BASE, epochs=1), dict(BASE, epochs=2)]
        group = "epochs"
    print(f"{len({trajectory(common, c)['run_id'] for c in chosen}) * 15} unique member trajectories "
          f"before checkpoint reuse. Outputs: {metrics}", flush=True)
    for config in chosen:
        try:
            run_configuration(common, config, train, valid, device, raw, metrics, args.action == "evaluate")
        except FloatingPointError as error:
            run_id = trajectory(common, config)["run_id"]
            directory = metrics / "runs" / f"{run_id}-e{config['epochs']}"
            write_json(directory / "numerical_failure.json", dict(config=config, reason=str(error),
                                                                  status="incomplete", protocol_id=key))
            print(f"Incomplete configuration {config}: {error}", flush=True)
    if any((metrics / "runs").glob("*/seed_2026.json")):
        export_report(metrics, figures, group)


if __name__ == "__main__":
    main()
