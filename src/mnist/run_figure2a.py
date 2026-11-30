"""Train the fixed four-method MNIST experiment, then evaluate on the clean official test split."""

import argparse
from functools import partial
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from filelock import FileLock
import torch

from ..toy_regression.experiment_io import write_csv, write_json
from .check_architecture import print_environment
from .data import make_loader
from .ensemble import predict_log_probs, prefix_scores, summarize
from .experiment_config import Config, DEVICE_CHOICES, configure_device, set_seed
from .model import MNISTMLP
from .run_ensemble import Experiment, fit_member, identity, load_member
from .run_oat import default_results_dir

RUN = "mnist_final_figure2a"
METHODS = ("ensemble", "fgsm", "random", "mc_dropout")
SEEDS = Experiment.seeds
SIZES = Experiment.sizes
EPS = 0.01


def perturb(images, direction):
    return (images.detach() + EPS * direction.detach()).clamp(0, 1)


def paired_loss(model, images, labels, criterion, *, method):
    if method == "fgsm":
        images = images.detach().requires_grad_(True)
    clean = criterion(model(images), labels)
    if method == "fgsm":
        gradient, = torch.autograd.grad(clean, images, retain_graph=True, create_graph=False)
        direction = gradient.sign()
    elif method == "random":
        direction = torch.randint(0, 2, images.shape, device=images.device).to(images.dtype).mul_(2).sub_(1)
    else:
        raise ValueError(method)
    # Two forward passes update BatchNorm twice, once on each minibatch.
    return clean + criterion(model(perturb(images, direction)), labels)


def sample_config(method, seed, index, data_root):
    return Config(data_root=data_root, experiment_seed=seed, member_index=index,
                  batch_size=100, dropout_p=0.1 if method == "mc_dropout" else 0.0)


def data_digest(dataset):
    return sha256(dataset.data.numpy().tobytes() + dataset.targets.numpy().astype("<i8").tobytes()).hexdigest()


def method_settings(method, environment, train_hash):
    return dict(Experiment().settings(), run_id=RUN, method=method, epochs=20, dropout_p=0.1 if method == "mc_dropout" else 0.0,
                learning_rate=0.001, weight_decay=0.0, betas=[0.9, 0.999], adam_eps=1e-8, scheduler=None,
                perturbation=method if method in ("fgsm", "random") else None,
                perturbation_epsilon=EPS if method in ("fgsm", "random") else 0.0, clip_perturbed_inputs=[0, 1],
                batchnorm_order="Linear-BatchNorm-ReLU", train_sha256=train_hash, environment=environment)


def checked_state(path, expected, *, complete=False):
    state = load_member(path, expected, complete=complete)
    opt = state["optimizer_state_dict"]
    group, = opt["param_groups"]
    if (group["lr"], tuple(group["betas"]), group["eps"], group["weight_decay"], group["amsgrad"]) != (
            expected["learning_rate"], (0.9, 0.999), 1e-8, 0, False):
        raise ValueError(f"Unexpected Adam settings in {path}")
    if any(group.get(k) for k in ("maximize", "capturable", "differentiable", "decoupled_weight_decay")):
        raise ValueError(f"Unexpected Adam variant in {path}")
    epoch = state["epoch"]
    if not all(math.isfinite(r["train_loss"]) and r["seconds"] >= 0 for r in state["history"]):
        raise ValueError(f"Invalid training history in {path}")
    backend = state["environment"]["selected_device"]
    keys = ["torch_rng", "shuffle_rng"] + ([f"{backend}_rng"] if backend in ("mps", "cuda") else [])
    if any(not isinstance(state.get(k), torch.Tensor) or not state[k].numel() for k in keys):
        raise ValueError(f"Missing RNG state in {path}")
    if set(group["params"]) != set(opt["state"]):
        raise ValueError(f"Incomplete Adam state in {path}")
    for accum in opt["state"].values():
        if (accum["step"].item() != epoch * 600 or
            not all(accum[k].isfinite().all() for k in ("exp_avg", "exp_avg_sq"))):
            raise ValueError(f"Invalid Adam accumulator in {path}")
    return state


def adopt_standard(source, target, cfg, settings):
    if not source.is_file():
        return None
    try:
        state = checked_state(source, identity(Experiment().settings(), cfg), complete=True)
        if state["environment"] != settings["environment"]:
            raise ValueError("source runtime or backend differs")
        model = MNISTMLP()
        model.load_state_dict(state["model_state_dict"])
        torch.Generator().set_state(state["shuffle_rng"])
    except (ValueError, KeyError, RuntimeError) as exc:
        print(f"Fresh standard member for {target}: {exc}", flush=True)
        return None
    origin = dict(source=str(source), sha256=sha256(source.read_bytes()).hexdigest(), imported_epochs=state["epoch"])
    state["config"] = identity(settings, cfg)
    tmp = target.with_suffix(".tmp")
    torch.save(state, tmp)
    write_json(target.with_suffix(".origin.json"), origin)
    tmp.replace(target)
    return origin


def member_path(directory, method, seed, index):
    return directory / "checkpoints" / method / f"seed_{seed}" / f"member_{index + 1}.pth"


def train(settings, cfg, dataset, device, root, out):
    method = settings["method"]
    path = member_path(out, method, cfg.experiment_seed, cfg.member_index)
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = identity(settings, cfg)
    if path.exists():
        checked_state(path, expected)
    elif method == "ensemble":
        source = root / "raw/mnist/phase3_standard/checkpoints" / path.parent.name / path.name
        adopt_standard(source, path, cfg, settings)
    loss = partial(paired_loss, method=method) if method in ("fgsm", "random") else None
    history = out / "histories" / method / path.parent.name / path.with_suffix(".csv").name
    history.parent.mkdir(parents=True, exist_ok=True)
    fit_member(settings, cfg, dataset, device, path, history, settings["environment"], batch_loss=loss)


def score(settings, seed, loader, device, directory, data_root):
    method = settings["method"]
    mc = method == "mc_dropout"
    model = MNISTMLP(settings["dropout_p"]).to(device)
    training_times, inference_times, fingerprints = [], [], []
    def passes():
        for i in range(5):
            if i == 0 or not mc:
                cfg = sample_config(method, seed, i, data_root)
                state = checked_state(member_path(directory, method, seed, i), identity(settings, cfg), complete=True)
                model.load_state_dict(state["model_state_dict"])
                fingerprints.append(state["initial_weights_sha256"])
                training_times.append(sum(row["seconds"] for row in state["history"]))
                del state
            if mc and i == 0:
                set_seed(seed + 2_000_000_000)
            start = perf_counter()
            prediction = predict_log_probs(model, loader, device, mc_dropout=mc)
            inference_times.append(perf_counter() - start)
            yield prediction
    _, scores = prefix_scores(passes(), SIZES)
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("Repeated member initialization")
    rows = []
    for size in SIZES:
        if scores[size]["test_samples"] != 10_000:
            raise ValueError("Incomplete test set")
        rows.append(dict(method=method, experiment_seed=seed, ensemble_size=size, **scores[size],
                         training_seconds=sum(training_times[:size]), inference_seconds=sum(inference_times[:size])))
    return rows


def run(args):
    root = args.results_dir.resolve()
    out = root / RUN
    out.mkdir(parents=True, exist_ok=True)
    device = configure_device(args.device)
    env = print_environment(device)
    cfg = Config(data_root=args.data_root, download=args.download)
    with FileLock(str(out / "run.lock"), timeout=0):
        trainset = make_loader(cfg, device, train=True).dataset
        if len(trainset) != 60_000:
            raise ValueError("Incomplete official training set")
        digest = data_digest(trainset)
        settings = {m: method_settings(m, env, digest) for m in METHODS}
        if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != settings:
            raise ValueError("Use the same protocol and runtime to resume, or a separate results root")
        write_json(out / "config.json", settings)
        if not args.evaluate_only:
            for method in METHODS:
                print(f"Training {method}", flush=True)
                for seed in SEEDS:
                    for index in range(1 if method == "mc_dropout" else 5):
                        train(settings[method], sample_config(method, seed, index, args.data_root),
                              trainset, device, root, out)
        test = make_loader(cfg, device, train=False)
        if len(test.dataset) != 10_000:
            raise ValueError("Incomplete official test set")
        rows, aggregate = [], []
        for method in METHODS:
            method_rows = [row for seed in SEEDS for row in score(settings[method], seed, test, device, out, args.data_root)]
            rows.extend(method_rows)
            for summary in summarize(method_rows, SEEDS, SIZES):
                m = summary["ensemble_size"]
                for metric in ("training_seconds", "inference_seconds"):
                    vals = [r[metric] for r in method_rows if r["ensemble_size"] == m]
                    summary[metric+"_mean"], summary[metric+"_std"] = mean(vals), stdev(vals)
                aggregate.append(dict(method=method, **summary))
        write_csv(out / "per_seed.csv", rows)
        write_csv(out / "mean_std.csv", aggregate)
        from .figure2a_report import plot_results, write_summary
        plot_results(aggregate, out / "figures")
        write_summary(rows, aggregate, out)
        print(f"Completed {len(rows)} test rows: {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--data-root", type=Path, default=Config.data_root)
    parser.add_argument("--results-dir", type=Path, default=default_results_dir())
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    run(parser.parse_args())
