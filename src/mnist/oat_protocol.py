"""Fixed OAT matrix, persisted validation split and train-only stability probe."""

from hashlib import sha256
from itertools import islice
import json
import math
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from filelock import FileLock
from torch.utils.data import DataLoader, Subset

from ..toy_regression.experiment_io import write_json
from .data import make_loader
from .experiment_config import Config
from .run_ensemble import Experiment
from .select_epochs import EpochConfig, training_partition
from .train_baseline import init_model

BASE = dict(learning_rate=0.001, batch_size=100, epochs=10, weight_decay=0.0)
GRID = dict(learning_rate=(0.0003, 0.001, 0.003, 0.01, 0.1), batch_size=(64, 100, 128, 256),
            epochs=(5, 10, 20, 30), weight_decay=(0.0, 1e-5, 1e-4))
SEEDS = Experiment.seeds
SIZES = Experiment.sizes
SPLIT_SEED = 42
POLICY = "model_seed = 1000 * outer_seed + zero_based_member; shuffle_seed = model_seed + 10^12"


def identifier(mapping):
    return sha256(json.dumps(mapping, sort_keys=True, allow_nan=False).encode()).hexdigest()[:24]


def configurations(group, requested=None):
    if requested is not None and requested not in GRID[group]:
        raise ValueError(f"Valid {group} values are {GRID[group]}")
    return [{**BASE, group: value} for value in GRID[group] if requested is None or value == requested]


def validation_split(raw, device, data_root):
    cfg = EpochConfig(data_root=data_root, split_seed=SPLIT_SEED)
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / "split_indices.npz"
    manifest = raw / "split.json"
    with FileLock(str(raw / "split.lock")):
        if path.exists() and manifest.exists():
            with np.load(path, allow_pickle=False) as saved:
                train_ids, valid_ids = saved["train"], saved["validation"]
            dataset = make_loader(cfg, device, train=True).dataset
        else:
            # Also repairs an interrupted first write by regenerating the deterministic split.
            train_loader, _, train_ids, valid_ids = training_partition(cfg, device)
            dataset = train_loader.dataset.dataset
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    if not (np.array_equal(saved["train"], train_ids) and np.array_equal(saved["validation"], valid_ids)):
                        raise ValueError("Archived MNIST indices differ from the seeded split")
            else:
                temporary = path.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, train=train_ids, validation=valid_ids)
                temporary.replace(path)
        indices = np.concatenate((train_ids, valid_ids)).astype("<i8")
        if (len(dataset) != 60_000 or len(train_ids) != 54_000 or len(valid_ids) != 6_000
                or not np.array_equal(np.sort(indices), np.arange(60_000))):
            raise ValueError("Invalid MNIST train/validation partition")
        digest = sha256(indices.tobytes()).hexdigest()
        split_record = dict(seed=SPLIT_SEED, sha256=digest, train=54_000, validation=6_000)
        if manifest.exists() and json.loads(manifest.read_text()) != split_record:
            raise ValueError("Persisted validation partition checksum or seed differs")
        if not manifest.exists():
            write_json(manifest, split_record)
    content = sha256(dataset.data.numpy().tobytes() + dataset.targets.numpy().astype("<i8").tobytes()).hexdigest()
    return Subset(dataset, train_ids.tolist()), Subset(dataset, valid_ids.tolist()), digest, content


def protocol(environment, split, data_hash, workers, smoke):
    from torchvision import __version__ as vision_version
    _, optimizer = init_model(Config(), torch.device("cpu"), BASE["learning_rate"])
    adam = dict(optimizer.defaults)
    # Use JSON-native types so checkpoint identities survive a manifest round trip.
    adam["betas"] = list(adam["betas"])
    return dict(schema=1, method="standard_deep_ensemble", dataset="torchvision.datasets.MNIST(train=True)",
                dataset_sha256=data_hash, validation_split_id=split, split_seed=SPLIT_SEED,
                dataset_partition="smoke_validation" if smoke else "validation",
                train_samples=200 if smoke else 54_000, validation_samples=100 if smoke else 6_000,
                preprocessing="ToTensor [0,1]", architecture="784-(200 BN ReLU)x3-10",
                dropout_p=0.0, loss="CrossEntropyLoss", optimizer="Adam", adam_defaults=adam,
                scheduler=None, adversarial_training=False, gradient_clipping=None, shuffle=True,
                workers=workers, outer_seeds=list(SEEDS), ensemble_sizes=list(SIZES), member_seed_policy=POLICY,
                deterministic=True, smoke=smoke, device=environment["selected_device"],
                environment=environment, torchvision_version=str(vision_version))


def trajectory(common, config):
    # The baseline is one extendible trajectory. Its snapshots serve all three primary groups.
    shared = all(config[k] == BASE[k] for k in ("learning_rate", "batch_size", "weight_decay"))
    milestones = (1, 2) if common["smoke"] else GRID["epochs"] if shared else (10,)
    factors = {k: config[k] for k in ("learning_rate", "batch_size", "weight_decay")}
    factor = next((k for k in factors if factors[k] != BASE[k]), "epochs")
    settings = dict(**common, **factors, epochs=max(milestones), milestones=list(milestones),
                    trajectory_parameter=factor, trajectory_values=list(milestones) if shared else [factors[factor]])
    settings["run_id"] = "oat-" + identifier(settings)
    return settings


def stability_check(common, train, device, directory):
    """One member, 100 batches. Persist the criterion and numerical observations."""
    path = directory / "lr_0.1_stability.json"
    with FileLock(str(directory / "probe.lock")):
        if path.exists():
            previous = json.loads(path.read_text())
            if previous["protocol_id"] != identifier(common):
                raise ValueError("Stability record belongs to another protocol")
            return previous
        cfg = Config(batch_size=100, experiment_seed=42, member_index=0)
        model, optimizer = init_model(cfg, device, 0.1)
        loader = DataLoader(train, batch_size=cfg.batch_size, shuffle=True, num_workers=common["workers"],
                            generator=torch.Generator().manual_seed(cfg.seeds[1]), pin_memory=device.type == "cuda")
        notes = dict(protocol_id=identifier(common), learning_rate=0.1, batch_size=100, seed=42,
                     model_seed=cfg.seeds[0], shuffle_seed=cfg.seeds[1], budget_batches=100,
                     partition="training", device=str(device), validation_split_id=common["validation_split_id"],
                     criterion="100 finite losses, gradient L2 norms and post-step weights; "
                               "last 20 mean cross-entropies below first 20", batches=[])
        start = perf_counter()
        model.train()
        try:
            for step, (images, labels) in enumerate(islice(loader, 100), 1):
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(model(images.to(device)), labels.to(device))
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"Nonfinite loss at step {step}")
                loss.backward()
                norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in model.parameters()])).item()
                if not math.isfinite(norm):
                    raise FloatingPointError(f"Nonfinite gradient norm at step {step}")
                optimizer.step()
                if not torch.stack([p.isfinite().all() for p in model.parameters()]).all().item():
                    raise FloatingPointError(f"Nonfinite weights after step {step}")
                notes["batches"].append(dict(step=step, loss=loss.item(), grad_norm=norm))
            losses = [r["loss"] for r in notes["batches"]]
            if len(losses) != 100:
                raise ValueError("Stability probe requires 100 batches")
            first, last = mean(losses[:20]), mean(losses[-20:])
            notes.update(first20_mean=first, last20_mean=last)
            if last >= first:
                raise FloatingPointError("Last loss window did not improve")
            notes["status"] = "passed"
        except FloatingPointError as error:
            notes.update(status="unstable", reason=str(error))
        notes["seconds"] = perf_counter() - start
        write_json(path, notes)
        return notes
