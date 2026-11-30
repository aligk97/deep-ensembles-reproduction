"""Read-only access to the completed V1 reference and paired NPZ splits."""
from hashlib import file_digest
from pathlib import Path
import shutil

import torch

from .utils import config_hash, load_config, read_json, write_json
from .verify import load_npz

BASELINE_ID = "20261118_010343_f310f644"
SEEDS = (42, 123, 2026)
SPLITS = ("train", "test_in", "test_ood", "grid")
ARMS = {
    "v2_lr_only": (0.1, 5),
    "v2_batch_only": (0.001, 100),
    "v2_paper_default_probe": (0.1, 100),
}
SNAPSHOT = ("manifest.json", "validation.json", "config_resolved.yaml", "provenance.md",
            "aggregate/metrics_by_seed.csv", "aggregate/report_table.csv")
BASELINE_ROOT = Path(__file__).resolve().parents[2] / "results/toy_regression"


def resolve_recorded_baseline(run, manifest):
    recorded = Path(manifest["baseline_path"])
    run_id = manifest["baseline_run_id"]
    candidates = (recorded, run.parent.parent / "toy_regression" / run_id, BASELINE_ROOT / run_id)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    raise FileNotFoundError(f"V1 archive {run_id} not found at: {', '.join(map(str, candidates))}")


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def archive_hashes(path):
    return {file.relative_to(path).as_posix(): sha256(file)
            for file in sorted(path.rglob("*")) if file.is_file()}


def reference_config(path):
    if not path.is_dir():
        raise ValueError(f"V1 baseline directory missing: {path}")
    config = load_config(path / "config_resolved.yaml")
    manifest = read_json(path / "manifest.json")
    validation = read_json(path / "validation.json")
    expected = dict(experiment="toy_regression_figure1", smoke=False, outer_seeds=list(SEEDS),
                    train_size=20, train_x_min=-4.0, train_x_max=4.0, noise_std=3.0, hidden_dim=100,
                    ensemble_size=5, optimizer="adam", learning_rate=.001, batch_size=5,
                    max_epochs=3000, shuffle=True, weight_decay=0.0, variance_floor=1e-6,
                    fgsm_epsilon_fraction=.01, n_test_in=2000, n_test_ood=2000, plot_min=-6.0,
                    plot_max=6.0, plot_points=601, plot_sigma_multiplier=3.0, gradient_clip=None)
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"V1 config does not match the full reference recipe: {path}")
    if (manifest["status"] != "completed" or manifest["smoke"] is not False
            or manifest["run_id"] != path.name or manifest["config_hash"] != config_hash(config)
            or validation["config_hash"] != manifest["config_hash"]
            or not validation["validated"] or validation["smoke"] is not False
            or validation["seeds"] != list(SEEDS) or validation["trainings"] != 36
            or validation["epochs_per_training"] != 3000):
        raise ValueError(f"V1 manifest or validation failed the full-run checks: {path}")
    for relative in SNAPSHOT:
        if not (path / relative).is_file():
            raise ValueError(f"V1 reference artifact missing: {path / relative}")
    return config


def discover_baseline(root, log=print):
    candidates = []
    for manifest in sorted(root.glob("*/manifest.json")):
        try:
            reference_config(manifest.parent)
        except (OSError, ValueError, KeyError) as exc:
            log(f"Rejected {manifest.parent.name}: {exc}")
        else:
            log(f"Matched {manifest.parent.name}: completed full V1, three seeds and 36 models")
            candidates.append(manifest.parent)
    if len(candidates) != 1:
        raise ValueError(f"Expected one matching V1 archive, found {len(candidates)} under {root}")
    return candidates[0]


def arm_configs(baseline_config, config_dir, device):
    configs = {}
    for arm, settings in ARMS.items():
        overrides = load_config(config_dir / f"toy_{arm}.yaml")
        expected = dict(zip(("learning_rate", "batch_size"), settings))
        if overrides != expected:
            raise ValueError(f"{arm} must contain exactly {expected}, got {overrides}")
        configs[arm] = {**baseline_config, **overrides, "experiment": arm, "device": device}
    return configs


def snapshot_reference(source, target):
    target.mkdir()
    hashes = archive_hashes(source)
    for relative in SNAPSHOT:
        original, copy = source / relative, target / Path(relative).name
        shutil.copyfile(original, copy)
        if hashes[relative] != sha256(copy):
            raise ValueError(f"Snapshot hash mismatch: {relative}")
    write_json(target / "reference_hashes.json", {"baseline_run": str(source), "sha256": hashes})
    return hashes


def load_paired_data(source, target, seed, hashes, *, copy_missing=True):
    splits = {}
    relative = Path(f"seed_{seed}/data")
    if target is not None and copy_missing:
        target.mkdir(parents=True, exist_ok=True)
    for filename in [*(f"{name}.npz" for name in SPLITS), "generation.json"]:
        path = source / relative / filename
        expected = hashes.get((relative / filename).as_posix())
        if expected is None or sha256(path) != expected:
            raise ValueError(f"V1 source data missing or hash mismatch: {path}")
        if target is not None:
            copy = target / filename
            if not copy.exists() and copy_missing:
                temporary = copy.with_suffix(copy.suffix + ".tmp")
                shutil.copyfile(path, temporary)
                temporary.replace(copy)
            if sha256(copy) != expected:
                raise ValueError(f"Copied data hash mismatch: {copy}")
            path = copy
        if path.suffix == ".npz":
            splits[path.stem] = {key: torch.from_numpy(array)
                                 for key, array in load_npz(path).items()}
    return splits
