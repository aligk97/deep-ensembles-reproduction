"""Independent minibatch Adam training and resumable per-member checkpoints."""
import hashlib
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .losses import gaussian_nll, mse
from .models import make_model
from .utils import write_csv


def fgsm(model, x, y, epsilon):
    source = x.detach().clone().requires_grad_(True)
    clean = gaussian_nll(*model(source), y)
    grad_x, = torch.autograd.grad(clean, source)
    return (source + epsilon * grad_x.sign()).detach()


def optimization_step(model, optimizer, x, y, condition, epsilon, gradient_clip):
    adv_x = fgsm(model, x, y, epsilon) if condition == "nll_single_at" else None
    optimizer.zero_grad(set_to_none=True)
    clean = mse(model(x), y) if condition == "mse_ensemble_5" else gaussian_nll(*model(x), y)
    adv = gaussian_nll(*model(adv_x), y) if adv_x is not None else clean.new_zeros(())
    total = clean + adv
    total.backward()
    if gradient_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip, error_if_nonfinite=True)
    optimizer.step()
    return torch.stack((total.detach(), clean.detach(), adv.detach()))


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()
    if device == "cuda":
        torch.cuda.synchronize()


def select_device(requested, config, log):
    if requested == "cpu":
        return requested, {}
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was explicitly requested but is unavailable")
        return requested, {}
    if not torch.backends.mps.is_available():
        if requested == "mps":
            raise RuntimeError("MPS was explicitly requested but torch.backends.mps.is_available() is false")
        log.info("MPS unavailable; using CPU")
        return "cpu", {}

    def probe(device):
        x = torch.linspace(-4, 4, 5, device=device).reshape(-1, 1)
        model = make_model("nll_single_at", config).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
        start = perf_counter()
        for _ in range(20):
            losses = optimization_step(model, optimizer, x, x.pow(3), "nll_single_at", 0.08, None)
        synchronize(device)
        elapsed = perf_counter() - start
        if not torch.isfinite(losses).all().item():
            raise RuntimeError(f"{device} forward/backward probe returned non-finite loss")
        return elapsed

    try:
        timings = {device: probe(device) for device in ("mps", "cpu")}
    except (RuntimeError, NotImplementedError):
        log.exception("Device probe failed")
        if requested == "mps":
            raise
        return "cpu", {"mps_probe_failed": True}
    log.info("20-step AT probe in seconds: %s", timings)
    return "mps", timings


def state_digest(model):
    digest = hashlib.sha256()
    for parameter in model.parameters():
        digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def device_rng(device):
    if device == "mps":
        return torch.mps.get_rng_state()
    if device == "cuda":
        return torch.cuda.get_rng_state()
    return None


def train_member(directory: Path, condition, member, outer_seed, train, epsilon, config, digest,
                 device, log, diagnose_failure=False, checkpoint_context=None):
    model_path = directory / "models" / f"member_{member}.pt"
    history_path = directory / "histories" / f"member_{member}.csv"
    model_path.parent.mkdir(exist_ok=True)
    history_path.parent.mkdir(exist_ok=True)
    model_seed = outer_seed * 1000 + member
    shuffle_seed = model_seed + 10_000_000
    random.seed(model_seed)
    # Seed NumPy's legacy global RNG within its 32-bit range.
    np.random.seed(model_seed % 2**32)
    torch.random.default_generator.manual_seed(model_seed)
    if device == "mps":
        torch.mps.manual_seed(model_seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(model_seed)

    model = make_model(condition, config).to(device)
    initial_digest = state_digest(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    shuffle_rng = torch.Generator().manual_seed(shuffle_seed)
    settings = dict(condition=condition, member=member, outer_seed=outer_seed, model_seed=model_seed,
                    shuffle_seed=shuffle_seed, hidden_dim=config["hidden_dim"],
                    variance_floor=config["variance_floor"], config_hash=digest, device=device,
                    architecture=str(model), initial_state_sha256=initial_digest)
    if checkpoint_context is not None:
        settings["training_context"] = checkpoint_context
    history = []
    if model_path.exists():
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        for key in ("condition", "member", "outer_seed", "config_hash", "device"):
            if checkpoint[key] != settings[key]:
                raise ValueError(f"Checkpoint {model_path} has mismatched {key}")
        if checkpoint_context is not None and checkpoint.get("training_context") != checkpoint_context:
            raise ValueError(f"Checkpoint {model_path} has mismatched training context")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        shuffle_rng.set_state(checkpoint["shuffle_rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        random.setstate(checkpoint["python_rng_state"])
        np_state = checkpoint["numpy_rng_state"]
        np.random.set_state((np_state[0], np.asarray(np_state[1], dtype=np.uint32), *np_state[2:]))
        if device == "mps":
            torch.mps.set_rng_state(checkpoint["device_rng_state"])
        if device == "cuda":
            torch.cuda.set_rng_state(checkpoint["device_rng_state"])
        history = checkpoint["history"]
        if checkpoint["epoch"] != len(history) or len(history) > config["max_epochs"]:
            raise ValueError(f"Invalid checkpoint history: {model_path}")
        # The checkpoint is authoritative if interruption occurred before the CSV replace.
        write_csv(history_path, history)
        log.info("Resuming seed=%s %s member=%s from epoch=%s", outer_seed, condition, member, len(history))
    else:
        log.info("Starting seed=%s %s member=%s model_seed=%s device=%s",
                 outer_seed, condition, member, model_seed, device)
    loader = DataLoader(TensorDataset(train["x"].to(device), train["y_noisy"].to(device)),
                        batch_size=config["batch_size"], shuffle=config["shuffle"], generator=shuffle_rng)
    maximum = config["max_epochs"]
    weights = tuple(model.parameters())
    for epoch in range(len(history) + 1, maximum + 1):
        started = perf_counter()
        batch_losses = []
        for x, y in loader:
            loss = optimization_step(model, optimizer, x, y, condition, epsilon, config["gradient_clip"])
            batch_losses.append(loss * len(x))
        totals = (torch.stack(batch_losses).sum(dim=0) / len(loader.dataset)).cpu().tolist()
        finite_loss = bool(np.isfinite(totals).all())
        checkpoint_due = epoch % config["checkpoint_interval"] == 0 or epoch == maximum
        finite_parameters = not (diagnose_failure or checkpoint_due) or all(
            torch.isfinite(parameter).all().item() for parameter in weights)
        row = dict(epoch=epoch, total_loss=totals[0], clean_loss=totals[1],
                   adversarial_loss=totals[2] if condition == "nll_single_at" else None,
                   learning_rate=optimizer.param_groups[0]["lr"],
                   duration_seconds=perf_counter() - started, finite=finite_loss and finite_parameters)
        if checkpoint_context is not None:
            finite_gradients = all(parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
                                   for parameter in weights)
            row.update(global_optimizer_step=epoch * len(loader), samples_seen=epoch * len(loader.dataset),
                       finite_last_batch_gradients=finite_gradients)
            row["finite"] = row["finite"] and finite_gradients
        if not row["finite"] and diagnose_failure:
            diagnostics = directory / "diagnostics"
            diagnostics.mkdir(exist_ok=True)
            write_csv(diagnostics / f"member_{member}_loss_trace.csv", [*history, row])
            save_checkpoint(diagnostics / f"member_{member}_failed.pt", settings, model, optimizer,
                            shuffle_rng, history, device, completed=False, failed_epoch=epoch)
        if not finite_loss:
            raise FloatingPointError(f"Non-finite training loss at seed={outer_seed}, "
                                     f"condition={condition}, member={member}, epoch={epoch}: {totals}")
        if not finite_parameters:
            raise FloatingPointError(f"Non-finite parameters at seed={outer_seed}, "
                                     f"condition={condition}, member={member}, epoch={epoch}")
        if checkpoint_context is not None and not finite_gradients:
            raise FloatingPointError(f"Non-finite parameter gradients at seed={outer_seed}, "
                                     f"condition={condition}, member={member}, epoch={epoch}")
        history.append(row)
        if checkpoint_due:
            save_checkpoint(model_path, settings, model, optimizer, shuffle_rng, history,
                            device, completed=epoch == maximum)
            write_csv(history_path, history)
        if epoch % config["progress_interval"] == 0 or epoch == maximum:
            log.info("seed=%s %s member=%s epoch=%s/%s loss=%.6f",
                     outer_seed, condition, member, epoch, maximum, totals[0])
    return model.eval()


def save_checkpoint(path, settings, model, optimizer, shuffle_rng, history, device, completed, failed_epoch=None):
    np_state = np.random.get_state()
    checkpoint = dict(**settings, epoch=len(history), completed=completed, history=history,
                      model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                      torch_rng_state=torch.get_rng_state(), shuffle_rng_state=shuffle_rng.get_state(),
                      device_rng_state=device_rng(device), python_rng_state=random.getstate(),
                      numpy_rng_state=(np_state[0], np_state[1].tolist(), *np_state[2:]))
    if failed_epoch is not None:
        checkpoint["failed_epoch"] = failed_epoch
    if "training_context" in settings:
        checkpoint["global_optimizer_step"] = history[-1]["global_optimizer_step"] if history else 0
        checkpoint["samples_seen"] = history[-1]["samples_seen"] if history else 0
    temporary = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)
