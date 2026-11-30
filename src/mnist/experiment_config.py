"""Configuration and reproducible seeds for the MNIST architecture check."""

from dataclasses import dataclass
from pathlib import Path

import torch

from ..toy_regression.experiment_io import configure_torch, seed_all as set_seed
from ..toy_regression.train_v1_v2_models import member_seeds


DEVICE_CHOICES = ("auto", "cpu", "cuda", "mps")


def configure_device(requested, deterministic=True):
    if requested == "auto" and not torch.cuda.is_available() and torch.backends.mps.is_available():
        requested = "mps"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable in this Python session")
    return configure_torch(requested, deterministic)


def accelerator_rng(device):
    return {
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "mps_rng": torch.mps.get_rng_state() if device.type == "mps" else None,
    }


def restore_accelerator_rng(state, device):
    # Older CPU and CUDA checkpoints only contain cuda_rng.
    for backend in ("cuda", "mps"):
        rng = state.get(f"{backend}_rng")
        if (rng is not None) != (device.type == backend):
            raise ValueError("Resume on the original device type to restore its RNG state")
    if device.type == "mps":
        torch.mps.set_rng_state(state["mps_rng"])
    elif device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], device)


@dataclass(frozen=True)
class Config:
    data_root: Path = Path(__file__).resolve().parents[2] / "data"
    batch_size: int = 100
    experiment_seed: int = 42
    member_index: int = 0
    dropout_p: float = 0.0
    download: bool = True
    device: str = "auto"

    def __post_init__(self):
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not 0 <= self.dropout_p < 1:
            raise ValueError("dropout_p must be in [0, 1)")
        if not 0 <= self.experiment_seed < 1_000_000_000:
            raise ValueError("experiment_seed must be in [0, 1e9)")
        if not 0 <= self.member_index < 1000:
            raise ValueError("member_index must be in [0, 1000) for the repository seed scheme")
        if self.device not in DEVICE_CHOICES:
            raise ValueError("device must be auto, cpu, cuda or mps")

    @property
    def seeds(self) -> tuple[int, int]:
        """The initialization and shuffle seeds for this zero-based member."""
        return member_seeds(self.experiment_seed, self.member_index)
