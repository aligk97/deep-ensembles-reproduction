from pathlib import Path

import pytest
import torch

from src.toy_regression.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return load_config(ROOT / "configs/toy_default.yaml")


@pytest.fixture(autouse=True, scope="session")
def cpu_threads():
    torch.set_num_threads(1)
