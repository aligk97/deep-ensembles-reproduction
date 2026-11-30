"""Figure 1 regressors with default PyTorch initialization."""
from torch import nn
from torch.nn import functional as F


class MSERegressor(nn.Module):
    def __init__(self, hidden_dim=100):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, x):
        return self.layers(x)


class GaussianRegressor(nn.Module):
    def __init__(self, hidden_dim=100, variance_floor=1e-6):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 2))
        self.variance_floor = variance_floor

    def forward(self, x):
        raw = self.layers(x)
        return raw[:, :1], F.softplus(raw[:, 1:2]) + self.variance_floor


CONDITIONS = {
    "mse_ensemble_5": "MSE ensemble (5)",
    "nll_single": "Single NLL",
    "nll_single_at": "Single NLL + AT",
    "nll_ensemble_5": "NLL ensemble (5)",
}


def member_count(condition, config):
    return config["ensemble_size"] if "_ensemble_" in condition else 1


def make_model(condition, config):
    if condition == "mse_ensemble_5":
        return MSERegressor(config["hidden_dim"])
    return GaussianRegressor(config["hidden_dim"], config["variance_floor"])
