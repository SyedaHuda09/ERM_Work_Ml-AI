"""Small PyTorch MLP for a synthetic binary-classification demo."""
import torch
from torch import nn


class RiskMLP(nn.Module):
    def __init__(self, input_features: int = 5, hidden_features: int = 16) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_features, hidden_features),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)
