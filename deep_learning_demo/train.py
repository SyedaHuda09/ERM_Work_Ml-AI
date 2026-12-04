"""Train a small MLP on generated data; no external dataset is required."""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import RiskMLP


def make_data(n_samples: int = 1000, seed: int = 42):
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(n_samples, 5, generator=generator)
    weights = torch.tensor([0.8, -0.5, 0.6, 1.0, -0.7])
    logits = features @ weights + 0.25 * torch.randn(n_samples, generator=generator)
    labels = (logits > 0).float()
    return features, labels


def main() -> None:
    torch.manual_seed(42)
    X, y = make_data()
    split = int(0.8 * len(X))
    train_data = TensorDataset(X[:split], y[:split])
    test_X, test_y = X[split:], y[split:]
    loader = DataLoader(train_data, batch_size=32, shuffle=True)

    model = RiskMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(20):
        model.train()
        total_loss = 0.0
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_X)

        if (epoch + 1) % 5 == 0:
            print(f"epoch={epoch + 1:02d} loss={total_loss / split:.4f}")

    model.eval()
    with torch.no_grad():
        probabilities = torch.sigmoid(model(test_X))
        predictions = (probabilities >= 0.5).float()
        accuracy = (predictions == test_y).float().mean().item()
    print(f"holdout_accuracy={accuracy:.3f}")


if __name__ == "__main__":
    main()
