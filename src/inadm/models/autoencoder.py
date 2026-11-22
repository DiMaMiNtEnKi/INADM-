"""Train a CPU autoencoder with batch-wise CSR conversion."""

import math
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch import nn

from inadm.features.preprocessing import PreparedSplit


class Autoencoder(nn.Module):
    """Symmetric MLP with a linear bottleneck and reconstruction output."""

    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...], latent_dim: int):
        super().__init__()
        widths = (input_dim, *hidden_dims, latent_dim)
        if any(width < 1 for width in widths):
            raise ValueError("Autoencoder layer widths must be positive.")
        self.encoder = self._network(widths)
        self.decoder = self._network(widths[::-1])

    @staticmethod
    def _network(widths: tuple[int, ...]) -> nn.Sequential:
        layers = []
        for index, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(inputs, outputs))
            if index < len(widths) - 2:
                layers.append(nn.ReLU())
        return nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(values))


@dataclass(frozen=True)
class TrainingConfig:
    hidden_dims: tuple[int, ...] = (64, 32)
    latent_dim: int = 8
    learning_rate: float = 0.001
    epochs: int = 30
    batch_size: int = 256
    patience: int = 5
    random_state: int = 42


@dataclass(frozen=True)
class TrainingHistory:
    train_loss: list[float]
    validation_loss: list[float]
    best_epoch: int


def _batches(matrix: csr_matrix, rows: np.ndarray, size: int) -> Iterator[torch.Tensor]:
    for start in range(0, len(rows), size):
        batch = matrix[rows[start:start + size]].toarray().astype(np.float32, copy=False)
        yield torch.from_numpy(batch)


def reconstruction_errors(
    model: Autoencoder,
    matrix: csr_matrix,
    batch_size: int,
    *,
    rows: np.ndarray | None = None,
) -> np.ndarray:
    """Return row-wise MSE in the requested row order using CPU batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if rows is None:
        rows = np.arange(matrix.shape[0])
    errors = np.empty(len(rows), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for index, batch in enumerate(_batches(matrix, rows, batch_size)):
            start = index * batch_size
            errors[start:start + len(batch)] = (model(batch) - batch).square().mean(dim=1).numpy()
    if not np.isfinite(errors).all():
        raise ValueError("Non-finite Autoencoder reconstruction errors.")
    return errors


def fit_autoencoder(
    train: PreparedSplit,
    validation: PreparedSplit,
    config: TrainingConfig = TrainingConfig(),
) -> tuple[Autoencoder, TrainingHistory]:
    """Fit on normal train rows and restore the best normal-validation checkpoint."""
    if min(config.epochs, config.batch_size, config.patience) < 1:
        raise ValueError("epochs, batch_size, and patience must be positive.")
    if not math.isfinite(config.learning_rate) or config.learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive.")
    train_rows = np.flatnonzero(train.labels.to_numpy() == 0)
    validation_rows = np.flatnonzero(validation.labels.to_numpy() == 0)
    if not len(train_rows) or not len(validation_rows):
        raise ValueError("Train and validation both need normal records (label=0).")

    rng = np.random.default_rng(config.random_state)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.random_state)
        model = Autoencoder(train.features.shape[1], config.hidden_dims, config.latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.MSELoss()
    train_loss, validation_loss = [], []
    best_loss = math.inf
    best_epoch = 0
    best_state = None

    for epoch in range(1, config.epochs + 1):
        model.train()
        loss_sum = 0.0
        for batch in _batches(train.features, rng.permutation(train_rows), config.batch_size):
            optimizer.zero_grad()
            loss = criterion(model(batch), batch)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)

        train_loss.append(loss_sum / len(train_rows))
        if not math.isfinite(train_loss[-1]):
            raise ValueError("Non-finite Autoencoder training loss.")
        loss = float(reconstruction_errors(
            model, validation.features, config.batch_size, rows=validation_rows
        ).mean(dtype=np.float64))
        validation_loss.append(loss)
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best_state = deepcopy(model.state_dict())
        elif epoch - best_epoch >= config.patience:
            break

    model.load_state_dict(best_state)
    return model, TrainingHistory(train_loss, validation_loss, best_epoch)
