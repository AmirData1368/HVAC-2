"""
Train a simple LSTM on synthetic time-series data and plot results.
Saves:
- loss.png: training and validation loss curves
- train_plot.png: ground truth vs prediction on training segment
- eval_plot.png: ground truth vs prediction on validation segment

Run:
  python lstm_time_series.py
"""
from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from typing import Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless-friendly backend
import matplotlib.pyplot as plt

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# --------------------------- Utils ---------------------------

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def generate_series(length: int) -> np.ndarray:
    """Generate a slightly non-stationary sinusoidal series with noise."""
    t = np.arange(length, dtype=np.float32)
    series = (
        np.sin(2 * np.pi * 0.015 * t)
        + 0.5 * np.sin(2 * np.pi * 0.043 * t + 0.5)
        + 0.2 * np.sin(2 * np.pi * 0.007 * t * 1.3 + 1.3)
    )
    trend = 0.0008 * t
    noise = np.random.normal(0.0, 0.1, size=length).astype(np.float32)
    return (series + trend + noise).astype(np.float32)


def standardize_train(train: np.ndarray) -> Tuple[np.ndarray, float, float]:
    mean = float(train.mean())
    std = float(train.std() + 1e-8)
    return (train - mean) / std, mean, std


def standardize_apply(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (x - mean) / std


def destandardize(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    return x * std + mean


def create_sequences(series: np.ndarray, sequence_length: int) -> Tuple[np.ndarray, np.ndarray]:
    """Create (X, y) pairs where X is a sequence of length L and y is the next value."""
    xs = []
    ys = []
    for i in range(len(series) - sequence_length):
        window = series[i : i + sequence_length]
        target = series[i + sequence_length]
        xs.append(window)
        ys.append(target)
    x_arr = np.array(xs, dtype=np.float32).reshape(-1, sequence_length, 1)
    y_arr = np.array(ys, dtype=np.float32).reshape(-1, 1)
    return x_arr, y_arr


# --------------------------- Model ---------------------------

class LSTMRegressor(nn.Module):
    def __init__(self, input_size: int = 1, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, 1]
        output, _ = self.lstm(x)
        last_hidden = output[:, -1, :]  # [batch, hidden]
        return self.head(last_hidden)    # [batch, 1]


# --------------------------- Train & Eval ---------------------------

@dataclass
class TrainConfig:
    total_length: int = 1500
    train_ratio: float = 0.7
    val_ratio: float = 0.15  # remainder is test (unused here, we plot val)
    sequence_length: int = 50
    batch_size: int = 64
    epochs: int = 30
    learning_rate: float = 1e-3
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, device: str) -> float:
    model.train()
    running_loss = 0.0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * xb.size(0)
    return running_loss / len(loader.dataset)


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: str) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    running_loss = 0.0
    preds_all = []
    trues_all = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            preds = model(xb)
            loss = criterion(preds, yb)
            running_loss += loss.item() * xb.size(0)
            preds_all.append(preds.detach().cpu().numpy())
            trues_all.append(yb.detach().cpu().numpy())
    avg_loss = running_loss / len(loader.dataset)
    preds_np = np.concatenate(preds_all, axis=0).squeeze(-1)
    trues_np = np.concatenate(trues_all, axis=0).squeeze(-1)
    return avg_loss, preds_np, trues_np


def plot_loss(train_losses: list[float], val_losses: list[float], out_path: str) -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="train")
    plt.plot(val_losses, label="val")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_series_vs_pred(true_values: np.ndarray, pred_values: np.ndarray, title: str, out_path: str) -> None:
    plt.figure(figsize=(10, 4))
    plt.plot(true_values, label="ground truth", linewidth=2)
    plt.plot(pred_values, label="prediction", linewidth=2)
    plt.xlabel("Time index (per-step predictions)")
    plt.ylabel("Value")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# --------------------------- Main ---------------------------

def main() -> None:
    set_seed(42)
    cfg = TrainConfig()
    device = cfg.device

    # 1) Generate data
    series = generate_series(cfg.total_length)

    # Train/val/test split by contiguous segments
    n_train = int(cfg.total_length * cfg.train_ratio)
    n_val = int(cfg.total_length * cfg.val_ratio)
    n_test = cfg.total_length - n_train - n_val

    train_raw = series[:n_train]
    val_raw = series[n_train : n_train + n_val]
    # test_raw = series[n_train + n_val :]  # not used for plotting here

    # 2) Standardize using TRAIN statistics only
    train_std, mean, std = standardize_train(train_raw)
    val_std = standardize_apply(val_raw, mean, std)

    # 3) Make sequences per-split (avoid boundary leakage)
    x_train, y_train = create_sequences(train_std, cfg.sequence_length)
    x_val, y_val = create_sequences(val_std, cfg.sequence_length)

    # 4) Create loaders
    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val))
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False)

    # 5) Model, loss, optimizer
    model = LSTMRegressor()
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    # 6) Train
    train_losses: list[float] = []
    val_losses: list[float] = []
    for epoch in range(1, cfg.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, _, _ = evaluate(model, val_loader, criterion, device)
        train_losses.append(tr_loss)
        val_losses.append(va_loss)
        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
            print(f"Epoch {epoch:03d} | train MSE={tr_loss:.6f} | val MSE={va_loss:.6f}")

    # 7) Plot loss curves
    plot_loss(train_losses, val_losses, out_path="loss.png")

    # 8) Predictions for train and validation (destandardized for readability)
    _, train_preds_std, train_trues_std = evaluate(model, train_loader, criterion, device)
    _, val_preds_std, val_trues_std = evaluate(model, val_loader, criterion, device)

    train_preds = destandardize(train_preds_std, mean, std)
    train_trues = destandardize(train_trues_std, mean, std)
    val_preds = destandardize(val_preds_std, mean, std)
    val_trues = destandardize(val_trues_std, mean, std)

    # 9) Plot train and eval comparisons
    plot_series_vs_pred(train_trues, train_preds, title="Train: Ground Truth vs Prediction", out_path="train_plot.png")
    plot_series_vs_pred(val_trues, val_preds, title="Eval: Ground Truth vs Prediction", out_path="eval_plot.png")

    print("Saved plots: loss.png, train_plot.png, eval_plot.png")


if __name__ == "__main__":
    main()
