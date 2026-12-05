"""Training and evaluation utilities in pure PyTorch + scikit-learn + matplotlib."""

from __future__ import annotations

import os
import time
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch import nn


def try_gpu(i: int = 0) -> torch.device:
    """Return cuda:i if available, otherwise cpu."""
    if torch.cuda.device_count() >= i + 1:
        return torch.device(f"cuda:{i}")
    return torch.device("cpu")


def evaluate_accuracy(
    net: nn.Module,
    data_iter: torch.utils.data.DataLoader,
    device: torch.device | None = None,
) -> float:
    """Compute classification accuracy on a DataLoader."""
    if isinstance(net, nn.Module):
        net.eval()
        if device is None:
            device = next(iter(net.parameters())).device

    correct = 0
    total = 0
    with torch.no_grad():
        for X, y in data_iter:
            X = [x.to(device) for x in X] if isinstance(X, list) else X.to(device)
            y = y.to(device)
            preds = net(X).argmax(dim=1)
            correct += int((preds == y).sum().item())
            total += int(y.numel())
    return correct / total if total > 0 else 0.0


def _save_training_plot(history: dict[int, list[float]], plot_path: str) -> None:
    epochs = sorted(history.keys())
    train_losses = [history[e][0] for e in epochs]
    train_accs = [history[e][1] for e in epochs]
    val_accs = [history[e][2] for e in epochs]

    os.makedirs(os.path.dirname(plot_path) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, train_losses, label="train loss")
    ax.plot(epochs, train_accs, "--", label="train acc")
    ax.plot(epochs, val_accs, "-.", label="val acc")
    ax.set_xlabel("epoch")
    ax.set_xlim(1, max(epochs))
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)


def train(
    net: nn.Module,
    train_iter: torch.utils.data.DataLoader,
    val_iter: torch.utils.data.DataLoader,
    num_epochs: int,
    lr: float,
    class_weights: Sequence[float] | np.ndarray | None = None,
    device: torch.device | None = None,
    seed: int = 67,
    plot_path: str | None = None,
) -> dict[int, list[float]]:
    """Train a CNN using Xavier initialization, Adam, and optional weighted CrossEntropyLoss."""
    if device is None:
        device = try_gpu()

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    def init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.xavier_uniform_(m.weight)

    net.apply(init_weights)
    print(f"training on {device}")
    net.to(device)

    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    if class_weights is not None:
        w = torch.tensor(class_weights, dtype=torch.float32).to(device)
        loss_fn = nn.CrossEntropyLoss(weight=w)
    else:
        loss_fn = nn.CrossEntropyLoss()

    history: dict[int, list[float]] = {}
    total_examples = 0
    total_time = 0.0
    train_l = 0.0
    train_acc = 0.0
    val_acc = 0.0

    for epoch in range(num_epochs):
        net.train()
        loss_sum = 0.0
        correct = 0
        count = 0

        for X, y in train_iter:
            t0 = time.perf_counter()
            optimizer.zero_grad()
            X, y = X.to(device), y.to(device)
            y_hat = net(X)
            l = loss_fn(y_hat, y)
            l.backward()
            optimizer.step()
            total_time += time.perf_counter() - t0

            with torch.no_grad():
                bs = int(X.shape[0])
                loss_sum += float(l.item()) * bs
                correct += int((y_hat.argmax(dim=1) == y).sum().item())
                count += bs

        total_examples += count
        train_l = loss_sum / count
        train_acc = correct / count
        val_acc = evaluate_accuracy(net, val_iter, device=device)

        history[epoch + 1] = [
            round(float(train_l), 3),
            round(float(train_acc), 3),
            round(float(val_acc), 3),
        ]
        print(
            f"Epoch {epoch + 1:02d}/{num_epochs:02d} | "
            f"loss {train_l:.3f} | train acc {train_acc:.3f} | val acc {val_acc:.3f}"
        )

    print(f"loss {train_l:.3f}, train acc {train_acc:.3f}, val acc {val_acc:.3f}")
    if total_time > 0:
        print(f"{total_examples / total_time:.1f} examples/sec on {device}")

    if plot_path and history:
        _save_training_plot(history, plot_path)

    return history


def evaluate_test(
    net: nn.Module,
    test_iter: torch.utils.data.DataLoader,
    class_names: Sequence[str],
    title: str = "Confusion Matrix",
    device: torch.device | None = None,
    figsize: tuple[int, int] = (7, 6),
    save_path: str | None = None,
) -> tuple[float, float]:
    """Evaluate a trained model on test_iter and optionally save the confusion matrix plot."""
    if device is None:
        device = try_gpu()

    net.eval()
    net.to(device)
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for X, y in test_iter:
            X = X.to(device)
            preds = net(X).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(y.numpy().tolist())

    acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro"))

    print(f"=== {title} ===")
    print(f"Test Accuracy: {acc:.4f} | Test Macro-F1: {macro_f1:.4f}\n")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=3))

    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=figsize)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45)
    ax.set_title(title)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close(fig)

    return round(acc, 4), round(macro_f1, 4)
