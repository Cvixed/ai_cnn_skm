"""Standalone benchmark models separated from the Golden CNN (pad=0) RTL pipeline.

Includes the 3 comparison architectures for 4x4 Grayscale (0-padding):
  - cnn_wide  : Conv2d(1->16, 3x3, pad=0) -> Flatten(64)  -> Linear(64->4)  [420 params, 832 MACs]
  - cnn_2x2   : Conv2d(1->16, 2x2, pad=0) -> Flatten(144) -> Linear(144->4) [660 params, 1,152 MACs]
  - mlp_2layer: Flatten(16) -> Linear(16->32) + ReLU      -> Linear(32->4)  [676 params, 640 MACs]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import CHECKPOINT_DIR, DATA_DIR, IMG_SIZE, NUM_CLASSES, SEED, get_device, set_seed
from src.dataset import get_dataloaders
from src.evaluate_metrics import compute_classification_metrics, format_metrics_report
from src.model import count_parameters


class WideCNN3x3(nn.Module):
    """4x4 Grayscale CNN with 16 3x3 filters (pad=0) -> Flatten(64) -> Linear(64->4)."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=0, bias=True)
        self.bn1 = nn.BatchNorm2d(16)
        self.fc1 = nn.Linear(16 * 2 * 2, num_classes, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        return self.fc1(x.flatten(start_dim=1))


class FineSpatialCNN2x2(nn.Module):
    """4x4 Grayscale CNN with 16 2x2 filters (pad=0) -> 3x3x16 (144) -> Linear(144->4)."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=2, stride=1, padding=0, bias=True)
        self.bn1 = nn.BatchNorm2d(16)
        self.fc1 = nn.Linear(16 * 3 * 3, num_classes, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        return self.fc1(x.flatten(start_dim=1))


class MLP2Layer(nn.Module):
    """2-Layer MLP: Flatten(16) -> Linear(16->32) + BN + ReLU -> Linear(32->4)."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.fc1 = nn.Linear(IMG_SIZE * IMG_SIZE, 32, bias=True)
        self.bn1 = nn.BatchNorm1d(32)
        self.fc2 = nn.Linear(32, num_classes, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.fc1(x.flatten(start_dim=1))))
        return self.fc2(h)


ALT_ARCHITECTURES: dict[str, dict[str, Any]] = {
    "cnn_wide": {"cls": WideCNN3x3, "macs": 832, "desc": "Wide 3x3 CNN (1->16, pad=0)"},
    "cnn_2x2": {"cls": FineSpatialCNN2x2, "macs": 1152, "desc": "Fine-Spatial 2x2 CNN (1->16, pad=0)"},
    "mlp_2layer": {"cls": MLP2Layer, "macs": 640, "desc": "2-Layer MLP (16->32->4)"},
}


def build_alternative_model(arch: str) -> nn.Module:
    """Instantiate one of the 3 separated benchmark models."""
    if arch not in ALT_ARCHITECTURES:
        raise ValueError(f"Unknown arch '{arch}'; choose from {list(ALT_ARCHITECTURES)}")
    return ALT_ARCHITECTURES[arch]["cls"]()


@torch.no_grad()
def _collect_preds(
    model: nn.Module, loader: torch.utils.data.DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    ys: list[np.ndarray] = []
    preds: list[np.ndarray] = []
    for x, y in loader:
        logits = model(x.to(device))
        loss = criterion(logits, y.to(device))
        total_loss += float(loss.item()) * y.size(0)
        ys.append(y.numpy())
        preds.append(logits.argmax(dim=1).cpu().numpy())
    y_all = np.concatenate(ys)
    p_all = np.concatenate(preds)
    return y_all, p_all, total_loss / max(len(y_all), 1)


def train_and_evaluate_alternative(
    arch: str,
    epochs: int = 60,
    batch_size: int = 128,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    seed: int = SEED,
    data_dir: Path = DATA_DIR,
    custom_dir: Path | None = None,
    download: bool = True,
) -> dict[str, Any]:
    """Train and evaluate a separated benchmark model without touching GoldenCNN or exports/."""
    set_seed(seed)
    device = get_device()
    out_dir = CHECKPOINT_DIR / "alternatives"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, _ = get_dataloaders(
        batch_size=batch_size,
        val_ratio=0.1,
        seed=seed,
        data_dir=data_dir,
        custom_dir=custom_dir,
        download=download,
    )

    model = build_alternative_model(arch).to(device)
    param_count = count_parameters(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_epoch = 0
    ckpt_path = out_dir / f"{arch}.pt"

    print(f"[alt] Training {arch} ({ALT_ARCHITECTURES[arch]['desc']}) | Params={param_count}")
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()

        yv, pv, _ = _collect_preds(model, val_loader, device)
        val_acc = float(np.mean(yv == pv))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save({"model_state_dict": model.state_dict(), "arch": arch}, ckpt_path)

        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(f"  Epoch {epoch:03d}/{epochs:03d} | val_acc={val_acc*100:.2f}%")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    y_test, p_test, _ = _collect_preds(model, test_loader, device)
    metrics = compute_classification_metrics(y_test, p_test)
    print(format_metrics_report(f"Alternative Model ({arch})", metrics))

    return {
        "arch": arch,
        "description": ALT_ARCHITECTURES[arch]["desc"],
        "params": param_count,
        "macs": ALT_ARCHITECTURES[arch]["macs"],
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "metrics": metrics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train & evaluate separated alternative models (cnn_wide, cnn_2x2, mlp_2layer)."
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=[*ALT_ARCHITECTURES.keys(), "all"],
        default="all",
        help="Which alternative model to run (default: all).",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--custom-dir", type=Path, default=None)
    parser.add_argument("--no-download", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    targets = list(ALT_ARCHITECTURES.keys()) if args.arch == "all" else [args.arch]
    results = {}
    for target in targets:
        results[target] = train_and_evaluate_alternative(
            arch=target,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            custom_dir=args.custom_dir,
            download=not args.no_download,
        )
    summary_path = CHECKPOINT_DIR / "alternatives" / "benchmark_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[alt] Saved alternative benchmark summary to {summary_path}")
