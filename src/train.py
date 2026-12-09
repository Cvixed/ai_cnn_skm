"""Training script for the hardware-constrained 4x4 Grayscale (pad=0) TinyCNN."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

# Ensure `python src/train.py` resolves `src.*` cleanly from any working directory
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import (
    CHECKPOINT_DIR,
    DATA_DIR,
    EXPECTED_PARAMS,
    IMG_SIZE,
    SEED,
    get_device,
    set_seed,
)
from src.dataset import get_dataloaders, int8_to_float_tensor
from src.model import TinyCNN, count_parameters, fold_batchnorm


@torch.no_grad()
def evaluate_loader(
    model: nn.Module, loader: torch.utils.data.DataLoader, device: torch.device
) -> tuple[float, float]:
    """Evaluate loss and accuracy on a PyTorch DataLoader."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item()) * y.size(0)
        preds = logits.argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += int(y.size(0))

    return total_loss / max(total, 1), correct / max(total, 1)


def train_model(
    epochs: int = 60,
    batch_size: int = 128,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    seed: int = SEED,
    data_dir: Path = DATA_DIR,
    checkpoint_dir: Path = CHECKPOINT_DIR,
    custom_dir: Path | None = None,
    download: bool = True,
) -> dict[str, object]:
    """Train TinyCNN(use_bn=True), fold BatchNorm, verify equivalence, and save checkpoints."""
    set_seed(seed)
    device = get_device()
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    source_desc = f"custom_dir={custom_dir}" if custom_dir is not None else f"CIFAR-10 ({data_dir})"
    print(
        f"[train] Model=TinyCNN (4x4 Grayscale, Conv1 3x3 pad=0) | "
        f"Source={source_desc} | Device={device} | Seed={seed} | Epochs={epochs}"
    )
    train_loader, val_loader, test_loader, splits = get_dataloaders(
        batch_size=batch_size,
        val_ratio=0.1,
        seed=seed,
        data_dir=data_dir,
        custom_dir=custom_dir,
        download=download,
    )
    print(
        f"[train] Split sizes -> train: {len(splits['train'][1])}, "
        f"val: {len(splits['val'][1])}, test: {len(splits['test'][1])}"
    )

    model = TinyCNN(use_bn=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val_acc = -1.0
    best_epoch = 0
    bn_ckpt_path = checkpoint_dir / "tiny_cnn_bn.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * y.size(0)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += int(y.size(0))

        scheduler.step()
        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc = evaluate_loader(model, val_loader, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "use_bn": True,
                    "img_size": IMG_SIZE,
                    "best_val_acc": best_val_acc,
                    "epoch": epoch,
                    "seed": seed,
                },
                bn_ckpt_path,
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% | "
                f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}%"
            )

    best_ckpt = torch.load(bn_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    folded_model = fold_batchnorm(model).eval()
    folded_params = count_parameters(folded_model)
    assert folded_params == EXPECTED_PARAMS, (
        f"Expected {EXPECTED_PARAMS} folded parameters, got {folded_params}"
    )

    x_val_t = int8_to_float_tensor(splits["val"][0], device=device)
    with torch.no_grad():
        logits_bn = model(x_val_t)
        logits_folded = folded_model(x_val_t)
        max_fold_diff = float((logits_bn - logits_folded).abs().max().item())

    if max_fold_diff >= 1e-5:
        raise RuntimeError(f"BatchNorm folding mismatch too large: {max_fold_diff:.3e}")

    _, test_acc = evaluate_loader(folded_model, test_loader, device)

    folded_ckpt_path = checkpoint_dir / "tiny_cnn_folded.pt"
    torch.save(
        {
            "model_state_dict": folded_model.state_dict(),
            "use_bn": False,
            "img_size": IMG_SIZE,
            "param_count": folded_params,
            "best_epoch": best_epoch,
            "best_val_acc": best_val_acc,
            "test_acc_fp32": test_acc,
            "max_fold_diff": max_fold_diff,
            "seed": seed,
        },
        folded_ckpt_path,
    )

    history_summary = {
        "img_size": IMG_SIZE,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_acc_fp32": test_acc,
        "max_fold_diff": max_fold_diff,
        "param_count": folded_params,
        "history": history,
    }
    with open(checkpoint_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history_summary, f, indent=2)

    print(
        f"[train] Done! Best epoch={best_epoch}, Val Acc={best_val_acc*100:.2f}%, "
        f"Test Acc (FP32)={test_acc*100:.2f}%, BN fold diff={max_fold_diff:.2e}, "
        f"Params={folded_params}"
    )
    return history_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train 4x4 Grayscale TinyCNN (Conv1 3x3 pad=0 -> Flatten -> FC1)."
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--custom-dir",
        type=Path,
        default=None,
        help="Optional path to custom image folder with cat/, dog/, deer/, horse/ subfolders.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not download CIFAR-10 automatically if missing locally.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        custom_dir=args.custom_dir,
        download=not args.no_download,
    )
