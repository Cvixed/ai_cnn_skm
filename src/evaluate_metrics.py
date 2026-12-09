"""Compute and display detailed classification metrics (TP, FP, FN, TN, Actual Positive, Precision, Recall, F1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import CHECKPOINT_DIR, CLASS_NAMES, DATA_DIR, DEFAULT_ARCH, MODEL_ARCHS, SEED
from src.dataset import int8_to_float_tensor, load_cifar4_splits
from src.model import TinyCNN
from src.quantize import quantize_and_calibrate


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str] = CLASS_NAMES,
) -> dict[str, Any]:
    """Compute confusion matrix and per-class TP, FP, FN, TN, Actual Positive, Precision, Recall, F1."""
    num_classes = len(class_names)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    total = int(cm.sum())

    per_class: dict[str, dict[str, Any]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(total - tp - fn - fp)

        actual_pos = tp + fn
        actual_neg = fp + tn
        pred_pos = tp + fp

        precision = (tp / pred_pos) if pred_pos > 0 else 0.0
        recall = (tp / actual_pos) if actual_pos > 0 else 0.0
        specificity = (tn / actual_neg) if actual_neg > 0 else 0.0
        fpr = (fp / actual_neg) if actual_neg > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        one_vs_rest_acc = ((tp + tn) / total) if total > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

        per_class[name] = {
            "actual_positive": actual_pos,
            "actual_negative": actual_neg,
            "predicted_positive": pred_pos,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": float(precision),
            "recall": float(recall),
            "specificity": float(specificity),
            "fpr": float(fpr),
            "f1_score": float(f1),
            "accuracy": float(one_vs_rest_acc),
        }

    overall_acc = float(np.trace(cm) / max(total, 1))
    return {
        "total_samples": total,
        "overall_accuracy": overall_acc,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def format_metrics_report(title: str, metrics: dict[str, Any], class_names: list[str] = CLASS_NAMES) -> str:
    """Format confusion matrix and TP/FP/FN/TN metrics as a readable terminal table."""
    lines: list[str] = [
        f"=== {title} (N={metrics['total_samples']}, Acc={metrics['overall_accuracy']*100:.2f}%, Macro-F1={metrics['macro_f1']*100:.2f}%) ===",
        "",
        "Per-Class Breakdown:",
        f"{'Class':<8} {'ActPos':>7} {'TP':>6} {'FP':>6} {'FN':>6} {'TN':>6} {'PredPos':>8} {'Prec%':>7} {'Rec%':>7} {'FPR%':>7} {'F1%':>7}",
        "-" * 86,
    ]
    for name in class_names:
        m = metrics["per_class"][name]
        lines.append(
            f"{name:<8} {m['actual_positive']:>7d} {m['tp']:>6d} {m['fp']:>6d} "
            f"{m['fn']:>6d} {m['tn']:>6d} {m['predicted_positive']:>8d} "
            f"{m['precision']*100:>6.2f}% {m['recall']*100:>6.2f}% "
            f"{m['fpr']*100:>6.2f}% {m['f1_score']*100:>6.2f}%"
        )

    lines.append("")
    lines.append("Confusion Matrix (rows = Actual, cols = Predicted):")
    header = "Actual\\Pred " + " ".join(f"{name:>7}" for name in class_names)
    lines.append(header)
    cm = metrics["confusion_matrix"]
    for i, name in enumerate(class_names):
        row_str = " ".join(f"{int(v):>7d}" for v in cm[i])
        lines.append(f"{name:<11} {row_str}")
    return "\n".join(lines)


def evaluate_from_checkpoint(
    checkpoint_path: Path = CHECKPOINT_DIR / "tiny_cnn_folded.pt",
    data_dir: Path = DATA_DIR,
    custom_dir: Path | None = None,
    download: bool = False,
    seed: int = SEED,
    arch: str | None = None,
) -> dict[str, Any]:
    """Evaluate trained checkpoint (FP32 + INT8 GoldenCNN) on the test split."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    resolved_arch = str(arch if arch is not None else ckpt.get("arch", DEFAULT_ARCH))
    model = TinyCNN(arch=resolved_arch, use_bn=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    splits = load_cifar4_splits(
        data_dir=data_dir,
        val_ratio=0.1,
        seed=seed,
        custom_dir=custom_dir,
        download=download,
    )
    x_val, y_val = splits["val"]
    x_test, y_test = splits["test"]

    qdata = quantize_and_calibrate(model, x_val, y_val)
    with torch.no_grad():
        fp32_preds = np.argmax(model(int8_to_float_tensor(x_test)).numpy(), axis=1)
    int8_preds = qdata.golden.forward_batch(x_test)["preds"]

    return {
        "arch": resolved_arch,
        "fp32": compute_classification_metrics(y_test, fp32_preds),
        "int8": compute_classification_metrics(y_test, int8_preds),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Display Actual Positive, TP, FP, FN, TN, Precision, Recall, F1, and Confusion Matrix."
    )
    parser.add_argument(
        "--from-json",
        type=Path,
        default=None,
        help="Read precomputed metrics from exports/model_params.json instead of running inference.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT_DIR / "tiny_cnn_folded.pt",
        help="Path to folded FP32 checkpoint (used when --from-json is not set).",
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=list(MODEL_ARCHS),
        default=None,
        help="Optional override for model arch (auto-detected from checkpoint if omitted).",
    )
    parser.add_argument(
        "--custom-dir",
        type=Path,
        default=None,
        help="Optional path to custom image folder with cat/, dog/, deer/, horse/ subfolders.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow downloading CIFAR-10 if missing locally.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.from_json is not None:
        params = json.loads(args.from_json.read_text(encoding="utf-8"))
        eval_sec = params["evaluation"]
        if "classification_metrics" in eval_sec:
            cm_data = eval_sec["classification_metrics"]
            print(format_metrics_report("FP32 Model (Test Split)", cm_data["fp32"]))
            print()
            print(format_metrics_report("INT8 Golden Model (Test Split)", cm_data["int8"]))
        else:
            raise KeyError(
                "classification_metrics not found in JSON; re-run export_artifacts.py or omit --from-json."
            )
    else:
        results = evaluate_from_checkpoint(
            checkpoint_path=args.checkpoint,
            custom_dir=args.custom_dir,
            download=args.download,
            arch=args.arch,
        )
        print(format_metrics_report(f"FP32 Model ({results['arch']})", results["fp32"]))
        print()
        print(format_metrics_report(f"INT8 Golden Model ({results['arch']})", results["int8"]))
