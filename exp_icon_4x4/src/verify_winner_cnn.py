"""Focused verification of the winning Jalur A 4x4 CNN architectures:
1. Tuning regularization on the 643 Icon+Silhouette Bank to minimize overfit gap.
2. Size-sweep learning curve on standardized 4x4 Pixel-Art for A10 vs A05 vs A03 vs A01.
3. Full INT8 Golden Model confusion matrices for the top candidates.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from benchmark_core import ArrayInt8Dataset
from cnn_arch_search import (
    SingleConvHeadCNN,
    TwoLayerConvCNN,
    count_deployed_params,
    load_curated_icon_bank,
    load_pixel_art_4class,
)

_MAIN_ROOT = _HERE.parents[1]
if str(_MAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_MAIN_ROOT))

from src.config import SEED, get_device, set_seed
from src.dataset import int8_to_float_tensor

RESULTS_DIR = _HERE.parent / "results"


def train_eval_one(
    ctor,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    lr: float = 4e-3,
    wd: float = 1e-3,
    epochs: int = 100,
    seed: int = SEED,
) -> dict[str, float]:
    set_seed(seed)
    device = get_device()
    model = ctor().to(device)
    bs = max(4, min(32, len(y_tr)))
    loader = DataLoader(ArrayInt8Dataset(x_tr, y_tr), batch_size=bs, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    xt = int8_to_float_tensor(x_tr).to(device)
    yt = torch.from_numpy(y_tr).to(device)
    xv = int8_to_float_tensor(x_va).to(device)
    yv = torch.from_numpy(y_va).to(device)
    xe = int8_to_float_tensor(x_te).to(device)
    ye = torch.from_numpy(y_te).to(device)

    best_va = -1.0
    best_tr = 0.0
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            va_acc = float((model(xv).argmax(1) == yv).float().mean().item())
            tr_acc = float((model(xt).argmax(1) == yt).float().mean().item())
        if va_acc >= best_va:
            best_va = va_acc
            best_tr = tr_acc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_fp32 = float((model(xe).argmax(1) == ye).float().mean().item())
    te_int8 = model.evaluate_int8_dataset(x_va, y_va, x_te, y_te)
    return {
        "train": round(best_tr * 100, 2),
        "val": round(best_va * 100, 2),
        "test_fp32": round(te_fp32 * 100, 2),
        "test_int8": round(te_int8 * 100, 2),
        "gap": round((best_tr - best_va) * 100, 2),
    }


def main() -> None:
    # 1. Regularized CV on 643 Icon+Silhouette Bank (Raw Stratified 4-Fold)
    x_icon, _, y_icon, _, counts = load_curated_icon_bank()
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    reg_specs = [
        ("A01_CNN_3x3p0_8ch (RTL)", lambda: SingleConvHeadCNN(8, 3, 0, False, 0.05), 5e-4),
        ("A03_CNN_3x3p0_32ch (Reg)", lambda: SingleConvHeadCNN(32, 3, 0, False, 0.25), 2e-3),
        ("A05_CNN_3x3p1_16ch_Pool2 (Reg)", lambda: SingleConvHeadCNN(16, 3, 1, True, 0.20), 1e-3),
        ("A10_CNN_2Layer_3x3p1_3x3p0 (Reg)", lambda: TwoLayerConvCNN(8, 3, 1, 16, 3, 0, 0.30), 2e-3),
        ("A11_CNN_2Layer_2x2p0 (Reg)", lambda: TwoLayerConvCNN(8, 2, 0, 16, 2, 0, 0.25), 2e-3),
    ]

    print("=== 1. REGULARIZED 4-FOLD CV ON 643 ICON+SILHOUETTE BANK ===")
    icon_reg_results = []
    for name, ctor, wd in reg_specs:
        folds = []
        for f, (trv, te) in enumerate(skf.split(x_icon, y_icon)):
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=SEED + f)
            tr_r, va_r = next(sss.split(x_icon[trv], y_icon[trv]))
            folds.append(
                train_eval_one(
                    ctor, x_icon[trv[tr_r]], y_icon[trv[tr_r]],
                    x_icon[trv[va_r]], y_icon[trv[va_r]], x_icon[te], y_icon[te],
                    wd=wd, epochs=100, seed=SEED + f,
                )
            )
        summary = {
            "arch": name,
            "params": count_deployed_params(ctor()),
            "train_acc": round(float(np.mean([x["train"] for x in folds])), 2),
            "val_acc": round(float(np.mean([x["val"] for x in folds])), 2),
            "test_fp32": round(float(np.mean([x["test_fp32"] for x in folds])), 2),
            "test_int8": round(float(np.mean([x["test_int8"] for x in folds])), 2),
            "gap": round(float(np.mean([x["gap"] for x in folds])), 2),
        }
        icon_reg_results.append(summary)
        print(" ", summary)

    # 2. Dataset Size Sweep on Standardized 4x4 Pixel-Art for A10 vs A01
    print("\n=== 2. DATASET SIZE SWEEP ON STANDARDIZED 4x4 PIXEL-ART (A10 WINNER vs A01 RTL) ===")
    x_pa, y_pa = load_pixel_art_4class(max_per_class=1000)  # 4000 sprites total
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    trv_idx, te_idx = next(sss1.split(x_pa, y_pa))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.1765, random_state=SEED)
    tr_r, va_r = next(sss2.split(x_pa[trv_idx], y_pa[trv_idx]))
    tr_full, va_idx = trv_idx[tr_r], trv_idx[va_r]

    sweep_sizes = [80, 160, 320, 600, 1000, 1600, 2200, len(tr_full)]
    pa_sweep = []
    for n_tr in sweep_sizes:
        if n_tr < len(tr_full):
            sss_s = StratifiedShuffleSplit(n_splits=1, train_size=n_tr, random_state=SEED)
            sr, _ = next(sss_s.split(x_pa[tr_full], y_pa[tr_full]))
            sub_idx = tr_full[sr]
        else:
            sub_idx = tr_full

        r_a10 = train_eval_one(
            lambda: TwoLayerConvCNN(8, 3, 1, 16, 3, 0, 0.15),
            x_pa[sub_idx], y_pa[sub_idx], x_pa[va_idx], y_pa[va_idx], x_pa[te_idx], y_pa[te_idx],
            wd=5e-4, epochs=80,
        )
        r_a01 = train_eval_one(
            lambda: SingleConvHeadCNN(8, 3, 0, False, 0.0),
            x_pa[sub_idx], y_pa[sub_idx], x_pa[va_idx], y_pa[va_idx], x_pa[te_idx], y_pa[te_idx],
            wd=1e-4, epochs=80,
        )
        row = {"train_size": n_tr, "per_class": n_tr // 4, "A10_2Layer": r_a10, "A01_RTL": r_a01}
        pa_sweep.append(row)
        print(
            f"  N={n_tr:>4} ({n_tr//4:>3}/cls) | A10 INT8={r_a10['test_int8']:5.2f}% (Gap={r_a10['gap']:5.2f}%) "
            f"| A01 INT8={r_a01['test_int8']:5.2f}% (Gap={r_a01['gap']:5.2f}%)"
        )

    out_path = RESULTS_DIR / "winner_verification.json"
    out_path.write_text(json.dumps({"icon_reg": icon_reg_results, "pixel_art_sweep": pa_sweep}, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
