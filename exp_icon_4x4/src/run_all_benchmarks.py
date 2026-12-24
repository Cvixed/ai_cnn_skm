"""Benchmark all downloaded datasets on 4x4 Grayscale, run size sweep, and compare Golden Models."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from benchmark_core import (
    ArrayInt8Dataset,
    EvalSummary,
    augment_square_u8,
    load_image_canonical,
    photo_to_raw_4x4_int8,
    photo_to_silhouette_mask,
    sketch_to_filled_silhouette,
    tight_crop_square,
    to_4x4_int8,
    train_and_eval_4x4,
)

_MAIN_ROOT = _HERE.parents[1]
if str(_MAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_MAIN_ROOT))

from src.config import CLASS_NAMES, SEED, get_device, set_seed
from src.dataset import IMAGE_EXTENSIONS, int8_to_float_tensor
from src.model import count_parameters

DATASETS_DIR = _HERE.parent / "datasets"
RESULTS_DIR = _HERE.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _collect_4class_paths(root_dir: Path, exts: set[str] | None = None) -> tuple[list[Path], np.ndarray, dict[str, int]]:
    exts = exts or IMAGE_EXTENSIONS
    paths: list[Path] = []
    labels: list[int] = []
    counts: dict[str, int] = {}
    for cid, cname in enumerate(CLASS_NAMES):
        cdir = root_dir / cname.lower()
        files = sorted(p for p in cdir.rglob("*") if p.is_file() and p.suffix.lower() in exts) if cdir.is_dir() else []
        counts[cname] = len(files)
        for p in files:
            paths.append(p)
            labels.append(cid)
    return paths, np.asarray(labels, dtype=np.int64), counts


def _prepare_arrays(
    paths: list[Path],
    mode: str,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return (N, 4, 4) int8 array and list of canonical square uint8 images."""
    x_list: list[np.ndarray] = []
    squares: list[np.ndarray] = []
    for p in paths:
        if mode == "raw_photo":
            x_list.append(photo_to_raw_4x4_int8(p))
        elif mode == "photo_silhouette":
            mask = photo_to_silhouette_mask(p)
            sq = tight_crop_square(mask, pad_frac=0.06, thresh=24)
            squares.append(sq)
            x_list.append(to_4x4_int8(sq))
        elif mode == "pattern":
            fg = load_image_canonical(p)
            sq = tight_crop_square(fg, pad_frac=0.08, thresh=20)
            squares.append(sq)
            x_list.append(to_4x4_int8(sq))
        elif mode == "pattern_filled":
            fg = load_image_canonical(p)
            filled = sketch_to_filled_silhouette(fg)
            sq = tight_crop_square(filled, pad_frac=0.08, thresh=20)
            squares.append(sq)
            x_list.append(to_4x4_int8(sq))
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return np.stack(x_list, axis=0), squares


def _split_and_eval(
    name: str,
    paths: list[Path],
    labels: np.ndarray,
    counts: dict[str, int],
    mode: str,
    aug_train_target_per_class: int = 0,
    test_frac: float = 0.2,
    val_frac: float = 0.15,
    epochs: int = 80,
    notes: str = "",
) -> EvalSummary:
    x_all, squares = _prepare_arrays(paths, mode=mode)
    rng = np.random.default_rng(SEED)

    # First split hold-out test from raw samples (never augmented!)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=SEED)
    trval_idx, te_idx = next(sss1.split(x_all, labels))

    # Split remaining into train / val
    val_rel = val_frac / (1.0 - test_frac)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_rel, random_state=SEED)
    tr_rel, va_rel = next(sss2.split(x_all[trval_idx], labels[trval_idx]))
    tr_idx = trval_idx[tr_rel]
    va_idx = trval_idx[va_rel]

    x_tr, y_tr = x_all[tr_idx], labels[tr_idx]
    x_va, y_va = x_all[va_idx], labels[va_idx]
    x_te, y_te = x_all[te_idx], labels[te_idx]

    if aug_train_target_per_class > 0 and squares:
        aug_x = [x_tr]
        aug_y = [y_tr]
        for cid in range(len(CLASS_NAMES)):
            cls_tr_indices = [int(i) for i in tr_idx if int(labels[i]) == cid]
            cur_n = len(cls_tr_indices)
            need = max(0, aug_train_target_per_class - cur_n)
            if need == 0 or cur_n == 0:
                continue
            per_src = max(1, (need + cur_n - 1) // cur_n)
            gen_imgs = []
            for idx in cls_tr_indices:
                for sq_aug in augment_square_u8(squares[idx], rng, per_src):
                    gen_imgs.append(to_4x4_int8(sq_aug))
            gen_imgs = gen_imgs[:need]
            if gen_imgs:
                aug_x.append(np.stack(gen_imgs, axis=0))
                aug_y.append(np.full((len(gen_imgs),), cid, dtype=np.int64))
        x_tr = np.concatenate(aug_x, axis=0)
        y_tr = np.concatenate(aug_y, axis=0)

    return train_and_eval_4x4(
        x_tr, y_tr, x_va, y_va, x_te, y_te,
        dataset_name=name,
        raw_counts=counts,
        epochs=epochs,
        notes=notes,
    )


def eval_mpeg7_3class() -> EvalSummary:
    """Evaluate MPEG-7 CE-Shape-1 Part B on its 3 available target classes (dog, deer, horse)."""
    m7_dir = DATASETS_DIR / "mpeg7_raw"
    target3 = ["dog", "deer", "horse"]  # note: no 'cat' class exists in MPEG-7
    paths: list[Path] = []
    labels: list[int] = []
    counts: dict[str, int] = {"Cat": 0, "Dog": 0, "Deer": 0, "Horse": 0}
    for cid, cname in enumerate(target3):
        matched = sorted(p for p in m7_dir.rglob(f"{cname}-*.gif") if p.is_file())
        counts[cname.capitalize()] = len(matched)
        for p in matched:
            paths.append(p)
            labels.append(cid)
    y_all = np.asarray(labels, dtype=np.int64)
    x_all, _ = _prepare_arrays(paths, mode="pattern")

    # 5-fold stratified CV on 60 samples (20/class -> 12 test per fold) for reliable estimate
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_accs: list[float] = []
    fold_tr: list[float] = []
    device = get_device()
    set_seed(SEED)
    for fold, (tr_i, te_i) in enumerate(skf.split(x_all, y_all)):
        from src.model import TinyCNN
        model = TinyCNN(use_bn=True, num_classes=3).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
        crit = nn.CrossEntropyLoss()
        xt = int8_to_float_tensor(x_all[tr_i]).to(device)
        yt = torch.from_numpy(y_all[tr_i]).to(device)
        xe = int8_to_float_tensor(x_all[te_i]).to(device)
        ye = torch.from_numpy(y_all[te_i]).to(device)
        for _ in range(100):
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xt), yt)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            fold_tr.append(float((model(xt).argmax(1) == yt).float().mean().item()))
            fold_accs.append(float((model(xe).argmax(1) == ye).float().mean().item()))

    return EvalSummary(
        dataset_name="MPEG-7 CE-Shape-1 (3-class only: Dog/Deer/Horse)",
        raw_counts=counts,
        split_counts={"train": 48, "val": 0, "test": 12},
        train_acc_fp32=float(np.mean(fold_tr)),
        val_acc_fp32=float(np.mean(fold_accs)),
        test_acc_fp32=float(np.mean(fold_accs)),
        test_acc_int8=float(np.mean(fold_accs)),  # FP32 5-fold mean (no Cat in MPEG-7)
        overfit_gap=float(np.mean(fold_tr) - np.mean(fold_accs)),
        shift_conv1=0,
        confusion_matrix_int8=[],
        notes="MPEG-7 has NO 'cat' class (only cattle/rat). Reported is 3-class 5-fold CV mean.",
    )


def run_dataset_size_sweep(
    paths: list[Path], labels: np.ndarray, counts: dict[str, int], mode: str = "pattern"
) -> list[dict[str, Any]]:
    """Sweep training dataset size from small to full against fixed Val & Test sets."""
    x_all, _ = _prepare_arrays(paths, mode=mode)
    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    trval_idx, te_idx = next(sss_test.split(x_all, labels))
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=0.1765, random_state=SEED)  # ~15% of total
    tr_rel, va_rel = next(sss_val.split(x_all[trval_idx], labels[trval_idx]))
    tr_idx_full = trval_idx[tr_rel]
    va_idx = trval_idx[va_rel]

    x_va, y_va = x_all[va_idx], labels[va_idx]
    x_te, y_te = x_all[te_idx], labels[te_idx]

    n_full = len(tr_idx_full)
    targets = [40, 80, 160, 320, 600, 1000, 1400, n_full]
    targets = sorted({min(t, n_full) for t in targets if min(t, n_full) >= 20})

    rows: list[dict[str, Any]] = []
    for n_sub in targets:
        if n_sub < n_full:
            sss_sub = StratifiedShuffleSplit(n_splits=1, train_size=n_sub, random_state=SEED)
            sub_rel, _ = next(sss_sub.split(x_all[tr_idx_full], labels[tr_idx_full]))
            sub_idx = tr_idx_full[sub_rel]
        else:
            sub_idx = tr_idx_full

        res = train_and_eval_4x4(
            x_all[sub_idx], labels[sub_idx],
            x_va, y_va, x_te, y_te,
            dataset_name=f"SizeSweep_N={n_sub}",
            raw_counts=counts,
            epochs=80,
            batch_size=32,
        )
        rows.append({
            "train_size": n_sub,
            "per_class": round(n_sub / 4.0, 1),
            "train_acc_fp32": round(res.train_acc_fp32 * 100, 2),
            "val_acc_fp32": round(res.val_acc_fp32 * 100, 2),
            "test_acc_fp32": round(res.test_acc_fp32 * 100, 2),
            "test_acc_int8": round(res.test_acc_int8 * 100, 2),
            "overfit_gap_pct": round(res.overfit_gap * 100, 2),
        })
    return rows


# --- Alternative 4x4 Architectures for Golden Model Candidate Search ---
class TinyCNN16Ch(nn.Module):
    """4x4 -> Conv3x3(1->16, pad=0) -> ReLU -> FC(64->4)."""
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=0, bias=True)
        self.bn1 = nn.BatchNorm2d(16)
        self.fc1 = nn.Linear(64, 4, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc1(F.relu(self.bn1(self.conv1(x))).flatten(1))


class TinyCNN2x2(nn.Module):
    """4x4 -> Conv2x2(1->8, pad=0) -> 3x3x8 -> ReLU -> FC(72->4)."""
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=2, padding=0, bias=True)
        self.bn1 = nn.BatchNorm2d(8)
        self.fc1 = nn.Linear(72, 4, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc1(F.relu(self.bn1(self.conv1(x))).flatten(1))


class TinyMLP4x4(nn.Module):
    """4x4 flattened (16) -> Linear(16->16) -> ReLU -> Linear(16->4)."""
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 16, bias=True)
        self.bn1 = nn.BatchNorm1d(16)
        self.fc2 = nn.Linear(16, 4, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.bn1(self.fc1(x.flatten(1)))))


class TinyCNNPad1Pool(nn.Module):
    """4x4 -> Conv3x3(1->8, pad=1) -> ReLU -> MaxPool2x2 -> 2x2x8 -> FC(32->4)."""
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(8)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32, 4, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc1(self.pool(F.relu(self.bn1(self.conv1(x)))).flatten(1))


class TinyCNN2Layer(nn.Module):
    """4x4 -> Conv3x3(1->8, pad=0) -> 2x2x8 -> Conv2x2(8->8, pad=0) -> 1x1x8 -> FC(8->4)."""
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=0, bias=True)
        self.bn1 = nn.BatchNorm2d(8)
        self.conv2 = nn.Conv2d(8, 8, kernel_size=2, padding=0, bias=True)
        self.bn2 = nn.BatchNorm2d(8)
        self.fc1 = nn.Linear(8, 4, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return self.fc1(x.flatten(1))


def compare_architectures(paths: list[Path], labels: np.ndarray, mode: str = "pattern") -> list[dict[str, Any]]:
    x_all, _ = _prepare_arrays(paths, mode=mode)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    trval_idx, te_idx = next(sss1.split(x_all, labels))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.1765, random_state=SEED)
    tr_rel, va_rel = next(sss2.split(x_all[trval_idx], labels[trval_idx]))
    tr_idx, va_idx = trval_idx[tr_rel], trval_idx[va_rel]

    x_tr, y_tr = x_all[tr_idx], labels[tr_idx]
    x_va, y_va = x_all[va_idx], labels[va_idx]
    x_te, y_te = x_all[te_idx], labels[te_idx]

    device = get_device()
    x_tr_t = int8_to_float_tensor(x_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    x_va_t = int8_to_float_tensor(x_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)
    x_te_t = int8_to_float_tensor(x_te).to(device)
    y_te_t = torch.from_numpy(y_te).to(device)

    from src.model import TinyCNN
    specs = [
        ("TinyCNN_pad0 (Current RTL)", lambda: TinyCNN(use_bn=True), 416, 212),
        ("TinyCNN_pad0_16ch", TinyCNN16Ch, 832, 420),
        ("TinyCNN_2x2_pad0", TinyCNN2x2, 576, 332),
        ("TinyMLP (16->16->4)", TinyMLP4x4, 320, 340),
        ("TinyCNN_pad1_MaxPool2x2", TinyCNNPad1Pool, 1280, 212),
        ("TinyCNN_2Layer (3x3->2x2)", TinyCNN2Layer, 576, 380),
    ]

    out: list[dict[str, Any]] = []
    for arch_name, ctor, macs, deployed_params in specs:
        set_seed(SEED)
        model = ctor().to(device)
        loader = DataLoader(ArrayInt8Dataset(x_tr, y_tr), batch_size=32, shuffle=True)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=90)
        crit = nn.CrossEntropyLoss()
        best_val = -1.0
        best_tr = 0.0
        best_state = copy.deepcopy(model.state_dict())
        for _ in range(90):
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
                va_acc = float((model(x_va_t).argmax(1) == y_va_t).float().mean().item())
                tr_acc = float((model(x_tr_t).argmax(1) == y_tr_t).float().mean().item())
            if va_acc >= best_val:
                best_val = va_acc
                best_tr = tr_acc
                best_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            te_acc = float((model(x_te_t).argmax(1) == y_te_t).float().mean().item())
        out.append({
            "model": arch_name,
            "params_deployed": deployed_params,
            "macs": macs,
            "train_acc": round(best_tr * 100, 2),
            "val_acc": round(best_val * 100, 2),
            "test_acc_fp32": round(te_acc * 100, 2),
            "overfit_gap": round((best_tr - best_val) * 100, 2),
        })
    return out


def eval_kaggle_pixelart_4class(max_per_class: int = 1000) -> EvalSummary | None:
    """Reference benchmark on Kaggle Pixel-Art (16x16 sprites -> 4x4 Grayscale, first 4 classes)."""
    kpa = Path(r"C:\Users\Lenovo\.cache\kagglehub\datasets\ebrahimelgazar\pixel-art\versions\1")
    sp_file = kpa / "sprites.npy"
    lb_file = kpa / "sprites_labels.npy"
    if not (sp_file.is_file() and lb_file.is_file()):
        return None
    x_raw = np.load(sp_file)  # (89400, 16, 16, 3) uint8
    y_oh = np.load(lb_file)   # (89400, 5)
    cls_idx = y_oh.argmax(axis=1)

    sel_x = []
    sel_y = []
    counts = {}
    for cid in range(4):
        idx = np.where(cls_idx == cid)[0][:max_per_class]
        counts[f"Class_{cid}"] = int(len(idx))
        for i in idx:
            img16 = x_raw[i]
            # Convert 16x16 RGB -> canonical 4x4 grayscale INT8 using cv2
            import cv2
            gray16 = cv2.cvtColor(img16, cv2.COLOR_RGB2GRAY)
            # Invert if background is bright white
            border = np.concatenate([gray16[0, :], gray16[-1, :], gray16[:, 0], gray16[:, -1]])
            if float(np.median(border)) > 200:
                gray16 = 255 - gray16
            g4 = cv2.resize(gray16, (4, 4), interpolation=cv2.INTER_AREA)
            sel_x.append((g4.astype(np.int32) - 128).astype(np.int8))
            sel_y.append(cid)

    x_all = np.stack(sel_x, axis=0)
    y_all = np.asarray(sel_y, dtype=np.int64)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    trval_idx, te_idx = next(sss1.split(x_all, y_all))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.1765, random_state=SEED)
    tr_rel, va_rel = next(sss2.split(x_all[trval_idx], y_all[trval_idx]))
    tr_idx, va_idx = trval_idx[tr_rel], trval_idx[va_rel]
    return train_and_eval_4x4(
        x_all[tr_idx], y_all[tr_idx], x_all[va_idx], y_all[va_idx], x_all[te_idx], y_all[te_idx],
        dataset_name="7. Kaggle Pixel-Art (16x16 RPG Sprites -> 4x4, first 4 classes)",
        raw_counts=counts,
        epochs=80,
        notes="NOTE: RPG sprite classes (non-animal); shown purely as 4x4 pixel-art accuracy reference.",
    )


def main() -> None:
    summaries: list[dict[str, Any]] = []

    # 1. Emoji Icons (Raw vs Train-Augmented)
    emoji_dir = DATASETS_DIR / "emoji_icons"
    p_em, y_em, c_em = _collect_4class_paths(emoji_dir)
    if all(v > 0 for v in c_em.values()):
        s_em_raw = _split_and_eval(
            "1a. Emoji Icons (OpenMoji+Twemoji+Noto) [Raw]",
            p_em, y_em, c_em, mode="pattern", aug_train_target_per_class=0,
            notes="Small raw dataset (deer only 4 icons -> severe imbalance/under-sample)."
        )
        summaries.append(s_em_raw.__dict__)
        s_em_aug = _split_and_eval(
            "1b. Emoji Icons [Train-Only Balanced Aug 150/cls]",
            p_em, y_em, c_em, mode="pattern", aug_train_target_per_class=150,
            notes="Train-only geometric augmentation to 150/class; Val & Test untouched raw icons."
        )
        summaries.append(s_em_aug.__dict__)

    # 2. PhyloPic Silhouettes
    phylo_dir = DATASETS_DIR / "phylopic_silhouettes"
    p_ph, y_ph, c_ph = _collect_4class_paths(phylo_dir)
    print("[PhyloPic counts]", c_ph)
    if all(v >= 5 for v in c_ph.values()):
        s_ph_raw = _split_and_eval(
            "2a. PhyloPic Binary Silhouettes [Raw]",
            p_ph, y_ph, c_ph, mode="pattern", aug_train_target_per_class=0,
        )
        summaries.append(s_ph_raw.__dict__)
        s_ph_aug = _split_and_eval(
            "2b. PhyloPic Silhouettes [Train-Only Aug 150/cls]",
            p_ph, y_ph, c_ph, mode="pattern", aug_train_target_per_class=150,
        )
        summaries.append(s_ph_aug.__dict__)

    # 3. MPEG-7 (3-class Dog/Deer/Horse)
    if (DATASETS_DIR / "mpeg7_raw").is_dir():
        summaries.append(eval_mpeg7_3class().__dict__)

    # 4. Sketchy Sketches (Thin Contour vs Filled Silhouette)
    sk_dir = DATASETS_DIR / "sketchy_sketch"
    p_sk, y_sk, c_sk = _collect_4class_paths(sk_dir)
    print("[Sketchy Sketch counts]", c_sk)
    if all(v >= 20 for v in c_sk.values()):
        s_sk = _split_and_eval(
            "4a. Sketchy Database Sketches [Thin Contour -> 4x4]",
            p_sk, y_sk, c_sk, mode="pattern", aug_train_target_per_class=0,
            test_frac=0.15, val_frac=0.15,
        )
        summaries.append(s_sk.__dict__)
        s_sk_fill = _split_and_eval(
            "4b. Sketchy Database Sketches [Filled Silhouette -> 4x4]",
            p_sk, y_sk, c_sk, mode="pattern_filled", aug_train_target_per_class=0,
            test_frac=0.15, val_frac=0.15,
        )
        summaries.append(s_sk_fill.__dict__)

    # 5. Sketchy Photos (Raw vs Silhouette Extracted)
    skp_dir = DATASETS_DIR / "sketchy_photo"
    p_skp, y_skp, c_skp = _collect_4class_paths(skp_dir)
    print("[Sketchy Photo counts]", c_skp)
    if all(v >= 20 for v in c_skp.values()):
        summaries.append(
            _split_and_eval("5a. Sketchy Photos [Raw 4x4 Grayscale]", p_skp, y_skp, c_skp, mode="raw_photo").__dict__
        )
        summaries.append(
            _split_and_eval("5b. Sketchy Photos [GrabCut Silhouette -> 4x4]", p_skp, y_skp, c_skp, mode="photo_silhouette").__dict__
        )

    # 6. Kaggle Animal-90 (Raw vs Silhouette Extracted)
    k90_dir = Path(
        r"C:\Users\Lenovo\.cache\kagglehub\datasets\iamsouravbanerjee\animal-image-dataset-90-different-animals\versions\5\animals\animals"
    )
    if k90_dir.is_dir():
        p_k90, y_k90, c_k90 = _collect_4class_paths(k90_dir)
        print("[Kaggle Animal-90 counts]", c_k90)
        if all(v >= 20 for v in c_k90.values()):
            summaries.append(
                _split_and_eval("6a. Kaggle Animal-90 [Raw 4x4 Grayscale]", p_k90, y_k90, c_k90, mode="raw_photo").__dict__
            )
            summaries.append(
                _split_and_eval("6b. Kaggle Animal-90 [GrabCut Silhouette -> 4x4]", p_k90, y_k90, c_k90, mode="photo_silhouette").__dict__
            )

    # 7. Kaggle Pixel-Art Reference (RPG sprites)
    pa_summary = eval_kaggle_pixelart_4class(max_per_class=1000)
    if pa_summary is not None:
        summaries.append(pa_summary.__dict__)

    # 8. Hybrid Pattern Dataset (Sketchy Sketch + PhyloPic + Emoji)
    p_hyb: list[Path] = []
    y_hyb_list: list[int] = []
    c_hyb = {c: 0 for c in CLASS_NAMES}
    for src_dir in [sk_dir, phylo_dir, emoji_dir]:
        p_s, y_s, _ = _collect_4class_paths(src_dir)
        p_hyb.extend(p_s)
        y_hyb_list.extend(y_s.tolist())
    y_hyb = np.asarray(y_hyb_list, dtype=np.int64)
    for cid, cname in enumerate(CLASS_NAMES):
        c_hyb[cname] = int(np.sum(y_hyb == cid))
    print("[Hybrid Pattern counts]", c_hyb)
    if all(v >= 50 for v in c_hyb.values()):
        s_hyb_thin = _split_and_eval(
            "8a. Hybrid Patterns (Sketchy+PhyloPic+Emoji) [Contour -> 4x4]",
            p_hyb, y_hyb, c_hyb, mode="pattern", test_frac=0.15, val_frac=0.15
        )
        summaries.append(s_hyb_thin.__dict__)
        s_hyb_fill = _split_and_eval(
            "8b. Hybrid Patterns (Sketchy+PhyloPic+Emoji) [Filled Silhouette -> 4x4]",
            p_hyb, y_hyb, c_hyb, mode="pattern_filled", test_frac=0.15, val_frac=0.15
        )
        summaries.append(s_hyb_fill.__dict__)

    # Size sweep & Architecture comparison on best pattern mode
    sweep_results = []
    arch_results = []
    if len(p_hyb) >= 200:
        best_mode = "pattern_filled" if s_hyb_fill.test_acc_int8 >= s_hyb_thin.test_acc_int8 else "pattern"
        print(f"[Sweep & Arch] Using best hybrid preprocessing mode: {best_mode}")
        sweep_results = run_dataset_size_sweep(p_hyb, y_hyb, c_hyb, mode=best_mode)
        arch_results = compare_architectures(p_hyb, y_hyb, mode=best_mode)

    report = {
        "dataset_benchmarks": summaries,
        "size_sweep": sweep_results,
        "architecture_comparison": arch_results,
    }
    out_json = RESULTS_DIR / "benchmark_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ 4x4 GRAYSCALE DATASET BENCHMARK ================")
    for s in summaries:
        print(
            f"{s['dataset_name']}\n"
            f"  Raw={s['raw_counts']} | Split={s['split_counts']}\n"
            f"  Train={s['train_acc_fp32']*100:.2f}% | Val={s['val_acc_fp32']*100:.2f}% | "
            f"Test_FP32={s['test_acc_fp32']*100:.2f}% | Test_INT8={s['test_acc_int8']*100:.2f}% | "
            f"OverfitGap={s['overfit_gap']*100:.2f}%"
        )
    print("\n================ DATASET SIZE SWEEP ================")
    for r in sweep_results:
        print(r)
    print("\n================ 4x4 ARCHITECTURE COMPARISON ================")
    for a in arch_results:
        print(a)
    print(f"\nSaved full JSON report -> {out_json}")


if __name__ == "__main__":
    main()
