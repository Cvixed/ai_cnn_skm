"""End-to-end verification of preprocessing, BN folding, INT24 safety, and Verilog ROM round-trip."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import (
    CHECKPOINT_DIR,
    EXPORTS_DIR,
    GAP_SHIFT,
    IMG_SIZE,
    INT24_MAX,
    LAYER_DUMPS_DIR,
    NUM_CLASSES,
    TEST_VECTORS_DIR,
    TOTAL_TEST_VECTORS,
)
from src.dataset import (
    int8_to_float_tensor,
    load_cifar4_splits,
    preprocess_rgb_to_int8,
    uint8_to_int8_hw,
)
from src.golden_model import GoldenCNN
from src.model import TinyCNN, count_parameters, fold_batchnorm


def _parse_signed_hex(hex_str: str, bits: int) -> int:
    """Parse uppercase hex literal into signed integer of `bits` width."""
    val = int(hex_str, 16)
    sign_bit = 1 << (bits - 1)
    if val & sign_bit:
        val -= 1 << bits
    return val


def parse_weights_rom_verilog(rom_path: Path) -> GoldenCNN:
    """Parse exports/weights_rom.v back into NumPy integer arrays and shifts."""
    text = rom_path.read_text(encoding="utf-8")

    m_s1 = re.search(r"SHIFT_CONV1\s*=\s*(\d+)", text)
    m_s2 = re.search(r"SHIFT_CONV2\s*=\s*(\d+)", text)
    m_sg = re.search(r"GAP_SHIFT\s*=\s*(\d+)", text)
    if not (m_s1 and m_s2 and m_sg):
        raise ValueError("Missing shift definitions in weights_rom.v header")

    shift_conv1 = int(m_s1.group(1))
    shift_conv2 = int(m_s2.group(1))
    gap_shift = int(m_sg.group(1))

    def extract_module_values(mod_name: str, expected_len: int, bits: int) -> np.ndarray:
        pattern = rf"module\s+{mod_name}\b.*?endmodule"
        m = re.search(pattern, text, flags=re.DOTALL)
        if not m:
            raise ValueError(f"Module {mod_name} not found in {rom_path}")
        block = m.group(0)
        entries = re.findall(rf"\d+'d(\d+):\s*data\s*=\s*{bits}'sh([0-9A-Fa-f]+);", block)
        if len(entries) != expected_len:
            raise ValueError(
                f"Module {mod_name} expected {expected_len} entries, parsed {len(entries)}"
            )
        dtype = np.int8 if bits == 8 else np.int32
        arr = np.zeros((expected_len,), dtype=dtype)
        for idx_s, hex_s in entries:
            arr[int(idx_s)] = dtype(_parse_signed_hex(hex_s, bits))
        return arr

    c1_w = extract_module_values("conv1_weights_rom", 72, 8).reshape(8, 1, 3, 3)
    c1_b = extract_module_values("conv1_biases_rom", 8, 24)
    c2_w = extract_module_values("conv2_weights_rom", 1152, 8).reshape(16, 8, 3, 3)
    c2_b = extract_module_values("conv2_biases_rom", 16, 24)
    fc_w = extract_module_values("fc1_weights_rom", 64, 8).reshape(4, 16)
    fc_b = extract_module_values("fc1_biases_rom", 4, 24)

    return GoldenCNN(
        conv1_w=c1_w,
        conv1_b=c1_b,
        shift_conv1=shift_conv1,
        conv2_w=c2_w,
        conv2_b=c2_b,
        shift_conv2=shift_conv2,
        fc1_w=fc_w,
        fc1_b=fc_b,
        gap_shift=gap_shift,
    )


def _read_int8_hex_lines(path: Path, expected_lines: int) -> np.ndarray:
    """Read 2-digit hex file into signed INT8 1D array and assert line count."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == expected_lines, f"{path}: expected {expected_lines} lines, got {len(lines)}"
    return np.array([_parse_signed_hex(ln, 8) for ln in lines], dtype=np.int8)


def run_verification(custom_dir: Path | None = None, download: bool = True) -> None:
    """Run all automated hardware/software consistency checks."""
    print("[verify] 1/6 Checking preprocessing bit-exactness...")
    rng = np.random.default_rng(42)
    dummy_u8 = np.arange(256, dtype=np.uint8)
    flipped = np.array([((int(v) ^ 0x80) - 256) if (int(v) ^ 0x80) >= 128 else (int(v) ^ 0x80) for v in dummy_u8], dtype=np.int8)
    assert np.array_equal(uint8_to_int8_hw(dummy_u8), flipped), "MSB bit-flip mismatch!"
    dummy_rgb = rng.integers(0, 256, size=(4, 32, 32, 3), dtype=np.uint8)
    dummy_int8 = preprocess_rgb_to_int8(dummy_rgb)
    assert dummy_int8.shape == (4, IMG_SIZE, IMG_SIZE) and dummy_int8.dtype == np.int8

    print("[verify] 2/6 Checking parameter count (1,316) and BN folding equivalence...")
    bn_ckpt = torch.load(CHECKPOINT_DIR / "tiny_cnn_bn.pt", map_location="cpu", weights_only=True)
    bn_model = TinyCNN(use_bn=True)
    bn_model.load_state_dict(bn_ckpt["model_state_dict"])
    bn_model.eval()
    folded_fresh = fold_batchnorm(bn_model)
    assert count_parameters(folded_fresh) == 1316

    folded_ckpt = torch.load(CHECKPOINT_DIR / "tiny_cnn_folded.pt", map_location="cpu", weights_only=True)
    folded_saved = TinyCNN(use_bn=False)
    folded_saved.load_state_dict(folded_ckpt["model_state_dict"])
    folded_saved.eval()
    assert count_parameters(folded_saved) == 1316

    splits = load_cifar4_splits(custom_dir=custom_dir, download=download)
    x_val, _ = splits["val"]
    x_test, _ = splits["test"]
    with torch.no_grad():
        val_t = int8_to_float_tensor(x_val[:256])
        diff = float((bn_model(val_t) - folded_saved(val_t)).abs().max().item())
    assert diff < 1e-5, f"BN fold diff {diff} >= 1e-5"

    print("[verify] 3/6 Parsing exports/weights_rom.v and checking model_params.json...")
    rom_path = EXPORTS_DIR / "weights_rom.v"
    params_path = EXPORTS_DIR / "model_params.json"
    assert rom_path.exists(), f"Missing {rom_path}"
    assert params_path.exists(), f"Missing {params_path}"
    rom_no_comments = re.sub(r"//.*", "", rom_path.read_text(encoding="utf-8"))
    assert not re.search(r"\blogic\b", rom_no_comments), "Found SystemVerilog 'logic' keyword"
    assert not re.search(r"\balways_comb\b", rom_no_comments), "Found SystemVerilog 'always_comb'"

    golden_from_rom = parse_weights_rom_verilog(rom_path)
    params = json.loads(params_path.read_text(encoding="utf-8"))
    assert golden_from_rom.shift_conv1 == params["quantization"]["shifts"]["conv1"]
    assert golden_from_rom.shift_conv2 == params["quantization"]["shifts"]["conv2"]
    assert golden_from_rom.gap_shift == GAP_SHIFT

    print(f"[verify] 4/6 Checking zero INT24 overflow across all {len(x_test)} test images...")
    batch_res = golden_from_rom.forward_batch(x_test)
    for layer_name, max_val in batch_res["max_abs_acc"].items():
        assert max_val <= INT24_MAX, f"INT24 overflow in {layer_name}: {max_val}"

    print("[verify] 5/6 Verifying test_img_XX.hex, golden_out.hex, and layer_dumps/ bit-exactness...")
    golden_lines = [
        ln.strip()
        for ln in (TEST_VECTORS_DIR / "golden_out.hex").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(golden_lines) == TOTAL_TEST_VECTORS

    vec_imgs = []
    for i in range(TOTAL_TEST_VECTORS):
        img_hex_path = TEST_VECTORS_DIR / f"test_img_{i:02d}.hex"
        img_arr = _read_int8_hex_lines(img_hex_path, IMG_SIZE * IMG_SIZE).reshape(IMG_SIZE, IMG_SIZE)
        vec_imgs.append(img_arr)

        single_res = golden_from_rom.forward_single(img_arr, return_intermediates=True)
        inter = single_res["intermediates"]

        # Check layer dumps exact line counts & bit-exact content
        c1_dump = _read_int8_hex_lines(LAYER_DUMPS_DIR / f"img_{i:02d}_conv1.hex", 8 * 4 * 4)
        p1_dump = _read_int8_hex_lines(LAYER_DUMPS_DIR / f"img_{i:02d}_pool1.hex", 8 * 2 * 2)
        c2_dump = _read_int8_hex_lines(LAYER_DUMPS_DIR / f"img_{i:02d}_conv2.hex", 16 * 2 * 2)
        p2_dump = _read_int8_hex_lines(LAYER_DUMPS_DIR / f"img_{i:02d}_pool2.hex", 16)

        assert np.array_equal(c1_dump, inter["conv1"].reshape(-1)), f"Conv1 mismatch on img {i}"
        assert np.array_equal(p1_dump, inter["pool1"].reshape(-1)), f"Pool1 mismatch on img {i}"
        assert np.array_equal(c2_dump, inter["conv2"].reshape(-1)), f"Conv2 mismatch on img {i}"
        assert np.array_equal(p2_dump, inter["pool2"].reshape(-1)), f"Pool2 mismatch on img {i}"

        # Parse golden_out.hex line and compare class ID + 4 INT24 logits
        line = golden_lines[i]
        assert len(line) == 25, f"Expected 25 hex chars in golden_out.hex line {i}, got {len(line)}"
        exp_cls = int(line[0], 16)
        assert 0 <= exp_cls < NUM_CLASSES
        exp_logits = np.array(
            [_parse_signed_hex(line[1 + 6 * k : 1 + 6 * (k + 1)], 24) for k in range(4)],
            dtype=np.int32,
        )
        assert single_res["pred"] == exp_cls, f"Class mismatch on img {i}"
        assert np.array_equal(single_res["logits"], exp_logits), f"Logits mismatch on img {i}"

    print("[verify] 6/6 Checking forward_single vs forward_batch bit-exact match...")
    vec_batch = np.stack(vec_imgs, axis=0)
    vec_batch_res = golden_from_rom.forward_batch(vec_batch)
    for i in range(TOTAL_TEST_VECTORS):
        single_res = golden_from_rom.forward_single(vec_imgs[i])
        assert int(vec_batch_res["preds"][i]) == int(single_res["pred"])
        assert np.array_equal(vec_batch_res["logits"][i], single_res["logits"])

    print(
        "[verify] ALL CHECKS PASSED! "
        f"(20/20 test vectors, 40/40*2 layer dumps, ROM round-trip bit-exact, "
        f"INT8 Test Acc={params['evaluation']['int8_test_acc']*100:.2f}%)"
    )


def rom_text_check(rom_path: Path) -> str:
    return rom_path.read_text(encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify 4x4 TinyCNN artifacts bit-exactness.")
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
    run_verification(custom_dir=args.custom_dir, download=not args.no_download)
