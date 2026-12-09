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
    DEFAULT_ARCH,
    EXPORTS_DIR,
    IMG_SIZE,
    INT24_MAX,
    LAYER_DUMPS_DIR,
    MODEL_ARCHS,
    NUM_CLASSES,
    TEST_VECTORS_DIR,
    TOTAL_TEST_VECTORS,
    get_arch_spec,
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


def parse_weights_rom_verilog(rom_path: Path, arch: str = DEFAULT_ARCH) -> GoldenCNN:
    """Parse exports/weights_rom.v back into NumPy integer arrays and shift."""
    text = rom_path.read_text(encoding="utf-8")
    spec = get_arch_spec(arch)
    l1_out = int(spec["l1_out"])  # type: ignore[arg-type]
    fc_in = int(spec["fc_in"])    # type: ignore[arg-type]

    m_s1 = re.search(r"SHIFT_L1\s*=\s*(\d+)", text)
    if not m_s1:
        raise ValueError("Missing SHIFT_L1 definition in weights_rom.v header")
    shift_l1 = int(m_s1.group(1))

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

    if spec["kind"] == "cnn":
        k = int(spec["kernel_size"])  # type: ignore[arg-type]
        l1_w = extract_module_values("conv1_weights_rom", l1_out * k * k, 8).reshape(
            l1_out, 1, k, k
        )
        l1_b = extract_module_values("conv1_biases_rom", l1_out, 24)
    else:
        l1_w = extract_module_values("l1_weights_rom", l1_out * 16, 8).reshape(l1_out, 16)
        l1_b = extract_module_values("l1_biases_rom", l1_out, 24)

    fc_w = extract_module_values("fc1_weights_rom", 4 * fc_in, 8).reshape(4, fc_in)
    fc_b = extract_module_values("fc1_biases_rom", 4, 24)

    return GoldenCNN(
        l1_w=l1_w,
        l1_b=l1_b,
        shift_l1=shift_l1,
        fc1_w=fc_w,
        fc1_b=fc_b,
        arch=arch,
    )


def _read_int8_hex_lines(path: Path, expected_lines: int) -> np.ndarray:
    """Read 2-digit hex file into signed INT8 1D array and assert line count."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == expected_lines, f"{path}: expected {expected_lines} lines, got {len(lines)}"
    return np.array([_parse_signed_hex(ln, 8) for ln in lines], dtype=np.int8)


def run_verification(
    checkpoint_path: Path = CHECKPOINT_DIR / "tiny_cnn_folded.pt",
    custom_dir: Path | None = None,
    download: bool = True,
    arch: str | None = None,
) -> None:
    """Run all automated hardware/software consistency checks."""
    folded_ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    resolved_arch = str(arch if arch is not None else folded_ckpt.get("arch", DEFAULT_ARCH))
    spec = get_arch_spec(resolved_arch)
    expected_params = int(spec["expected_params"])  # type: ignore[arg-type]
    fc_in = int(spec["fc_in"])                      # type: ignore[arg-type]

    print(f"[verify] 1/6 Checking 4x4 Grayscale preprocessing bit-exactness ({resolved_arch})...")
    rng = np.random.default_rng(42)
    dummy_u8 = np.arange(256, dtype=np.uint8)
    flipped = np.array(
        [((int(v) ^ 0x80) - 256) if (int(v) ^ 0x80) >= 128 else (int(v) ^ 0x80) for v in dummy_u8],
        dtype=np.int8,
    )
    assert np.array_equal(uint8_to_int8_hw(dummy_u8), flipped), "MSB bit-flip mismatch!"
    dummy_rgb = rng.integers(0, 256, size=(4, 32, 32, 3), dtype=np.uint8)
    dummy_int8 = preprocess_rgb_to_int8(dummy_rgb)
    assert dummy_int8.shape == (4, IMG_SIZE, IMG_SIZE) and dummy_int8.dtype == np.int8

    print(f"[verify] 2/6 Checking parameter count ({expected_params}) and BN folding equivalence...")
    bn_ckpt = torch.load(CHECKPOINT_DIR / "tiny_cnn_bn.pt", map_location="cpu", weights_only=True)
    bn_model = TinyCNN(arch=resolved_arch, use_bn=True)
    bn_model.load_state_dict(bn_ckpt["model_state_dict"])
    bn_model.eval()
    folded_fresh = fold_batchnorm(bn_model)
    assert count_parameters(folded_fresh) == expected_params

    folded_saved = TinyCNN(arch=resolved_arch, use_bn=False)
    folded_saved.load_state_dict(folded_ckpt["model_state_dict"])
    folded_saved.eval()
    assert count_parameters(folded_saved) == expected_params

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

    golden_from_rom = parse_weights_rom_verilog(rom_path, arch=resolved_arch)
    params = json.loads(params_path.read_text(encoding="utf-8"))
    assert golden_from_rom.shift_l1 == params["quantization"]["shifts"]["l1"]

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

        l1_dump = _read_int8_hex_lines(LAYER_DUMPS_DIR / f"img_{i:02d}_l1.hex", fc_in)
        assert np.array_equal(l1_dump, inter["l1"].reshape(-1)), f"Layer1 mismatch on img {i}"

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
        f"[verify] ALL CHECKS PASSED ({resolved_arch})! "
        f"(20/20 test vectors, 20/20 l1 dumps, ROM round-trip bit-exact, "
        f"INT8 Test Acc={params['evaluation']['int8_test_acc']*100:.2f}%)"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify 4x4 Grayscale artifacts bit-exactness.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT_DIR / "tiny_cnn_folded.pt",
        help="Path to folded FP32 checkpoint.",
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
        "--no-download",
        action="store_true",
        help="Do not download CIFAR-10 automatically if missing locally.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_verification(
        checkpoint_path=args.checkpoint,
        custom_dir=args.custom_dir,
        download=not args.no_download,
        arch=args.arch,
    )
