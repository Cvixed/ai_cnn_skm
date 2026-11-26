# 16×16 Grayscale 4-Class CNN — INT8 Quantization & RTL Verification Pipeline

**Role:** Member 1 — AI Model & Verification Lead  
**Target Hardware:** AMD Spartan-7 (`XC7S25CSGA225-1` / ZERO7) & SkyWater 130nm ASIC (`sky130A`)  
**Application:** 4-Class CIFAR-10 Subset (`0: Cat`, `1: Dog`, `2: Deer`, `3: Horse`) at `16×16` Grayscale

---

## Hardware Preprocessing Contract (`RPi 5 / FPGA Wrapper -> cnn_top.v`)

1. **RGB `uint8` → Grayscale `uint8` (32×32):**
   $$Y = (R \gg 2) + (R \gg 4) + (G \gg 1) + (G \gg 4) + (B \gg 3)$$
2. **2×2 Average Downsample (`32×32 → 16×16`):**
   $$Y_{16}[r, c] = (Y[2r, 2c] + Y[2r, 2c+1] + Y[2r+1, 2c] + Y[2r+1, 2c+1]) \gg 2$$
3. **`uint8` → Signed `INT8` (`[-128, 127]`):**
   $$\text{pixel\_int8} = \text{pixel\_uint8} - 128 \quad (\text{Verilog: } \{\sim\text{pixel\_in}[7],\ \text{pixel\_in}[6:0]\})$$

---

## CNN Architecture (`1,316` Parameters Total)

| Layer | Type | Kernel / Stride | Padding | Input | Output | Hardware Quantization |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Input** | Stream | - | - | `16×16×1` | `16×16×1` | `INT8` (`[-128, 127]`) |
| **Conv1** | Conv2D | `3×3`, stride 1 | Valid (`0`) | `16×16×1` | `14×14×8` | `INT24` MAC + `ReLU` + `>>> SHIFT_CONV1` → clamp `[0, 127]` |
| **Pool1** | MaxPool2D | `2×2`, stride 2 | Valid (`0`) | `14×14×8` | `7×7×8` | `INT8` |
| **Conv2** | Conv2D | `3×3`, stride 1 | Valid (`0`) | `7×7×8` | `5×5×16` | `INT24` MAC + `ReLU` + `>>> SHIFT_CONV2` → clamp `[0, 127]` |
| **Pool2** | GlobalAvgPool | `5×5` | - | `5×5×16` | `1×1×16` | `sum(25 pixels) >>> 4`, clamp `[-128, 127]` |
| **FC1** | Linear | `16 → 4` | - | `16` | `4` | Raw signed `INT24` logits → `ArgMax` (tie-break lowest index) |

---

## Exported Artifacts (`exports/`)

- `exports/weights_rom.v` — Pure Verilog-2005 combinational ROM modules (`case (addr)`):
  - `conv1_weights_rom` (72 × 8-bit): `addr = oc*9 + kr*3 + kc`
  - `conv1_biases_rom` (8 × 24-bit): `addr = oc`
  - `conv2_weights_rom` (1152 × 8-bit): `addr = ((oc*8 + ic)*3 + kr)*3 + kc`
  - `conv2_biases_rom` (16 × 24-bit): `addr = oc`
  - `fc1_weights_rom` (64 × 8-bit): `addr = oc*16 + ic`
  - `fc1_biases_rom` (4 × 24-bit): `addr = oc`
- `exports/model_params.json` — Quantization scales, shift values, test accuracy report, confusion matrix, and vector manifest.
- `exports/test_vectors/test_img_00.hex` .. `test_img_19.hex` — 20 balanced test images (5 per class), **256 lines** of 2-digit uppercase two's-complement hex (row-major `16×16`).
- `exports/test_vectors/golden_out.hex` — 20 lines of 25-char hex (`100-bit` word for `$readmemh`):
  `{2'b00, class_id[1:0], logit0[23:0], logit1[23:0], logit2[23:0], logit3[23:0]}`
- `exports/test_vectors/layer_dumps/img_XX_{conv1,pool1,conv2,pool2}.hex` — Intermediate `CHW`-ordered 2-digit hex dumps for RTL step-by-step verification.

---

## Quick Start (Local & Google Colab)

### Local (Windows / WSL2)
```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
python src/train.py
python src/export_artifacts.py
python src/verify_pipeline.py
```

### Google Colab
Open `notebooks/cnn_pipeline_colab.ipynb` in Colab (from the repository folder) and run all cells.
