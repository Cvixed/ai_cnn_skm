# 4×4 Grayscale 4-Class Neural Network (`padding = 0`) — INT8 Quantization & RTL Verification

**Role:** Member 1 — AI Model & Verification Lead  
**Target Hardware:** AMD Spartan-7 (`XC7S25CSGA225-1` / ZERO7) & SkyWater 130nm ASIC (`sky130A`)  
**Application:** 4-Class CIFAR-10 Subset (`0: Cat`, `1: Dog`, `2: Deer`, `3: Horse`) at **`4×4` Grayscale (`0` padding)**

---

## Hardware Preprocessing Contract (`RPi 5 / FPGA Wrapper -> cnn_top.v`)

1. **RGB `uint8` → Grayscale `uint8` (`32×32`):**
   $$Y = (R \gg 2) + (R \gg 4) + (G \gg 1) + (G \gg 4) + (B \gg 3)$$
2. **8×8 Average Downsample (`32×32 → 4×4`):**
   $$Y_4[r, c] = \left(\sum_{dr=0}^{7} \sum_{dc=0}^{7} Y[8r + dr,\ 8c + dc]\right) \gg 6$$
3. **`uint8` → Signed `INT8` (`[-128, 127]`):**
   $$\text{pixel\_int8} = \text{pixel\_uint8} - 128 \quad (\text{Verilog: } \{\sim\text{pixel\_in}[7],\ \text{pixel\_in}[6:0]\})$$

---

## 4 Arsitektur Model Terbaik (`4×4` Grayscale, `0` Padding, `INT8` RTL-Ready)

| `--arch` | Algoritma / Topologi | Layer 1 (`ReLU` + `>>> SHIFT_L1`) | `FC1` Output | Parameter | MACs / Gambar |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`cnn_pad0`** *(default)* | TinyCNN `3×3` | `Conv2d(1→8, 3×3, pad=0)` → `2×2×8` (`32`) | `32 → 4` | **212** | **416** |
| **`cnn_wide`** | Wide-Filter CNN `3×3` | `Conv2d(1→16, 3×3, pad=0)` → `2×2×16` (`64`) | `64 → 4` | **420** | **832** |
| **`cnn_2x2`** | Fine-Spatial CNN `2×2` | `Conv2d(1→16, 2×2, pad=0)` → `3×3×16` (`144`) | `144 → 4` | **660** | **1.152** |
| **`mlp_2layer`** | 2-Layer MLP | `Flatten(16)` → `Linear(16→32)` | `32 → 4` | **676** | **640** |

---

## Preview Dataset (`32×32 RGB` Asli vs `4×4 Grayscale` Hardware)

Dataset menggunakan 4 kelas dari CIFAR-10 (`Cat`, `Dog`, `Deer`, `Horse` — 24.000 gambar total: 18.000 train, 2.000 val, 4.000 test) yang di-downsample dengan hardware `8×8` block average (`>> 6`) ke `4×4` grayscale `INT8`:

| Original CIFAR-10 (`32×32 RGB`) | Hardware Preprocessed (`4×4 Grayscale`) |
| :---: | :---: |
| ![20 Original RGB Grid](docs/dataset_images/dataset_grid_rgb.jpg) | ![20 4x4 Grayscale Grid](docs/dataset_images/dataset_grid_4x4.jpg) |

| Kelas | Original (`32×32 RGB`) | Input Hardware (`4×4 Grayscale`) |
| :--- | :---: | :---: |
| **`0: Cat`** | ![Cat RGB](docs/dataset_images/sample_cat_rgb.jpg) | ![Cat 4x4](docs/dataset_images/sample_cat_4x4.jpg) |
| **`1: Dog`** | ![Dog RGB](docs/dataset_images/sample_dog_rgb.jpg) | ![Dog 4x4](docs/dataset_images/sample_dog_4x4.jpg) |
| **`2: Deer`** | ![Deer RGB](docs/dataset_images/sample_deer_rgb.jpg) | ![Deer 4x4](docs/dataset_images/sample_deer_4x4.jpg) |
| **`3: Horse`** | ![Horse RGB](docs/dataset_images/sample_horse_rgb.jpg) | ![Horse 4x4](docs/dataset_images/sample_horse_4x4.jpg) |

---

## Hasil Evaluasi & Perbandingan 4 Model (`4×4` Grayscale, `0` Padding, 60 Epochs)

| Model (`--arch`) | Params | MACs | Val Acc (FP32) | Test Acc (FP32) | Test Acc (INT8) | Drop | Macro-F1 (INT8) | `SHIFT_L1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cnn_pad0`** (`3×3, 1→8`) | **212** | **416** | 48.55% | 47.62% | 47.42% | +0.20% | 46.54% | 7 |
| **`cnn_wide`** (`3×3, 1→16`) | 420 | 832 | 49.45% | 49.30% | 49.35% | **-0.05%** | 48.74% | 7 |
| **`cnn_2x2`** (`2×2, 1→16`) | 660 | 1,152 | 50.45% | 49.38% | 49.30% | +0.08% | 48.63% | 7 |
| **`mlp_2layer`** (`16→32→4`) | 676 | 640 | **50.90%** | **50.02%** | **49.83%** | +0.20% | **49.18%** | 7 |

### Detail Golden Model Terpilih di `exports/` (`cnn_pad0` — `47.42%` INT8, `212` Params, `416` MACs)

- **FP32 ↔ INT8 Prediction Agreement:** `98.18%` (`SHIFT_L1 = 7`)
- **INT24 Max `|acc|` (Test Split):** `l1 = 26,677`, `fc1 = 33,116` (limit `8,388,607`, **0 overflow**)

| Kelas | Actual Positive | TP | FP | FN | TN | Predicted Positive | Precision | Recall | FPR | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cat** | 1000 | 334 | 460 | 666 | 2540 | 794 | 42.07% | 33.40% | 15.33% | 37.24% |
| **Dog** | 1000 | 373 | 413 | 627 | 2587 | 786 | 47.46% | 37.30% | 13.77% | 41.77% |
| **Deer** | 1000 | 683 | 733 | 317 | 2267 | 1416 | 48.23% | 68.30% | 24.43% | 56.54% |
| **Horse** | 1000 | 507 | 497 | 493 | 2503 | 1004 | 50.50% | 50.70% | 16.57% | 50.60% |

**Confusion Matrix (`cnn_pad0` INT8, Baris = Actual, Kolom = Predicted):**

| Actual \ Pred | Cat | Dog | Deer | Horse |
| :--- | :---: | :---: | :---: | :---: |
| **Cat** | **334** | 232 | 253 | 181 |
| **Dog** | 253 | **373** | 208 | 166 |
| **Deer** | 89 | 78 | **683** | 150 |
| **Horse** | 118 | 103 | 272 | **507** |

| Original (`32×32 RGB`) | `4×4` Golden Model Test Vectors (`cnn_pad0`) |
| :---: | :---: |
| ![20 Original RGB Grid](exports/test_vectors/images/test_vectors_orig_rgb_grid.jpg) | ![20 RTL Test Vectors Grid](exports/test_vectors/images/test_vectors_grid.jpg) |

---

## Exported Artifacts (`exports/`)

- `exports/weights_rom.v` — Pure Verilog-2005 combinational ROM modules (`case (addr)`):
  - `conv1_weights_rom` / `l1_weights_rom` (signed 8-bit)
  - `conv1_biases_rom` / `l1_biases_rom` (signed 24-bit)
  - `fc1_weights_rom` (signed 8-bit): `addr = oc*fc_in + ic` (`CHW` flatten)
  - `fc1_biases_rom` (signed 24-bit): `addr = oc`
- `exports/model_params.json` — Architecture spec, quantization scales, `SHIFT_L1`, test accuracy, confusion matrix, and vector manifest.
- `exports/test_vectors/test_img_00.hex` .. `test_img_19.hex` — 20 balanced test images (5 per class), **16 lines** of 2-digit uppercase two's-complement hex (row-major `4×4`).
- `exports/test_vectors/golden_out.hex` — 20 lines of 25-char hex (`100-bit` word for `$readmemh`):
  `{2'b00, class_id[1:0], logit0[23:0], logit1[23:0], logit2[23:0], logit3[23:0]}`
- `exports/test_vectors/layer_dumps/img_XX_l1.hex` — Intermediate `CHW`-ordered 2-digit hex dumps for Layer 1 (`ReLU + >>> SHIFT_L1`) RTL step-by-step verification.

---

## Quick Start (Local Terminal & Google Colab)

Pilih salah satu dari 4 arsitektur (`cnn_pad0`, `cnn_wide`, `cnn_2x2`, atau `mlp_2layer`):

```bash
python src/train.py --arch cnn_pad0 --no-download --epochs 60
python src/export_artifacts.py --no-download
python src/verify_pipeline.py --no-download
python src/evaluate_metrics.py
```

*(Checkpoint tiap arsitektur juga tersimpan otomatis di `checkpoints/<arch>_folded.pt`.)*

### Google Colab
Open `notebooks/cnn_pipeline_colab.ipynb` in Colab (from the repository folder) and run all cells.

---

## Step-by-Step Team Integration Guide (RTL & LibreLane `sky130A`)

Tim (**Member 2** & **Member 3**) cukup menggunakan isi folder `exports/` tanpa perlu menjalankan ulang skrip Python.

### A. Member 2 — Integrasi & Verifikasi RTL (`cnn_top.v`)

1. **Salin/Include File dari `exports/`:**
   - Tambahkan `exports/weights_rom.v` ke project RTL Anda bersama `cnn_top.v`.
   - Seluruh parameter sudah berbentuk ROM kombinasional Verilog-2005 (`always @(*) case (addr)`).
2. **Instansiasi 4 Modul ROM:**
   - `conv1_weights_rom` (atau `l1_weights_rom` untuk `mlp_2layer`), output `signed [7:0]`
   - `conv1_biases_rom` (atau `l1_biases_rom`), output `signed [23:0]`
   - `fc1_weights_rom`, output `signed [7:0]`
   - `fc1_biases_rom`, output `signed [23:0]`
3. **Samakan Konstanta Shift & Aritmetika Fixed-Point:**
   Sesuai header `exports/weights_rom.v` dan `exports/model_params.json`:
   - **Input Pixel:** `uint8` `[0, 255]` → `signed [7:0]` via flip MSB (`{~pixel_in[7], pixel_in[6:0]}`).
   - **Layer 1 (`pad=0` / Valid):** Akumulator `signed [23:0]` (`bias + MAC`) → ReLU (`acc <= 0 ? 0 : acc`) → `acc >>> SHIFT_L1` → clamp ke `[0, 127]` (`INT8`).
   - **Flatten (`CHW`) → FC1 & ArgMax:** Keluarkan 4 logit `signed [23:0]` dan pilih index terbesar (tie-break ke index terkecil `0..3`).
4. **Verifikasi Bit-Exact di Testbench:**
   - Muat `exports/test_vectors/test_img_00.hex` .. `test_img_19.hex` (`16` baris `4×4`) dan `exports/test_vectors/golden_out.hex` menggunakan `$readmemh`.
   - Bandingkan output Layer 1 RTL terhadap `exports/test_vectors/layer_dumps/img_XX_l1.hex` (`CHW`) sampai **0 mismatch**.

### B. Member 3 — Implementasi ASIC di LibreLane (`sky130A`)

1. **Tambahkan `weights_rom.v` ke `config.json` LibreLane** bersama `cnn_top.v` (tanpa SRAM macro).
2. **Jalankan flow hingga DRC 0 & LVS clean**, lalu lakukan **Gate-Level Simulation (GLS)** memakai `exports/test_vectors/`.
