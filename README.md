# 4×4 Grayscale 4-Class CNN — INT8 Quantization & RTL Verification Pipeline

**Role:** Member 1 — AI Model & Verification Lead  
**Target Hardware:** AMD Spartan-7 (`XC7S25CSGA225-1` / ZERO7) & SkyWater 130nm ASIC (`sky130A`)  
**Application:** 4-Class Subset (`0: Cat`, `1: Dog`, `2: Deer`, `3: Horse`) at `4×4` Grayscale

---

## Hardware Preprocessing Contract (`RPi 5 / FPGA Wrapper -> cnn_top.v`)

1. **RGB `uint8` → Grayscale `uint8` (`32×32`):**
   $$Y = (R \gg 2) + (R \gg 4) + (G \gg 1) + (G \gg 4) + (B \gg 3)$$
2. **8×8 Average Downsample (`32×32 → 4×4`):**
   $$Y_4[r, c] = \left(\sum_{dr=0}^{7} \sum_{dc=0}^{7} Y[8r + dr,\ 8c + dc]\right) \gg 6$$
   *(If you provide `4×4` images directly in a custom dataset folder, step 2 is skipped.)*
3. **`uint8` → Signed `INT8` (`[-128, 127]`):**
   $$\text{pixel\_int8} = \text{pixel\_uint8} - 128 \quad (\text{Verilog: } \{\sim\text{pixel\_in}[7],\ \text{pixel\_in}[6:0]\})$$

---

## CNN Architecture (`1,316` Parameters Total)

| Layer | Type | Kernel / Stride | Padding | Input | Output | Hardware Quantization |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Input** | Stream | - | - | `4×4×1` | `4×4×1` | `INT8` (`[-128, 127]`) |
| **Conv1** | Conv2D | `3×3`, stride 1 | Zero-pad (`1`) | `4×4×1` | `4×4×8` | `INT24` MAC + `ReLU` + `>>> SHIFT_CONV1` → clamp `[0, 127]` |
| **Pool1** | MaxPool2D | `2×2`, stride 2 | Valid (`0`) | `4×4×8` | `2×2×8` | `INT8` |
| **Conv2** | Conv2D | `3×3`, stride 1 | Zero-pad (`1`) | `2×2×8` | `2×2×16` | `INT24` MAC + `ReLU` + `>>> SHIFT_CONV2` → clamp `[0, 127]` |
| **Pool2** | GlobalAvgPool | `2×2` | - | `2×2×16` | `1×1×16` | `sum(4 pixels) >>> 2`, clamp `[-128, 127]` |
| **FC1** | Linear | `16 → 4` | - | `16` | `4` | Raw signed `INT24` logits → `ArgMax` (tie-break lowest index) |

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

## Hasil Evaluasi & Detail Confusion Matrix (`4×4` Golden Model)

Evaluasi penuh pada **4.000 gambar test** (`1.000` per kelas) menggunakan emulator integer bit-exact ([`src/golden_model.py`](src/golden_model.py)) dan parameter terkuantisasi ([`exports/model_params.json`](exports/model_params.json), [`exports/test_vectors/golden_out.hex`](exports/test_vectors/golden_out.hex)):

- **FP32 Test Accuracy:** `50.25%` (`Macro-F1: 50.06%`)
- **INT8 Golden Model Test Accuracy:** `50.38%` (`Macro-Precision: 50.83%`, `Macro-Recall: 50.38%`, `Macro-F1: 50.10%`)
- **FP32 vs INT8 Prediction Agreement:** `97.25%` (`accuracy_drop = -0.13%`)
- **Quantization Shifts:** `SHIFT_CONV1 = 7`, `SHIFT_CONV2 = 6`, `GAP_SHIFT = 2`
- **INT24 Max `|acc|` (Test Split):** `conv1 = 26,030`, `conv2 = 23,883`, `fc1 = 15,698` (limit `8,388,607`, **0 overflow**)

### Per-Class Breakdown (`INT8 Golden Model`, `N = 4,000`)

| Kelas | Actual Positive | TP | FP | FN | TN | Predicted Positive | Precision | Recall | Specificity | FPR | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cat** | 1000 | 514 | 710 | 486 | 2290 | 1224 | 41.99% | 51.40% | 76.33% | 23.67% | 46.22% |
| **Dog** | 1000 | 359 | 357 | 641 | 2643 | 716 | 50.14% | 35.90% | 88.10% | 11.90% | 41.84% |
| **Deer** | 1000 | 618 | 523 | 382 | 2477 | 1141 | 54.16% | 61.80% | 82.57% | 17.43% | 57.73% |
| **Horse** | 1000 | 524 | 395 | 476 | 2605 | 919 | 57.02% | 52.40% | 86.83% | 13.17% | 54.61% |

### Confusion Matrix (`INT8 Golden Model`, Baris = Actual, Kolom = Predicted)

| Actual \ Pred | Cat | Dog | Deer | Horse |
| :--- | :---: | :---: | :---: | :---: |
| **Cat** | **514** | 202 | 176 | 108 |
| **Dog** | 353 | **359** | 153 | 135 |
| **Deer** | 164 | 66 | **618** | 152 |
| **Horse** | 193 | 89 | 194 | **524** |

### Preview 20 RTL Test Vectors (Golden Model vs Original)

| Original (`32×32 RGB`) | `4×4` Golden Model Test Vectors |
| :---: | :---: |
| ![20 Original RGB Grid](exports/test_vectors/images/test_vectors_orig_rgb_grid.jpg) | ![20 RTL Test Vectors Grid](exports/test_vectors/images/test_vectors_grid.jpg) |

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
- `exports/test_vectors/test_img_00.hex` .. `test_img_19.hex` — 20 balanced test images (5 per class), **16 lines** of 2-digit uppercase two's-complement hex (row-major `4×4`).
- `exports/test_vectors/images/` — Versi `.jpg` dari ke-20 gambar test vector:
  - `orig_img_00.jpg` .. `orig_img_19.jpg` & `test_vectors_orig_rgb_grid.jpg` (gambar asli `32×32 RGB`).
  - `test_img_00.jpg` .. `test_img_19.jpg` & `test_vectors_grid.jpg` (setelah preprocessing hardware `4×4 Grayscale`).
- `exports/test_vectors/golden_out.hex` — 20 lines of 25-char hex (`100-bit` word for `$readmemh`):
  `{2'b00, class_id[1:0], logit0[23:0], logit1[23:0], logit2[23:0], logit3[23:0]}`
- `exports/test_vectors/layer_dumps/img_XX_{conv1,pool1,conv2,pool2}.hex` — Intermediate `CHW`-ordered 2-digit hex dumps for RTL step-by-step verification (`128`, `32`, `64`, and `16` lines respectively).

---

## Quick Start (Local Terminal & Google Colab)

### Local (Windows / WSL2)

Activate `.venv` or use `.venv\Scripts\python.exe` directly:

**Using local CIFAR-10 (`data/cifar-10-batches-py`):**
```bash
python src/train.py --no-download
python src/export_artifacts.py --no-download
python src/verify_pipeline.py --no-download
python src/evaluate_metrics.py
```

**Using your own custom image folder (`data/custom/{cat,dog,deer,horse}/`):**
```bash
python src/train.py --custom-dir data/custom
python src/export_artifacts.py --custom-dir data/custom
python src/verify_pipeline.py --custom-dir data/custom
python src/evaluate_metrics.py --custom-dir data/custom
```

### Google Colab
Open `notebooks/cnn_pipeline_colab.ipynb` in Colab (from the repository folder) and run all cells.

---

## Step-by-Step Team Integration Guide (RTL & LibreLane `sky130A`)

Tim (**Member 2** & **Member 3**) cukup menggunakan isi folder `exports/` tanpa perlu menjalankan ulang skrip Python.

### A. Member 2 — Integrasi & Verifikasi RTL (`cnn_top.v`)

1. **Salin/Include File dari `exports/`:**
   - Tambahkan `exports/weights_rom.v` ke project RTL Anda bersama `cnn_top.v`.
   - Tidak ada SRAM macro atau `$readmemh` untuk bobot — seluruh 1.316 parameter sudah berbentuk ROM kombinasional Verilog-2005 (`always @(*) case (addr)`).
2. **Instansiasi 6 Modul ROM:**
   - `conv1_weights_rom` (`addr[6:0] = oc*9 + kr*3 + kc`, output `signed [7:0]`)
   - `conv1_biases_rom` (`addr[2:0] = oc`, output `signed [23:0]`)
   - `conv2_weights_rom` (`addr[10:0] = ((oc*8 + ic)*3 + kr)*3 + kc`, output `signed [7:0]`)
   - `conv2_biases_rom` (`addr[3:0] = oc`, output `signed [23:0]`)
   - `fc1_weights_rom` (`addr[5:0] = oc*16 + ic`, output `signed [7:0]`)
   - `fc1_biases_rom` (`addr[1:0] = oc`, output `signed [23:0]`)
3. **Samakan Konstanta Shift & Aritmetika Fixed-Point:**
   Sesuai header `exports/weights_rom.v` dan `exports/model_params.json`:
   - **Input Pixel:** `uint8` `[0, 255]` → `signed [7:0]` via flip MSB (`{~pixel_in[7], pixel_in[6:0]}`).
   - **Conv1 (`4×4×1 → 4×4×8`, zero-pad 1):** Akumulator `signed [23:0]` (`bias + MAC`) → ReLU (`acc <= 0 ? 0 : acc`) → `acc >>> SHIFT_CONV1` → clamp ke `[0, 127]` (`INT8`).
   - **Pool1:** `MaxPool 2×2` stride 2 pada `signed [7:0]` (`4×4×8 → 2×2×8`).
   - **Conv2 (`2×2×8 → 2×2×16`, zero-pad 1):** Akumulator `signed [23:0]` (`bias + MAC`) → ReLU → `acc >>> SHIFT_CONV2` → clamp ke `[0, 127]` (`INT8`).
   - **Pool2 (GAP `2×2`):** Jumlahkan 4 piksel per channel → `sum >>> 2` (`GAP_SHIFT = 2`) → clamp ke `[-128, 127]` (`INT8`).
   - **FC1 & ArgMax:** Keluarkan 4 logit `signed [23:0]` dan pilih index terbesar (tie-break ke index terkecil `0..3`).
4. **Verifikasi Bit-Exact di Testbench:**
   - Muat `exports/test_vectors/test_img_00.hex` .. `test_img_19.hex` (16 baris `4×4` row-major) dan `exports/test_vectors/golden_out.hex` menggunakan `$readmemh`.
   - Jika ada selisih logit atau kelas prediksi, bandingkan output RTL layer demi layer terhadap `exports/test_vectors/layer_dumps/img_XX_{conv1,pool1,conv2,pool2}.hex` (urutan `CHW`) sampai **0 mismatch** pada seluruh 20 gambar uji.

### B. Member 3 — Implementasi ASIC di LibreLane (`sky130A`)

1. **Tambahkan `weights_rom.v` ke `config.json` LibreLane:**
   Masukkan `weights_rom.v` ke dalam `VERILOG_FILES` bersama seluruh file RTL `cnn_top.v`:
   ```json
   "VERILOG_FILES": [
     "dir::src/cnn_top.v",
     "dir::src/weights_rom.v"
   ]
   ```
2. **Sintesis Tanpa SRAM Macro:**
   - Karena `weights_rom.v` menggunakan `case (addr)` murni Verilog-2005, Yosys di LibreLane otomatis mensintesis seluruh bobot & bias menjadi standard cell `sky130A`.
   - Tidak perlu SRAM compiler, macro LEF/LIB eksternal, ataupun konfigurasi PDN khusus macro.
3. **Jalankan Flow LibreLane (`sky130A`):**
   - Set `CLOCK_PORT`, `CLOCK_PERIOD`, serta `FP_CORE_UTIL` / `DIE_AREA` sesuai target timing dan area datapath.
   - Jalankan flow hingga selesai (`Synthesis → Floorplan → Placement → CTS → Routing → Magic DRC & Netgen LVS`) dan pastikan **DRC 0 & LVS clean**.
4. **Gate-Level Simulation (GLS):**
   - Jalankan ulang testbench Member 2 pada netlist hasil sintesis/P&R LibreLane dengan `exports/test_vectors/test_img_00.hex`–`test_img_19.hex` dan `exports/test_vectors/golden_out.hex` untuk memverifikasi hasil ASIC tetap **bit-exact**.

### C. Jika Model Di-retrain / Di-update
Jika ada pembaruan training model, jalankan ulang:
```bash
python src/train.py
python src/export_artifacts.py
python src/verify_pipeline.py
```
Lalu salin/pull ulang folder `exports/` ke workspace RTL & LibreLane (periksa nilai `SHIFT_CONV1` dan `SHIFT_CONV2` di header `exports/weights_rom.v` bila ada perubahan).
