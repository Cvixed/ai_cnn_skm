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
- `exports/test_vectors/images/` — Versi `.jpg` dari ke-20 gambar test vector:
  - `orig_img_00.jpg` .. `orig_img_19.jpg` & `test_vectors_orig_rgb_grid.jpg` (gambar asli CIFAR-10 `32×32 RGB`).
  - `test_img_00.jpg` .. `test_img_19.jpg` & `test_vectors_grid.jpg` (setelah preprocessing hardware `16×16 Grayscale`).
- `exports/test_vectors/golden_out.hex` — 20 lines of 25-char hex (`100-bit` word for `$readmemh`):
  `{2'b00, class_id[1:0], logit0[23:0], logit1[23:0], logit2[23:0], logit3[23:0]}`
- `exports/test_vectors/layer_dumps/img_XX_{conv1,pool1,conv2,pool2}.hex` — Intermediate `CHW`-ordered 2-digit hex dumps for RTL step-by-step verification.

### Preview Test Vector: Asli (`32×32 RGB`) vs Hardware (`16×16 Grayscale`)

| Original CIFAR-10 (`32×32 RGB`) | Hardware Preprocessed (`16×16 Grayscale`) |
| :---: | :---: |
| ![20 Original RGB Grid](exports/test_vectors/images/test_vectors_orig_rgb_grid.jpg) | ![20 RTL Test Vectors Grid](exports/test_vectors/images/test_vectors_grid.jpg) |

| Kelas | Original (`32×32 RGB`) | `16×16 Grayscale` |
| :--- | :---: | :---: |
| **`0: Cat`** (`img_00`) | ![Cat RGB](exports/test_vectors/images/orig_img_00.jpg) | ![Cat Gray](exports/test_vectors/images/test_img_00.jpg) |
| **`1: Dog`** (`img_05`) | ![Dog RGB](exports/test_vectors/images/orig_img_05.jpg) | ![Dog Gray](exports/test_vectors/images/test_img_05.jpg) |
| **`2: Deer`** (`img_10`) | ![Deer RGB](exports/test_vectors/images/orig_img_10.jpg) | ![Deer Gray](exports/test_vectors/images/test_img_10.jpg) |
| **`3: Horse`** (`img_15`) | ![Horse RGB](exports/test_vectors/images/orig_img_15.jpg) | ![Horse Gray](exports/test_vectors/images/test_img_15.jpg) |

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
   - **Conv1:** Akumulator `signed [23:0]` (`bias + MAC`) → ReLU (`acc <= 0 ? 0 : acc`) → `acc >>> 8` (`SHIFT_CONV1 = 8`) → clamp ke `[0, 127]` (`INT8`).
   - **Pool1:** `MaxPool 2×2` stride 2 pada `signed [7:0]`.
   - **Conv2:** Akumulator `signed [23:0]` (`bias + MAC`) → ReLU → `acc >>> 7` (`SHIFT_CONV2 = 7`) → clamp ke `[0, 127]` (`INT8`).
   - **Pool2 (GAP `5×5`):** Jumlahkan 25 piksel per channel → `sum >>> 4` (`GAP_SHIFT = 4`) → clamp ke `[-128, 127]` (`INT8`).
   - **FC1 & ArgMax:** Keluarkan 4 logit `signed [23:0]` dan pilih index terbesar (tie-break ke index terkecil `0..3`).
4. **Verifikasi Bit-Exact di Testbench:**
   - Muat `exports/test_vectors/test_img_00.hex` .. `test_img_19.hex` (256 baris `16×16` row-major) dan `exports/test_vectors/golden_out.hex` menggunakan `$readmemh`.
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
