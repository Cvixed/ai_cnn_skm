# 4×4 Grayscale 4-Class CNN (`cnn_pad0`) — INT8 Quantization, RTL & ASIC Pipeline

**Model Utama (`exports/`):** `cnn_pad0` (`Conv1 3×3, 1→8, pad=0 → Flatten(32) → FC1(32→4)`, **212 parameter**, **416 MACs/gambar**)  
**Target Hardware:** Intel/Terasic DE1-SoC (`Cyclone V 5CSEMA5F31C6` / Quartus Prime) & SkyWater 130nm ASIC (`sky130A`)  
**Application:** 4-Class CIFAR-10 Subset (`0: Cat`, `1: Dog`, `2: Deer`, `3: Horse`) at **`4×4` Grayscale (`0` padding)**

---

## Timeline Pengerjaan Tim (4 Minggu: 9 Des 2026 – 5 Jan 2027)

| Minggu | Periode | Fokus Utama | Tugas Utama per Anggota | Target / Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **Minggu 1** | **9–15 Des 2026** | **Spesifikasi Sistem & Model AI** | • **Member 1:** Fiksasi kontrak `4×4` Grayscale `INT8` (`0` padding), komparasi 4 kandidat model, fiksasi model utama **`cnn_pad0`**, dan ekspor final `exports/`.<br>• **Member 2 & 3:** Review kontrak port ROM (`weights_rom.v`) dan format test vector. | • Spesifikasi sistem final<br>• Folder `exports/` siap diintegrasikan |
| **Minggu 2** | **16–22 Des 2026** | **Desain RTL (`cnn_top.v`) & Simulasi Behavioral** | • **Member 2:** Membuat `cnn_top.v` (MSB flip, `Conv1 3×3 pad=0`, MAC `INT24`, `ReLU + >>> 7`, `FC1`, `ArgMax`) + instansiasi 4 ROM dari `exports/weights_rom.v`, lalu testbench `iverilog`/Questa/ModelSim.<br>• **Member 1:** Pendampingan debug layer `img_XX_conv1.hex` bila ada selisih logit. | • `cnn_top.v` selesai<br>• Simulasi behavioral **0 mismatch** pada 20/20 test vector |
| **Minggu 3** | **23–29 Des 2026** | **FPGA DE1-SoC (Quartus) & ASIC LibreLane (`sky130A`)** | • **Member 2:** Sintesis, pin assignment (`.qsf`/`.tcl`), kompilasi `.sof`, dan uji hardware di board **Intel DE1-SoC (`5CSEMA5F31C6`)** via **Quartus Prime**.<br>• **Member 3:** Setup `config.json` LibreLane (`cnn_top.v` + `weights_rom.v`) dan jalankan flow `Synthesis → Floorplan → Placement → CTS → Routing`. | • Bitstream `.sof` & uji FPGA DE1-SoC<br>• Layout `sky130A` **DRC 0 & LVS clean** |
| **Minggu 4** | **30 Des 2026 – 5 Jan 2027** | **Gate-Level Simulation (GLS), PPA & Laporan** | • **Member 2 & 3:** Jalankan **GLS** pada netlist hasil P&R `sky130A` memakai 20 test vector.<br>• **Semua Member:** Rekap data PPA final (Area, Timing/Fmax, Power dari `sky130A` & Quartus), grafik hasil, dan finalisasi laporan/slide LSI Design Contest. | • Netlist ASIC lulus **GLS bit-exact**<br>• Laporan & dek presentasi final siap |

---

## Hardware Preprocessing Contract (`RPi 5 / FPGA Wrapper -> cnn_top.v`)

1. **RGB `uint8` → Grayscale `uint8` (`32×32`):**
   $$Y = (R \gg 2) + (R \gg 4) + (G \gg 1) + (G \gg 4) + (B \gg 3)$$
2. **8×8 Average Downsample (`32×32 → 4×4`):**
   $$Y_4[r, c] = \left(\sum_{dr=0}^{7} \sum_{dc=0}^{7} Y[8r + dr,\ 8c + dc]\right) \gg 6$$
3. **`uint8` → Signed `INT8` (`[-128, 127]`):**
   $$\text{pixel\_int8} = \text{pixel\_uint8} - 128 \quad (\text{Verilog: } \{\sim\text{pixel\_in}[7],\ \text{pixel\_in}[6:0]\})$$

---

## Model Utama vs Model Pembanding (`4×4` Grayscale, `0` Padding, 60 Epochs)

Pipeline inti & Golden Model (`src/model.py`, `src/golden_model.py`, `exports/`) **khusus untuk CNN (`cnn_pad0`, `pad = 0`)**. Tiga model pembanding tetap tersimpan terpisah di [`src/alternative_models.py`](src/alternative_models.py) untuk keperluan benchmark/laporan ke dosen:

| Model | Lokasi di Repo | Topologi | Params (Folded) | MACs | Val Acc (FP32) | Test Acc (FP32) | Test Acc (INT8) | Macro-F1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Golden CNN (`cnn_pad0`)** *(Utama)* | `src/model.py` + `src/golden_model.py` | `Conv1(3×3, 1→8, pad=0) → Flat(32) → FC(32→4)` | **212** | **416** | 48.55% | 47.62% | **47.42%** | 46.54% |
| `cnn_wide` *(Pembanding)* | `src/alternative_models.py` | `Conv1(3×3, 1→16, pad=0) → Flat(64) → FC(64→4)` | 420 | 832 | 49.45% | 49.30% | 49.35% | 48.74% |
| `cnn_2x2` *(Pembanding)* | `src/alternative_models.py` | `Conv1(2×2, 1→16, pad=0) → Flat(144) → FC(144→4)` | 660 | 1,152 | 50.45% | 49.38% | 49.30% | 48.63% |
| `mlp_2layer` *(Pembanding)* | `src/alternative_models.py` | `Flatten(16) → FC(16→32) → FC(32→4)` | 676 | 640 | 50.90% | 50.02% | 49.83% | 49.18% |

---

## Preview Dataset (`32×32 RGB` Asli vs `4×4 Grayscale` Hardware)

Dataset menggunakan 4 kelas dari CIFAR-10 (`Cat`, `Dog`, `Deer`, `Horse` — 24.000 gambar total: 18.000 train, 2.000 val, 4.000 test):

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

## Detail Golden Model Aktif di `exports/` (`cnn_pad0` — `47.42%` INT8, `212` Params, `416` MACs)

- **FP32 ↔ INT8 Prediction Agreement:** `98.18%` (`SHIFT_CONV1 = 7`)
- **INT24 Max `|acc|` (Test Split):** `conv1 = 26,677`, `fc1 = 33,116` (limit `8,388,607`, **0 overflow**)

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

## Panduan Pengerjaan & Integrasi per Anggota Tim

> **Penting:** **Member 2** & **Member 3** tidak perlu menjalankan Python atau training ulang. Cukup ambil seluruh file di folder [`exports/`](exports/).

### 1. Member 1 — AI Model & Verification Lead (Sudah Siap / Pemeliharaan)

Jika suatu saat ingin melatih ulang Golden Model CNN (`pad=0`):
```bash
python src/train.py --no-download --epochs 60
python src/export_artifacts.py --no-download
python src/verify_pipeline.py --no-download
python src/evaluate_metrics.py
```
*(Untuk menjalankan ulang 3 model pembanding yang terpisah dari Golden Model: `python src/alternative_models.py --arch all --no-download --epochs 60`.)*

**Checklist Member 1 untuk membantu tim:**
- Pastikan [`exports/weights_rom.v`](exports/weights_rom.v) dan [`exports/test_vectors/`](exports/test_vectors/) sinkron di GitHub.
- Bantu Member 2 mencocokkan nilai intermediate `Conv1` dengan `exports/test_vectors/layer_dumps/img_XX_conv1.hex` jika hasil RTL masih berbeda dari `golden_out.hex`.

---

### 2. Member 2 — Desain RTL (`cnn_top.v`), Testbench & FPGA Intel DE1-SoC (Quartus Prime)

#### Langkah 1: Salin File dari `exports/` ke Project RTL / Quartus Prime
Salin file berikut ke direktori project RTL Anda:
- [`exports/weights_rom.v`](exports/weights_rom.v) — berisi 4 modul ROM Verilog-2005 murni (tanpa `$readmemh` bobot dan tanpa SRAM macro).
- [`exports/test_vectors/test_img_00.hex`](exports/test_vectors/test_img_00.hex) s/d `test_img_19.hex` — 20 gambar uji (`16` baris/file, 2-digit hex `INT8` row-major `4×4`).
- [`exports/test_vectors/golden_out.hex`](exports/test_vectors/golden_out.hex) — 20 baris output ekspektasi (`25` karakter hex = `100-bit`).
- [`exports/test_vectors/layer_dumps/img_00_conv1.hex`](exports/test_vectors/layer_dumps/img_00_conv1.hex) s/d `img_19_conv1.hex` — output `Conv1` (`32` baris/file, urutan `CHW`) untuk debug tahap demi tahap.

#### Langkah 2: Instansiasi ke-4 Modul ROM di `cnn_top.v` (Siap Copy-Paste)
```verilog
// Wire alamat & data sesuai exports/weights_rom.v (cnn_pad0, 212 params)
wire [6:0] c1_w_addr;   // oc*9 + kr*3 + kc  (0..71)
wire signed [7:0]  c1_w_data;
wire [2:0] c1_b_addr;   // oc               (0..7)
wire signed [23:0] c1_b_data;

wire [6:0] fc_w_addr;   // oc*32 + ic       (0..127)
wire signed [7:0]  fc_w_data;
wire [1:0] fc_b_addr;   // oc               (0..3)
wire signed [23:0] fc_b_data;

conv1_weights_rom u_c1_w (.addr(c1_w_addr), .data(c1_w_data));
conv1_biases_rom  u_c1_b (.addr(c1_b_addr), .data(c1_b_data));
fc1_weights_rom   u_fc_w (.addr(fc_w_addr), .data(fc_w_data));
fc1_biases_rom    u_fc_b (.addr(fc_b_addr), .data(fc_b_data));
```

#### Langkah 3: Aturan Aritmetika Fixed-Point di `cnn_top.v` (`cnn_pad0`)
Pastikan urutan perhitungan di RTL sama persis dengan Golden Model Python:
1. **Input Pixel (opsional bila input masih `uint8 [0..255]`):**
   Jika dari kamera/wrapper masih `uint8`, ubah ke `INT8 [-128..127]` dengan membalik MSB:
   ```verilog
   wire signed [7:0] pixel_int8 = {~pixel_in[7], pixel_in[6:0]};
   ```
   *(Catatan: isi `test_img_XX.hex` sudah berbentuk `INT8` bertanda `[-128..127]`.)*
2. **`Conv1` (`4×4×1 → 2×2×8`, `kernel 3×3`, `padding = 0` / Valid):**
   - Loop `oc = 0..7`, `r = 0..1`, `c = 0..1`:
     - Mulai `acc = {{...}, c1_b_data}` (`signed [23:0]`, atau akumulasi lebar `signed [31:0]` lalu saturasi ke `INT24`).
     - Untuk `kr = 0..2`, `kc = 0..2`: `acc = acc + img[r+kr][c+kc] * c1_w_data` (`addr = oc*9 + kr*3 + kc`).
     - **ReLU & Arithmetic Right Shift (`SHIFT_CONV1 = 7`):**
       ```verilog
       // Wajib pakai >>> (arithmetic shift) pada tipe signed!
       wire signed [23:0] shifted = (acc <= 24'sd0) ? 24'sd0 : (acc >>> 7);
       wire signed [7:0]  act_out = (shifted > 24'sd127) ? 8'sd127 : shifted[7:0];
       ```
     - Simpan `act_out` pada indeks `CHW`: `ic = (oc * 2 + r) * 2 + c` (`0..31`).
3. **`FC1` (`32 → 4`) & `ArgMax`:**
   - Loop `oc = 0..3`:
     - Mulai `acc_fc = fc_b_data` (`addr = oc`).
     - Untuk `ic = 0..31`: `acc_fc = acc_fc + flat[ic] * fc_w_data` (`addr = oc*32 + ic`).
     - Keluarkan 4 logit `signed [23:0]` (`logit0..logit3`).
   - **ArgMax:** pilih `oc` dengan nilai logit terbesar; jika seri (*tie*), pilih indeks terkecil (`0` → `1` → `2` → `3`).

#### Langkah 4: Cara Verifikasi di Testbench (`$readmemh`) & Uji Intel DE1-SoC (Quartus)
```verilog
reg signed [7:0] img_mem [0:15];
reg [99:0] golden_mem [0:19]; // 25 char hex = 100 bit

initial begin
    $readmemh("exports/test_vectors/golden_out.hex", golden_mem);
    $readmemh("exports/test_vectors/test_img_00.hex", img_mem);
    // Unpack baris ke-i:
    // exp_class = golden_mem[i][97:96];
    // exp_l0    = golden_mem[i][95:72];
    // exp_l1    = golden_mem[i][71:48];
    // exp_l2    = golden_mem[i][47:24];
    // exp_l3    = golden_mem[i][23:0];
end
```
- **Simulasi cepat di terminal (Icarus Verilog, sudah ada [`rtl/tb_cnn_top.v`](rtl/tb_cnn_top.v) & [`rtl/tb_cnn_full4k.v`](rtl/tb_cnn_full4k.v)):**
  ```bash
  # 1. Uji 20 test vector + layer dump Conv1 + waveform:
  iverilog -o sim.vvp rtl/cnn_top.v rtl/conv_layer_4x4.v rtl/conv3x3.v rtl/fc_argmax.v rtl/mac.v rtl/relu.v rtl/weights_rom.v rtl/tb_cnn_top.v
  vvp sim.vvp

  # 2. Uji penuh 4.000 gambar test (akurasi & confusion matrix RTL):
  iverilog -o sim4k.vvp rtl/cnn_top.v rtl/conv_layer_4x4.v rtl/conv3x3.v rtl/fc_argmax.v rtl/mac.v rtl/relu.v rtl/weights_rom.v rtl/tb_cnn_full4k.v
  vvp sim4k.vvp
  ```
- **Hasil Verifikasi RTL Terkini (Terverifikasi di `iverilog`):**
  - `tb_cnn_top.v`: **PASS `20/20`** (`conv1_err = 0`, latency **`680` cycles** / `13.6 µs` @ 50 MHz).
  - `tb_cnn_full4k.v`: **RTL vs Golden Agreement `4000/4000 (100.00%)`**, **RTL Accuracy `1897/4000 (47.42%)`**, `0` timeouts.
  - Perbaikan `rtl/conv3x3.v`: `clear` dan `compute` dibuat kombinasional agar suku pertama (`a0 * w0`) tidak terlewat.
- **Implementasi FPGA (Intel Quartus Prime — Terasic DE1-SoC `5CSEMA5F31C6`):**
  1. Buat New Project di **Quartus Prime Lite** (pastikan family **Cyclone V** terinstal) dan pilih device **`5CSEMA5F31C6`**.
  2. Tambahkan seluruh file RTL dari `rtl/` (`cnn_top.v`, `conv_layer_4x4.v`, `conv3x3.v`, `fc_argmax.v`, `mac.v`, `relu.v`, `weights_rom.v`) dan modul wrapper I/O DE1-SoC (`CLOCK_50`, `SW`, `KEY`, `LEDR`, `HEX0..HEX5`, atau UART/HPS sesuai desain).
  3. Import pin assignment DE1-SoC (`.qsf` / `.tcl` untuk `5CSEMA5F31C6`) lewat **Pin Planner** atau *Tcl Scripts*.
  4. Jalankan **Analysis & Synthesis** → **Fitter (Place & Route)** → **Assembler** → **Program Device (USB-Blaster)** dengan file `.sof`, lalu catat penggunaan **ALM, Register, DSP, dan Fmax** dari *Compilation Report* & *Timing Analyzer* untuk laporan.

---

### 3. Member 3 — Implementasi ASIC LibreLane (`sky130A`) & Gate-Level Simulation (GLS)

#### Langkah 1: Siapkan Folder Proyek LibreLane
Gunakan seluruh modul RTL di [`rtl/`](rtl/) (`cnn_top.v`, `conv_layer_4x4.v`, `conv3x3.v`, `fc_argmax.v`, `mac.v`, `relu.v`, `weights_rom.v`), lalu buat `config.json`:

```json
{
  "DESIGN_NAME": "cnn_top",
  "VERILOG_FILES": [
    "dir::rtl/cnn_top.v",
    "dir::rtl/conv_layer_4x4.v",
    "dir::rtl/conv3x3.v",
    "dir::rtl/fc_argmax.v",
    "dir::rtl/mac.v",
    "dir::rtl/relu.v",
    "dir::rtl/weights_rom.v"
  ],
  "PDK": "sky130A",
  "STD_CELL_LIBRARY": "sky130_fd_sc_hd",
  "CLOCK_PORT": "clk",
  "CLOCK_PERIOD": 20.0,
  "FP_CORE_UTIL": 45
}
```
*(Sesuaikan nama `"CLOCK_PORT"` dengan port clock di `cnn_top.v`, dan atur `"CLOCK_PERIOD"` dalam ns — misal `20.0` ns = 50 MHz — atau `"FP_CORE_UTIL"` bila routing padat.)*

#### Langkah 2: Jalankan Flow LibreLane (`sky130A`) Tanpa SRAM Macro
- Karena `weights_rom.v` memakai `case (addr)` Verilog-2005 murni, Yosys otomatis mensintesis seluruh bobot & bias menjadi standard cell `sky130_fd_sc_hd` (tidak perlu SRAM compiler, macro LEF/LIB, atau konfigurasi PDN macro).
- Masuk ke environment Nix LibreLane lalu jalankan flow klasik:
  ```bash
  nix-shell
  librelane config.json
  ```
- **Target Signoff:** Periksa laporan akhir di folder `runs/<run_tag>/final/` dan pastikan:
  - **Magic DRC = 0 errors**
  - **Netgen LVS = Clean (0 mismatch)**
  - **STA (Setup & Hold Slack) >= 0** (tidak ada timing violation)
  - Catat total **Die Area / Core Area (`µm²`)**, jumlah standard cell, **Fmax**, dan estimasi **Total Power (`mW`)** untuk laporan PPA.

#### Langkah 3: Gate-Level Simulation (GLS)
Jalankan ulang [`rtl/tb_cnn_top.v`](rtl/tb_cnn_top.v) menggunakan netlist hasil sintesis/P&R (`runs/.../final/nl/cnn_top.nl.v`) bersama model cell `sky130_fd_sc_hd.v` dan flag `-DGLS`:
```bash
iverilog -DFUNCTIONAL -DSIM -DGLS -o gls.vvp \
  $PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd/verilog/primitives.v \
  $PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd/verilog/sky130_fd_sc_hd.v \
  final/nl/cnn_top.nl.v rtl/tb_cnn_top.v
vvp gls.vvp
```
*(Target: tetap **0 mismatch** pada seluruh 20 test vector `golden_out.hex`.)*

---

## Referensi Belajar & Repo Publik (GitHub, Docs & YouTube)

### Untuk Member 2 (Verilog CNN Accelerator, Testbench & Intel DE1-SoC Quartus Prime)
- **GitHub — DE1-SoC (`5CSEMA5F31C6`) Pin Assignments & Top-Level Files:**  
  https://github.com/sahandKashani/Altera-FPGA-top-level-files *(template `.tcl`/pin assignment siap pakai untuk board DE1-SoC)*
- **GitHub — Template Verilog Quartus & ModelSim Tutorials:**  
  https://github.com/erdemtuna/verilog-quartus-tutorials
- **GitHub — Serial MAC CNN Accelerator + PyTorch Golden Model:**  
  https://github.com/ramansh007/fpga-cnn-accelerator *(contoh arsitektur 1-MAC serial, fixed-point INT8, & verifikasi vs Python golden model)*
- **GitHub — Synthesizable CNN Verilog di FPGA (Fixed-Point Q1.7):**  
  https://github.com/mjao1/cnn-fpga
- **Latihan Interaktif Verilog HDL:**  
  https://hdlbits.01xz.net/
- **Video Tutorial YouTube:**
  - [Programming DE1-SoC using Quartus Prime](https://www.youtube.com/watch?v=o3oSdKru3cE)
  - [DE1-SoC Quartus Prime Verilog Tutorial (Pencarian)](https://www.youtube.com/results?search_query=DE1-SoC+Quartus+Prime+Verilog+tutorial)
  - [Quartus Prime ModelSim / Questa Verilog Simulation (Pencarian)](https://www.youtube.com/results?search_query=Quartus+Prime+ModelSim+Questa+Verilog+simulation+tutorial)
  - [Icarus Verilog & GTKWave Testbench Tutorial (Pencarian)](https://www.youtube.com/results?search_query=Icarus+Verilog+gtkwave+testbench+tutorial)
  - [CNN Accelerator Verilog FPGA Tutorial (Pencarian)](https://www.youtube.com/results?search_query=CNN+accelerator+Verilog+FPGA+tutorial)

### Untuk Member 3 (LibreLane / OpenLane `sky130A` & GLS)
- **GitHub Resmi LibreLane (RTL-to-GDSII Flow):**  
  https://github.com/librelane/librelane
- **Dokumentasi Resmi & Getting Started LibreLane (`sky130A`):**  
  https://librelane.readthedocs.io/
- **GitHub Template Proyek Sky130 (Referensi Struktur ASIC):**  
  https://github.com/chipfoundry/caravel_user_project
- **GitHub Legacy OpenLane (Referensi Flow & Script Tambahan):**  
  https://github.com/efabless/openlane
- **Video Tutorial YouTube (Kata Kunci Pencarian Langsung):**
  - [Getting Started with LibreLane for Open-Source Physical Design](https://www.youtube.com/results?search_query=LibreLane+sky130+tutorial)
  - [OpenLane Sky130 RTL-to-GDSII Walkthrough](https://www.youtube.com/results?search_query=OpenLane+sky130+flow+walkthrough)
  - [Gate Level Simulation Icarus Verilog Sky130](https://www.youtube.com/results?search_query=gate+level+simulation+iverilog+sky130)
