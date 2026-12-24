# Eksperimen Jalur A (`4×4 Grayscale`): Kurasi Dataset Ikon/Siluet & Pencarian Arsitektur CNN Terbaik

Folder ini terisolasi dari kode utama (`src/` dan `rtl/`) untuk menguji berbagai dataset publik (`Cat`, `Dog`, `Deer`, `Horse`) dan mencari arsitektur CNN `INT8` terbaik pada input **`4×4 Grayscale`** sebelum migrasi ke sistem utama.

---

## 1. Perbandingan Akurasi Tiap Dataset (`4×4 Grayscale`, `TinyCNN_pad0` 212 Params)

Semua pembagian **Train / Val / Test** dilakukan pada level gambar mentah sebelum augmentasi agar bebas *data leakage*.

| Dataset | Jumlah Mentah (`Cat/Dog/Deer/Horse`) | Train (FP32) | Val (FP32) | Test (FP32) | **Test (INT8)** | Overfit Gap |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Emoji Icons** (`OpenMoji+Twemoji+Noto`) [Raw] | `44 / 12 / 4 / 12` (72) | 84.78% | 72.73% | 66.67% | **66.67%** | 12.06% |
| **PhyloPic Silhouettes** [Train-Only Aug 150/cls] | `21 / 50 / 29 / 7` (107 raw) | 85.00% | 81.25% | 63.64% | **63.64%** | 3.75% |
| **MPEG-7 CE-Shape-1** *(3 kelas: Dog/Deer/Horse)* | `0 / 20 / 20 / 20` (60) | 100.00% | 73.33% | 73.33% | **73.33%** *(CV)* | 26.67% |
| **Sketchy Sketches** [Thin Contour] | `692 / 692 / 568 / 738` (2,690) | 53.03% | 47.77% | 48.76% | **46.78%** | 5.26% |
| **Sketchy Photos** [GrabCut Silhouette] | `100 / 100 / 100 / 100` (400) | 51.15% | 43.33% | 31.25% | **28.75%** | 7.82% |
| **Kaggle Animal-90** [GrabCut Silhouette] | `60 / 60 / 60 / 60` (240) | 53.21% | 47.22% | 45.83% | **45.83%** | 5.98% |
| **Hybrid Patterns** (`Sketchy+PhyloPic+Emoji`) | `757 / 754 / 601 / 757` (2,869) | 54.21% | 48.26% | 45.94% | **47.80%** | 5.95% |
| **Kaggle Pixel-Art** *(16×16 RPG Sprites→4×4, ref)* | `1000×4` kelas (4,000) | 88.75% | 86.52% | 86.00% | **85.83%** | 2.22% |

---

## 2. Pencarian 13 Arsitektur CNN `4×4 Grayscale` (`FP32` + `INT8`)

Diuji pada **Bank 643 Ikon & Siluet Desainer Bersih** (`Iconify` 417 + `PhyloPic` 154 + `Emoji` 72) serta referensi **3.200 Pixel-Art `4×4`** (lihat [results/cnn_arch_search.json](results/cnn_arch_search.json) dan [results/winner_verification.json](results/winner_verification.json)):

| Arsitektur CNN | Params | MACs | 643 Ikon GroupSplit (`INT8`) | 643 Ikon Raw 4-Fold (`INT8`) | 643 Ikon + Reg (`INT8` / Gap) | Pixel-Art 3.200 (`INT8` / Gap) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A10_CNN_2Layer_3x3p1_3x3p0`** 🏆 | `1,508` | `5,952` | **69.67%** *(FP32: 71.38%)* | **70.91%** *(FP32: 72.78%)* | **72.16%** / 20.29% | **95.66%** / **3.71%** |
| **`A03_CNN_3x3p0_32ch`** *(1-Layer `pad=0`)* | `836` | `1,664` | 67.50% | 70.60% | **71.22%** / 8.64% | **91.31%** / **3.15%** |
| **`A05_CNN_3x3p1_16ch_Pool2`** | `420` | `2,560` | 64.70% | **71.23%** | 69.21% / **2.91%** | 86.69% / **1.84%** |
| `A11_CNN_2Layer_2x2p0_2x2p0` *(0-pad)* | `828` | `2,592` | 68.11% | 69.83% | 69.67% / 16.89% | **93.78%** / 4.09% |
| `A13_CNN_2x2p0_16ch_HidFC` | `2,468` | `2,944` | **70.44%** | 69.36% | — | 94.97% / 4.07% |
| `A01_CNN_3x3p0_8ch` *(RTL saat ini)* | `212` | `416` | 64.69% | 66.40% | 65.15% / **1.60%** | 84.81% / **1.64%** |

---

## 3. Kebutuhan Jumlah Dataset (`A10` vs `A01`, Pixel-Art `4×4`)

| Train Size (`Per Kelas`) | `A10_2Layer` INT8 | `A10` Overfit Gap | `A01_RTL` INT8 | `A01` Overfit Gap |
| :---: | :---: | :---: | :---: | :---: |
| `80` (`20`/cls) | 72.00% | 21.70% | 68.17% | 13.37% |
| `320` (`80`/cls) | 85.17% | 14.26% | 71.50% | 7.96% |
| `600` (`150`/cls) | 90.67% | 9.48% | 78.00% | 6.14% |
| **`1,000` (`250`/cls)** | **93.67%** | **4.79%** | 85.17% | **3.24%** |
| **`2,799` (`699`/cls)** | **97.67%** | **1.38%** | 84.00% | **1.34%** |

---

## 4. Reproduksi Eksperimen

```powershell
# 1. Unduh dataset dasar (MPEG-7, Emoji, Kaggle Animal-90 & Pixel-Art)
D:\ai_cnn_skm\.venv\Scripts\python.exe exp_icon_4x4\src\fetch_all.py
D:\ai_cnn_skm\.venv\Scripts\python.exe exp_icon_4x4\src\fetch_sketchy.py

# 2. Unduh ikon desainer terkurasi (Iconify + PhyloPic expanded)
D:\ai_cnn_skm\.venv\Scripts\python.exe exp_icon_4x4\src\fetch_iconify_curated.py

# 3. Jalankan benchmark semua dataset & pencarian 13 arsitektur CNN
D:\ai_cnn_skm\.venv\Scripts\python.exe exp_icon_4x4\src\run_all_benchmarks.py
D:\ai_cnn_skm\.venv\Scripts\python.exe exp_icon_4x4\src\cnn_arch_search.py
D:\ai_cnn_skm\.venv\Scripts\python.exe exp_icon_4x4\src\verify_winner_cnn.py
```
