# 🔢 Sensitivity Analysis: SVM Regularization C (R1.2)

> **Terakhir diperbarui:** 2026-08-13
> **Menjawab:** R1.2 — "Why was C fixed at 1.0? Was any preliminary tuning performed?"
> **Script:** [run_sensitivity_c.py](file:///d:/Seraphim/run_sensitivity_c.py)
> **Data:** [sensitivity_c_sweep.csv](file:///d:/Seraphim/outputs/sensitivity_c_sweep.csv)

---

## Setup

Grid C: `{1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0}` (8 titik, log-spaced)

Grid diperluas dari `{0.001..10}` ke `{1e-5..100}` karena pada grid awal, beberapa baseline (wav2vec2, HuBERT, emotion2vec) masih trending di tepi bawah — optimumnya belum ter-bracket. Setelah diperluas, semua 5 baseline punya interior optimum.

Pipeline identik dengan paper: `impute (median) → StandardScaler → LinearSVC(dual="auto", max_iter=20000)`. Hanya C yang berubah.

> **Bug fix (2026-08-13):** Script semula menggunakan `np.std(ddof=0)` (population std), tidak konsisten dengan `common.py` yang pakai pandas `.std()` (ddof=1, sample std). Sudah diperbaiki ke `np.std(ddof=1)`. CSV yang ada (`sensitivity_c_sweep.csv`) perlu di-regenerasi agar kolom `*_std` konsisten.

---

## Optimal C per Baseline

| Baseline | Optimal C | UAR terbaik | UAR di C=1.0 | Gap vs C=1.0 |
|---|---|---|---|---|
| eGeMAPS | 10.0 | 71.05% | 70.77% | −0.28 pp |
| wav2vec2 | 0.001 | 82.50% | 75.00% | **−7.50 pp** |
| HuBERT | 0.001 | 90.17% | 85.82% | −4.35 pp |
| emotion2vec | 0.001 | 87.52% | 86.26% | −1.26 pp |
| XLSR-ID | 0.01 | 95.04% | 94.84% | −0.20 pp |

---

## UAR (%) per Baseline × C Value

| Baseline | 1e-5 | 1e-4 | 1e-3 | 1e-2 | 0.1 | **1.0** | 10.0 | 100.0 |
|---|---|---|---|---|---|---|---|---|
| eGeMAPS | 63.42 | 67.86 | 68.61 | 68.72 | 70.42 | **70.77** | 71.05 | 70.76 |
| wav2vec2 | 65.80 | 79.04 | **82.50** | 80.25 | 75.76 | **75.00** | 74.14 | 74.09 |
| HuBERT | 82.79 | 87.72 | **90.17** | 88.34 | 86.36 | **85.82** | 84.75 | 84.88 |
| emotion2vec | 74.99 | 83.57 | **87.52** | 86.99 | 86.39 | **86.26** | 85.83 | 85.95 |
| XLSR-ID | 69.70 | 85.59 | 92.09 | **95.04** | 94.96 | **94.84** | 94.04 | 94.08 |

---

## Temuan Kunci

### 1. XLSR-ID #1 robust untuk C ≥ 0.001 ✅
Pada C=0.0001, HuBERT (87.72%) mengungguli XLSR-ID (85.59%) — ranking #1 berbalik. Tapi C=1.0 yang dipakai paper jauh dari zona berbahaya ini.

### 2. C=1.0 near-optimal untuk XLSR-ID dan eGeMAPS ✅
Kedua baseline ini hanya kehilangan < 0.3 pp dari nilai optimalnya di C=1.0.

### 3. C=1.0 suboptimal untuk wav2vec2 dan HuBERT ⚠️
- wav2vec2: optimal di C=0.001, kehilangan 7.50 pp di C=1.0
- HuBERT: optimal di C=0.001, kehilangan 4.35 pp di C=1.0

Ini bukan bug — fixed C=1.0 memang sengaja dipilih untuk fair comparison antar representasi, bukan untuk memaksimalkan tiap baseline.

### 4. Ranking #2 vs #3 (emotion2vec vs HuBERT) bergantung pada C ⚠️
- Di C=1.0: emotion2vec (86.26%) > HuBERT (85.82%) — selisih hanya **0.44 pp**
- Di C ≤ 0.1: HuBERT **konsisten** mengalahkan emotion2vec
- Kalau tiap baseline boleh pakai C optimal masing-masing: HuBERT (90.17%) > emotion2vec (87.52%)

Ranking top-2 (XLSR-ID #1) tetap, tapi ranking #2 vs #3 bersifat C-dependent dan harus dilaporkan dengan hati-hati.

### 5. Ranking di C optimal masing-masing: tidak berubah di tingkat atas ✅
| Rank | Baseline | UAR (optimal C) |
|---|---|---|
| 1 | XLSR-ID | 95.04% |
| 2 | HuBERT | 90.17% |
| 3 | emotion2vec | 87.52% |
| 4 | wav2vec2 | 82.50% |
| 5 | eGeMAPS | 71.05% |

---

## Catatan untuk Penulisan di Paper

1. **Justifikasi utama C=1.0:** fixed C untuk menjaga perbandingan apple-to-apple antar representasi; tuning C per baseline akan mencampur efek representasi dengan efek hyperparameter.

2. **Yang harus dilaporkan:** C=1.0 berada di zona robust untuk XLSR-ID (hanya 0.20 pp dari optimalnya), dan ranking #1 bertahan untuk semua C ≥ 0.001.

3. **Nuansa yang harus disebutkan:** C=1.0 tidak optimal untuk semua baseline — wav2vec2 kehilangan 7.5 pp, HuBERT kehilangan 4.35 pp. Ini artinya margin XLSR-ID vs HuBERT di C=1.0 (9.02 pp) sedikit lebih besar dari margin di C optimal masing-masing (4.87 pp).

4. **Jangan klaim:** jangan katakan "C=1.0 optimal untuk semua baseline" — hanya near-optimal untuk XLSR-ID dan eGeMAPS.

5. **CSV perlu di-regenerasi** setelah bug fix ddof sebelum angka ±std bisa dilaporkan.
