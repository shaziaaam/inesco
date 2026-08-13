# 📉 Sensitivity Analysis: PCA on SSL Embeddings (R1.3)

> **Terakhir diperbarui:** 2026-08-13
> **Menjawab:** R1.3 — "Does dimensionality reduction (e.g., PCA) affect SSL embedding performance?"
> **Script:** [run_sensitivity_pca.py](file:///d:/Seraphim/run_sensitivity_pca.py)
> **Data:** [sensitivity_pca_sweep.csv](file:///d:/Seraphim/outputs/sensitivity_pca_sweep.csv)

---

## Setup

Pipeline: `impute (median) → StandardScaler → PCA(n_components) → LinearSVC(C=1.0)`

- **PCA fit hanya di training fold** (sklearn Pipeline handle otomatis — no test leakage)
- Order: scale sebelum PCA, karena PCA sensitive terhadap feature scale
- `n_components ∈ {64, 128, 256}`
- **eGeMAPS di-exclude** karena sudah low-dim (88-d); PCA ke 128/256 mustahil, dan pertanyaan reviewer secara konteks mengarah ke SSL embeddings yang high-dim

---

## UAR (%) — PCA vs Original

| Baseline | Original | n=64 | n=128 | n=256 | Best PCA | Δ vs orig |
|---|---|---|---|---|---|---|
| wav2vec2 (768d) | 74.93 ± 8.24 | **79.62 ± 9.82** | 73.90 ± 9.15 | 71.07 ± 9.57 | n=64 | **+4.69 pp** |
| HuBERT (768d) | 85.86 ± 3.16 | **87.43 ± 3.83** | 85.40 ± 3.95 | 87.32 ± 5.19 | n=64 | +1.57 pp |
| emotion2vec (768d) | 86.05 ± 1.71 | 76.75 ± 2.97 | 82.19 ± 0.86 | 82.47 ± 1.56 | n=256 | −3.58 pp |
| **XLSR-ID (1024d)** | **94.83 ± 1.82** | 88.66 ± 5.55 | 88.26 ± 8.36 | 91.19 ± 2.57 | n=256 | **−3.64 pp** |

---

## Explained Variance per Konfigurasi

| Baseline | n=64 | n=128 | n=256 |
|---|---|---|---|
| wav2vec2 | 90.64% | 96.00% | 98.95% |
| HuBERT | 76.15% | 88.46% | 96.60% |
| emotion2vec | 65.56% | 79.53% | 91.45% |
| XLSR-ID | 92.36% | 95.71% | 98.15% |

**Catatan:** emotion2vec menyerap variance paling lambat — butuh n=256 untuk mencapai 91%, sementara wav2vec2 dan XLSR-ID sudah 90%+ di n=64. Ini menandakan struktur informasi emotion2vec lebih menyebar merata di ruang embedding.

---

## Ranking di Tiap n_components

| Config | #1 | #2 | #3 | #4 |
|---|---|---|---|---|
| **Original (no PCA)** | XLSR-ID (94.83) | emotion2vec (86.05) | HuBERT (85.86) | wav2vec2 (74.93) |
| n=64 | XLSR-ID (88.66) | HuBERT (87.43) | wav2vec2 (79.62) | emotion2vec (76.75) |
| n=128 | XLSR-ID (88.26) | HuBERT (85.40) | emotion2vec (82.19) | wav2vec2 (73.90) |
| n=256 | XLSR-ID (91.19) | HuBERT (87.32) | emotion2vec (82.47) | wav2vec2 (71.07) |

---

## Temuan Kunci

### 1. XLSR-ID #1 robust di semua n_components ✅
Ranking teratas bertahan meski dengan PCA agresif. Klaim inti paper tidak terganggu.

### 2. XLSR-ID kehilangan performa konsisten dengan PCA ⚠️
- n=64: −6.17 pp, n=128: −6.57 pp, n=256: −3.64 pp
- Bahkan di n=256 (98% variance retained), UAR turun 3.64 pp
- Interpretasi: representasi 1024-d penuh XLSR-ID membawa informasi emosi yang tidak seluruhnya tertangkap oleh top principal components — kemungkinan sinyal emosi tersebar di direksi variance-rendah

### 3. wav2vec2: anomali positif di n=64 ⚡
- +4.69 pp (74.93% → 79.62%) — satu-satunya baseline dengan gain besar
- Interpretasi: PCA agresif berfungsi sebagai *denoising*, membuang direksi variance-tinggi yang tidak informatif untuk emosi (kemungkinan speaker/channel artifacts)
- Konsisten dengan Pepino et al. [21] yang melaporkan wav2vec2 layer intermediate lebih informatif untuk SER dibanding output final

### 4. emotion2vec: PCA menyakitkan di semua config ⚠️
- Turun 3.6–9.3 pp di semua n_components
- Konsisten dengan explained variance rendah — informasi emosi tersebar merata, sulit dikompres

### 5. Ranking runner-up berubah signifikan dengan PCA ⚠️
- **Original:** emotion2vec > HuBERT (selisih 0.19 pp)
- **Dengan PCA:** HuBERT **selalu** mengungguli emotion2vec (selisih 2–11 pp)
- Konsisten dengan temuan sensitivity C-value (R1.2) bahwa ranking #2 vs #3 bersifat setting-dependent

### 6. wav2vec2 anomali membalik ranking runner-up di n=64 ⚡
- Di n=64: wav2vec2 (79.62) > emotion2vec (76.75) — belum pernah terjadi di setting lain
- Ini efek denoising wav2vec2 + efek kompresi merusak emotion2vec

---

## Catatan untuk Penulisan di Paper

1. **Framing utama:** PCA sensitivity tidak mengubah kesimpulan inti (XLSR-ID #1), tapi memberikan insight tambahan tentang struktur representasi tiap baseline.

2. **Yang harus disebutkan:**
   - XLSR-ID performa turun dengan PCA — mengindikasikan informasi emosi tersebar ke direksi variance-rendah
   - wav2vec2 justru membaik dengan PCA-64, menyaran denoising effect
   - Ranking #2 vs #3 sensitif ke setting (konsisten dengan R1.2)

3. **Yang harus dihindari:** jangan klaim "PCA membantu semua baseline" atau "PCA tidak berpengaruh" — realitasnya per-baseline sangat berbeda.

4. **Letak narasi yang disarankan:**
   - **Section IV.C atau IV.D (baru)** — 1 paragraf pendek + tabel ringkas
   - **Section V (Discussion)** — 1 kalimat tentang implikasi denoising wav2vec2 dan sebaran informasi emosi XLSR-ID

5. **eGeMAPS exclusion:** wajib dijelaskan eksplisit di paper ("eGeMAPS is excluded from PCA analysis because its native 88-d representation is already compact") — reviewer perlu tahu kenapa hanya 4 baseline.
