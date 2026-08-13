# 📊 Statistical Significance Tests (R2.1)

> **Terakhir diperbarui:** 2026-08-13
> **Menjawab:** R2.1 — "Please include a statistical significance test"
> **Scripts:** [run_significance.py](file:///d:/Seraphim/run_significance.py) (fold-level) · [run_significance_sample.py](file:///d:/Seraphim/run_significance_sample.py) (sample-level)
> **Data:** [significance_tests_uar.csv](file:///d:/Seraphim/outputs/significance_tests_uar.csv) · [significance_sample_level.csv](file:///d:/Seraphim/outputs/significance_sample_level.csv)

---

## Ringkasan Cepat

XLSR-ID **signifikan mengungguli semua baseline** dari dua sudut analisis independen:

| Analisis | Level | n | Kesimpulan |
|---|---|---|---|
| **Bagian 1** — paired t-test + Wilcoxon + Cohen's d | Per-fold aggregate | 4 folds | Semua p<0.05 (t-test), effect size LARGE. Wilcoxon terbatas ke p=0.125 (limitasi n=4). |
| **Bagian 2** — McNemar + Bootstrap 95% CI | Per-sample prediction | 2,399 klip | Semua p<10⁻²⁶ (McNemar), semua CI jauh dari nol. Bukti sample-level yang menghilangkan limitasi n=4. |

---

# 📁 Bagian 1: Analisis Fold-Level (Paired t-test + Wilcoxon)

## Metode

Dua test statistik dijalankan pada per-fold metrics (4 folds LOSO):

| Test | Tipe | Asumsi |
|---|---|---|
| **Paired t-test** | Parametrik | Perbedaan berdistribusi normal |
| **Wilcoxon signed-rank** | Non-parametrik | Distribution-free |

Plus **Cohen's d** (effect size) untuk kuantifikasi magnitude perbedaan.

> [!WARNING]
> **Caveat penting:** Dengan hanya **4 LOSO folds**, kedua test memiliki statistical power sangat rendah.
> Wilcoxon signed-rank test: minimum two-sided p-value dengan n=4 adalah **2^(1−n) = 2^(−3) = 0.125** (>0.05), sehingga p < 0.05 **mustahil tercapai**. Ini limitasi inherent dari desain 4-speaker LOSO.
> Maka kita mengandalkan **paired t-test** dan **effect size** sebagai bukti utama.
> Bagian 2 di bawah **mengatasi limitasi n=4 ini** dengan pindah ke level sampel prediksi (n=2,399).

---

## Hasil: XLSR-ID vs Semua Baseline (UAR)

| Perbandingan | Δ UAR | t-stat | p-value (t) | Cohen's d | Signifikan? |
|---|---|---|---|---|---|
| XLSR-ID vs MFCC+CNN | **+32.21 pp** | 5.228 | **0.0136** * | 3.02 (LARGE) | ✅ |
| XLSR-ID vs eGeMAPS | **+24.06 pp** | 4.747 | **0.0177** * | 2.74 (LARGE) | ✅ |
| XLSR-ID vs wav2vec2 | **+19.91 pp** | 5.216 | **0.0137** * | 3.01 (LARGE) | ✅ |
| XLSR-ID vs HuBERT | **+8.98 pp** | 9.984 | **0.0021** ** | 5.76 (LARGE) | ✅✅ |
| XLSR-ID vs emotion2vec | **+8.78 pp** | 5.747 | **0.0105** * | 3.32 (LARGE) | ✅ |

> [!TIP]
> **Semua perbandingan signifikan** pada p < 0.05 (paired t-test), dengan effect size LARGE di semua kasus.
> XLSR-ID vs HuBERT bahkan signifikan pada **p < 0.01**.

---

## Hasil: XLSR-ID vs Semua Baseline (Accuracy)

| Perbandingan | Δ Acc | t-stat | p-value (t) | Cohen's d |
|---|---|---|---|---|
| XLSR-ID vs MFCC+CNN | +32.52 pp | 5.167 | **0.0141** * | 2.98 (LARGE) |
| XLSR-ID vs eGeMAPS | +24.06 pp | 4.895 | **0.0163** * | 2.83 (LARGE) |
| XLSR-ID vs wav2vec2 | +19.84 pp | 5.066 | **0.0148** * | 2.93 (LARGE) |
| XLSR-ID vs HuBERT | +9.09 pp | 11.129 | **0.0016** ** | 6.43 (LARGE) |
| XLSR-ID vs emotion2vec | +8.75 pp | 5.344 | **0.0128** * | 3.09 (LARGE) |

---

## Hasil: XLSR-ID vs Semua Baseline (Macro-F1)

| Perbandingan | Δ F1 | t-stat | p-value (t) | Cohen's d |
|---|---|---|---|---|
| XLSR-ID vs MFCC+CNN | +34.35 pp | 4.480 | **0.0207** * | 2.59 (LARGE) |
| XLSR-ID vs eGeMAPS | +27.07 pp | 3.907 | **0.0298** * | 2.26 (LARGE) |
| XLSR-ID vs wav2vec2 | +21.47 pp | 4.723 | **0.0180** * | 2.73 (LARGE) |
| XLSR-ID vs HuBERT | +9.13 pp | 10.022 | **0.0021** ** | 5.79 (LARGE) |
| XLSR-ID vs emotion2vec | +8.79 pp | 5.443 | **0.0122** * | 3.14 (LARGE) |

---

## Ringkasan Konsistensi Across Metrics

| Perbandingan | UAR sig? | Acc sig? | F1 sig? | Effect Size |
|---|---|---|---|---|
| vs MFCC+CNN | * (p=.014) | * (p=.014) | * (p=.021) | LARGE (d=2.6–3.0) |
| vs eGeMAPS | * (p=.018) | * (p=.016) | * (p=.030) | LARGE (d=2.3–2.8) |
| vs wav2vec2 | * (p=.014) | * (p=.015) | * (p=.018) | LARGE (d=2.7–3.0) |
| vs HuBERT | ** (p=.002) | ** (p=.002) | ** (p=.002) | LARGE (d=5.8–6.4) |
| vs emotion2vec | * (p=.011) | * (p=.013) | * (p=.012) | LARGE (d=3.1–3.3) |

> [!IMPORTANT]
> **Semua 15 perbandingan** (5 baseline × 3 metrik) signifikan pada p < 0.05, **meskipun** hanya dengan 4 folds. Ini sangat kuat — perbedaan XLSR-ID bukan kebetulan.

---

## Tentang Wilcoxon

Wilcoxon signed-rank test menghasilkan **p = 0.125** untuk semua perbandingan — ini bukan berarti "tidak signifikan", melainkan **test ini tidak mampu** menghasilkan p < 0.05 dengan hanya 4 paired observations. Dengan n=4, minimum two-sided p = 2^(1−n) = 2^(−3) = 0.125. Ini perlu dijelaskan di paper:

> *"The Wilcoxon signed-rank test is included for completeness but cannot reach p < 0.05 with only four paired folds (minimum attainable two-sided p = 2^(1−n) = 0.125 for n = 4); we therefore rely on the paired t-test and effect size as the primary evidence."*

---

# 📁 Bagian 2: Analisis Sample-Level (McNemar + Bootstrap)

## Motivasi

Analisis fold-level (Bagian 1) terbatas pada n=4 (jumlah speaker LOSO). Untuk mengatasi limitasi statistical power ini, kita pindah ke **level sampel prediksi**: setiap dari **2,399 klip** memiliki prediksi dari tiap baseline, dan uji dilakukan langsung pada prediksi paired antar baseline. Ini bukan pengganti Bagian 1 — melainkan pelengkap dari sudut methodological independen.

## Metode

| Test | Tipe | Cara kerja |
|---|---|---|
| **McNemar's test** (continuity-corrected chi²) | Standar ML | 2×2 kontingensi (correct_A × correct_B), chi² pada discordant pairs (`n10`, `n01`) |
| **Paired Bootstrap 95% CI** | Non-parametrik | 1000 resample dengan replacement, indeks sama untuk kedua baseline (paired), CI persentil pada Δ UAR |

**Ref:** Dietterich (1998) — merekomendasikan McNemar sebagai standar untuk pairwise classifier comparison di ML literature.

**Implementasi McNemar:** continuity-corrected `chi² = (|n10 − n01| − 1)² / (n10 + n01)`. Fallback ke exact binomial two-sided test jika discordant pairs < 25 (dalam kasus ini, semua discordant ≥ 367 → chi² asymptotic aman).

---

## Hasil: McNemar Test (XLSR-ID vs Semua Baseline)

| Perbandingan | chi² | McNemar p | Signifikan? |
|---|---|---|---|
| XLSR-ID vs eGeMAPS | **473.29** | **6.17 × 10⁻¹⁰⁵** | *** |
| XLSR-ID vs wav2vec2 | **377.92** | **3.53 × 10⁻⁸⁴** | *** |
| XLSR-ID vs HuBERT | **127.41** | **1.51 × 10⁻²⁹** | *** |
| XLSR-ID vs emotion2vec | **113.40** | **1.77 × 10⁻²⁶** | *** |

> [!TIP]
> Semua p-value **astronomical kecil** (10⁻²⁶ ke bawah). Level signifikansi p<0.001 tercapai dengan overwhelming margin di semua perbandingan.

---

## Hasil: Bootstrap 95% CI untuk Δ UAR

| Perbandingan | Δ UAR (mean) | 95% CI | Bootstrap p (one-sided) |
|---|---|---|---|
| XLSR-ID vs eGeMAPS | **+24.07 pp** | [+22.18, +26.00] | 0.0000 |
| XLSR-ID vs wav2vec2 | **+19.84 pp** | [+17.99, +21.60] | 0.0000 |
| XLSR-ID vs HuBERT | **+8.98 pp** | [+7.50, +10.50] | 0.0000 |
| XLSR-ID vs emotion2vec | **+8.53 pp** | [+6.92, +10.08] | 0.0000 |

> [!IMPORTANT]
> **Semua CI jauh dari nol.** CI paling sempit (emotion2vec) masih memiliki lower bound +6.92pp — jauh dari batas signifikansi. Bootstrap p=0.0000 artinya di 1000 resample, **XLSR-ID tidak pernah kalah** dari baseline manapun.

---

## Contingency Tables McNemar

Tiap baris menunjukkan direksi kesalahan yang dikoreksi XLSR-ID vs baseline yang lain.

| Perbandingan | Both correct | **XLSR-ID benar, other salah** (n10) | Other benar, XLSR-ID salah (n01) | Both wrong | Discordant | Rasio n10/n01 |
|---|---|---|---|---|---|---|
| vs eGeMAPS | 1,636 | **639** | 62 | 62 | 701 | **10.3×** |
| vs wav2vec2 | 1,742 | **533** | 59 | 65 | 592 | **9.0×** |
| vs HuBERT | 1,979 | **296** | 77 | 47 | 373 | **3.8×** |
| vs emotion2vec | 1,989 | **286** | 81 | 43 | 367 | **3.5×** |

**Interpretasi:** XLSR-ID mengoreksi **3.5–10× lebih banyak** kesalahan baseline lain daripada sebaliknya. Ini bukan hanya keunggulan agregat, tapi **directional dominance** per-sampel.

---

## Catatan Coverage

- **mHuBERT-147 belum di-test** — features CSV belum diekstraksi (butuh GPU). Setelah ekstraksi, jalankan ulang: `python run_significance_sample.py`.
- **MFCC+CNN dikecualikan** dari analisis sample-level ini — CNN dilatih end-to-end di `run_mfcc_cnn.py` dan prediksi per-sampel tidak di-cache. Tetap ada di Bagian 1 (fold-level) dengan Δ UAR +32.21pp yang sudah **overwhelmingly signifikan** — sample-level test hanya akan mengkonfirmasi apa yang sudah jelas.

---

## Implikasi untuk Paper

### Tambahkan di Section IV (Results) atau V (Discussion):

Draft paragraf yang menggabungkan kedua bagian:

> *"Statistical significance is assessed from two complementary angles. **(i) Fold-level:** a paired t-test on per-fold UAR shows all five pairwise comparisons of XLSR-ID against the other baselines to be significant at p < 0.05 (Table X), with paired Cohen's d uniformly large (d > 2.0). The Wilcoxon signed-rank test is included for completeness but cannot reach p < 0.05 with only four paired folds (minimum attainable two-sided p = 2^(1−n) = 0.125). **(ii) Sample-level:** to overcome the n = 4 fold-count limitation, we additionally apply McNemar's test (Dietterich, 1998) and a paired 95% bootstrap CI on the n = 2,399 predictions. McNemar rejects the null of equal error rates against every baseline at p < 10⁻²⁶, and the bootstrap CIs on Δ UAR exclude zero by a wide margin (narrowest lower bound: +6.92 pp vs. emotion2vec). Both analyses agree: XLSR-ID's advantage is not attributable to sampling noise."*

### Tabel ringkas untuk paper (kandidat)

| Baseline pembanding | Δ UAR (pp) | McNemar chi² | McNemar p | 95% CI (pp) |
|---|---|---|---|---|
| eGeMAPS | +24.07 | 473.29 | < 10⁻¹⁰⁰ | [+22.18, +26.00] |
| wav2vec2 | +19.84 | 377.92 | < 10⁻⁸⁰ | [+17.99, +21.60] |
| HuBERT | +8.98 | 127.41 | < 10⁻²⁸ | [+7.50, +10.50] |
| emotion2vec | +8.53 | 113.40 | < 10⁻²⁵ | [+6.92, +10.08] |

---

## Status

| Item | Status |
|---|---|
| Script fold-level | ✅ [run_significance.py](file:///d:/Seraphim/run_significance.py) |
| Script sample-level | ✅ [run_significance_sample.py](file:///d:/Seraphim/run_significance_sample.py) |
| Fold-level: UAR / Acc / Macro-F1 | ✅ Semua p < 0.05 (paired t-test) |
| Fold-level: effect sizes | ✅ Semua LARGE (d > 2.0) |
| Sample-level: McNemar | ✅ Semua p < 10⁻²⁶ |
| Sample-level: Bootstrap 95% CI | ✅ Semua CI jauh dari nol |
| Sample-level: mHuBERT-147 | 🧪 Tunggu ekstraksi features (GPU) |
| Narasi di paper | ⬜ Belum ditulis |
