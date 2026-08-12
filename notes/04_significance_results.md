# 📊 Statistical Significance Tests (R2.1)

> **Terakhir diperbarui:** 2026-08-12
> **Menjawab:** R2.1 — "Please include a statistical significance test"
> **Script:** [run_significance.py](file:///d:/Seraphim/run_significance.py)
> **Data:** [significance_tests_uar.csv](file:///d:/Seraphim/outputs/significance_tests_uar.csv)

---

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

## Implikasi untuk Paper

### Tambahkan di Section IV (Results) atau V (Discussion):

Satu paragraf + tabel ringkas:

> *"To assess statistical significance, we applied a paired t-test to the per-fold UAR scores of XLSR-ID against each other baseline (Table X). All five comparisons are significant at p < 0.05, with XLSR-ID vs. HuBERT reaching p < 0.01. Effect sizes (paired Cohen's d) are uniformly large (d > 2.0), indicating that the performance differences are not only statistically significant but also practically meaningful. We note that with only four LOSO folds, statistical power is inherently limited; the Wilcoxon signed-rank test cannot reach p < 0.05 at this sample size (minimum attainable two-sided p = 0.125 for n = 4) and is reported for completeness only."*

---

## Status

| Item | Status |
|---|---|
| Script | ✅ [run_significance.py](file:///d:/Seraphim/run_significance.py) |
| UAR test | ✅ Semua p < 0.05 |
| Accuracy test | ✅ Semua p < 0.05 |
| Macro-F1 test | ✅ Semua p < 0.05 |
| Effect sizes | ✅ Semua LARGE (d > 2.0) |
| Narasi di paper | ⬜ Belum ditulis |
