# 🔁 Sensitivity Analysis: Downstream Classifier (R1.1 & R2.2)

> **Terakhir diperbarui:** 2026-08-12
> **Menjawab:** R1.1 — "Why Linear SVM instead of RBF?" · R2.2 — "sensitivity analysis with alternative downstream classifiers"
> **Script RBF:** [run_sensitivity_rbf.py](file:///d:/Seraphim/run_sensitivity_rbf.py)
> **Script MLP:** [run_sensitivity_mlp.py](file:///d:/Seraphim/run_sensitivity_mlp.py)

---

## Setup

| Classifier | Konfigurasi | Tujuan |
|---|---|---|
| **Linear SVM** | `LinearSVC(C=1.0)` | Baseline utama paper |
| **RBF SVM** | `SVC(kernel="rbf", C=1.0, gamma="scale")` | Menjawab R1.1 |
| **MLP** | `MLPClassifier(hidden_layer_sizes=(128,), max_iter=500)` | Menjawab R2.2 |

Pipeline identik di ketiganya: `impute (median) → StandardScaler → classifier`. C dan gamma tidak dituning — tujuan analisis ini hanya memverifikasi robustness **ranking**, bukan menemukan performa optimal.

---

## Hasil UAR (%) — Mean ± Std atas 4 LOSO Folds

| Baseline | Linear SVM | RBF SVM | MLP | Trend |
|---|---|---|---|---|
| eGeMAPS | 70.77 ± 11.90 | 72.15 ± 11.70 | 69.38 ± 11.53 | ~flat |
| wav2vec2 | 74.93 ± 8.24 | 78.23 ± 11.63 | 79.79 ± 9.94 | ↑ naik |
| HuBERT | 85.86 ± 3.16 | 87.47 ± 7.10 | 88.33 ± 4.34 | ↑ naik |
| emotion2vec | 86.05 ± 1.71 | 88.26 ± 2.40 | 89.17 ± 0.98 | ↑ naik |
| **XLSR-ID** | **94.83 ± 1.82** | **89.53 ± 2.99** | **92.16 ± 4.74** | **↓ turun** |

### Gap XLSR-ID vs Baseline Terbaik Kedua (emotion2vec)

| Classifier | UAR XLSR-ID | UAR emotion2vec | Gap |
|---|---|---|---|
| Linear SVM | 94.83% | 86.05% | **+8.78 pp** |
| RBF SVM | 89.53% | 88.26% | **+1.27 pp** |
| MLP | 92.16% | 89.17% | **+2.99 pp** |

---

## Temuan Kunci

### 1. Ranking XLSR-ID #1 konsisten di semua classifier ✅
XLSR-ID tetap menjadi baseline terbaik di Linear SVM, RBF SVM, maupun MLP.

### 2. XLSR-ID adalah satu-satunya baseline yang turun dengan classifier non-linear ⚠️
- Linear → RBF: **−5.30 pp** UAR
- Linear → MLP: **−2.67 pp** UAR
- Semua baseline lain **naik** atau flat dengan classifier non-linear

Ini mengindikasikan bahwa representasi XLSR-ID sudah ter-cluster secara linearly separable di feature space-nya — hyperplane linear sudah cukup menangkap struktur emosi. Classifier non-linear kemungkinan overfit karena dimensi tinggi (1024-d) dengan data terbatas (4-fold LOSO).

### 3. Margin keunggulan menyusut drastis dengan classifier non-linear ⚠️
- Linear: 8.78 pp → RBF: 1.27 pp → MLP: 2.99 pp
- Temuan ini harus dilaporkan **jujur** di paper, bukan hanya "ranking konsisten"

### 4. Stabilitas antar-fold juga turun untuk XLSR-ID
- Linear std: **1.82%** (sangat stabil)
- RBF std: **2.99%** (sedikit lebih variatif)
- MLP std: **4.74%** (lebih tidak stabil)

Sementara emotion2vec justru lebih stabil dengan MLP (std 0.98%) dibanding Linear (1.71%).

---

## Catatan untuk Penulisan di Paper

1. **Framing yang tepat:** Tujuan analisis ini adalah *memverifikasi robustness ranking*, bukan mencari classifier terbaik. Sampaikan ini di awal paragraf agar reviewer memahami scope-nya.

2. **Nuansa yang wajib disebut:** Meskipun ranking XLSR-ID #1 robust, margin keunggulannya sangat bergantung pada pilihan classifier. Di bawah RBF, margin menyusut dari 8.78 pp menjadi hanya 1.27 pp — tidak lagi "substantial advantage".

3. **Penjelasan mengapa Linear dipilih:** Tiga alasan di Section III.C (fair comparison, no extra hyperparameter gamma, linear separability di high-dim SSL embeddings) kini didukung secara empiris oleh temuan bahwa XLSR-ID justru turun dengan classifier non-linear.

4. **Letak narasi yang disarankan:**
   - **Section III.C** — tambahkan 1–2 kalimat bahwa sensitivitas terhadap kernel telah diperiksa
   - **Section V (Discussion)** — bahas nuansa penurunan margin dan penurunan performa XLSR-ID secara lebih dalam

5. **Jangan klaim berlebihan:** Hindari framing "XLSR-ID wins across all classifiers" tanpa menyebutkan bahwa marginnya menyusut signifikan. Reviewernya sudah tahu angka ini dan akan menilai kejujuran reporting.
