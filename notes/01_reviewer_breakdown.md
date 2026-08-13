# 📝 Breakdown Komentar Reviewer & Status Pengerjaan

> **Terakhir diperbarui:** 2026-08-12
> **Paper:** `paper/paperzia.pdf`
> **Meta review:** Normal Accept (7) dari kedua reviewer

---

## Reviewer 1

**Skor:** Relevance 3 (Relevant) · Novelty 2 (Somewhat novel) · Contribution 4 (Major) · Presentation 5 (Very good) · Accept Score 7 (Normal Accept)

Nada keseluruhan **positif**: *"well written, technically sound, provides a valuable benchmark."* Semua poin di bawah adalah pertanyaan klarifikasi/metodologi, bukan alasan penolakan.

| # | Komentar Reviewer | Jenis | Status |
|---|---|---|---|
| R1.1 | Kenapa Linear SVM dipilih, bukan RBF SVM? Apakah kernel linear dipilih semata demi fair comparison antar representasi? | Eksperimen | ✅ **Selesai** — [run_sensitivity_rbf.py](file:///d:/Seraphim/run_sensitivity_rbf.py), hasil di `outputs/*_rbf_summary.csv`. Ranking XLSR-ID #1 tetap konsisten, tapi margin keunggulan menyusut tajam dengan RBF (8.8pp → 1.3pp UAR gap). Tinggal ditulis narasinya di paper. |
| R1.2 | Kenapa parameter regularisasi SVM (C) di-fix 1.0? Ada tuning awal? | Eksperimen | ✅ **Selesai** — [run_sensitivity_c.py](file:///d:/Seraphim/run_sensitivity_c.py), hasil di `outputs/sensitivity_c_sweep.csv`. Grid diperluas ke `{1e-5 … 100}` (8 titik) setelah ditemukan 4/5 baseline awalnya belum ter-bracket. Sekarang semua 5 baseline punya titik optimum interior. Temuan penting: ranking XLSR-ID #1 robust untuk C ≥ 0.001 (termasuk C=1.0 yang dipakai paper), tapi di C ekstrem rendah (≤ 0.0001) HuBERT justru mengungguli XLSR-ID. Tinggal ditulis narasinya. |
| R1.3 | Apakah dimensionality reduction (mis. PCA) memengaruhi performa SSL embeddings? | Eksperimen | ✅ **Selesai** — [run_sensitivity_pca.py](file:///d:/Seraphim/run_sensitivity_pca.py), hasil di `outputs/sensitivity_pca_sweep.csv` dan [05_sensitivity_pca.md](file:///d:/Seraphim/notes/05_sensitivity_pca.md). Ranking XLSR-ID #1 robust di semua n_components. Temuan menarik: XLSR-ID justru turun dengan PCA (informasi emosi tersebar), sedangkan wav2vec2 naik +4.69pp di n=64 (denoising effect). eGeMAPS di-exclude (sudah 88-d). |
| R1.4 | Apakah embedding SSL hanya diambil dari layer transformer terakhir? Sudah coba rata-rata beberapa layer terakhir (mis. 4 layer)? | Eksperimen baru | ❌ **Belum ada** — `extract_ssl.py` masih pakai `last_hidden_state` saja (single layer, mean-pool waktu). |
| R1.5 | Keunggulan XLSR-ID mungkin berasal dari adaptasi bahasa Indonesia, bukan representasi emosi yang lebih baik. Apakah baseline Indonesian HuBERT bisa memberi perbandingan yang lebih adil? | Confound serius | 🧪 **Script siap, tinggal ekstraksi** — kontrol diganti ke **mHuBERT-147** (`utter-project/mHuBERT-147`), HuBERT-base multilingual yang pretraining-nya include Indonesian (via Common Voice + VoxLingua). Lebih literal ke saran reviewer daripada XLSR-53 sebelumnya. `MHUBERT_147_MODEL` sudah di [config.py](file:///d:/Seraphim/config.py), `extract_ssl.py --model mhubert147` siap; fitur (`features_mhubert147.csv`) belum diekstraksi (butuh GPU). Perbandingan target: mHuBERT-147 vs HuBERT-Eng (isolasi efek Indonesian pretraining, arsitektur & size identik). |
| R1.6 | Hapus penomoran "1st"/"2nd"/"3rd" dari author block — tampak seperti placeholder template. | Editorial | ❌ **Belum dicek** — perbaikan cepat di manuskrip. |

---

## Reviewer 2

**Skor:** Relevance 5 (Excellent) · Novelty 3 (Not bad) · Contribution 3 (Average) · Presentation 3 (Readable) · Accept Score 7 (Normal Accept)

Menilai kontribusi & presentasi lebih rendah dari R1. Fokus utama: **rigor statistik** dan **kerapian format IEEE**.

| # | Komentar Reviewer | Jenis | Status |
|---|---|---|---|
| R2.1 | Sertakan uji signifikansi statistik untuk memverifikasi apakah peningkatan performa XLSR-ID dibanding baseline lain signifikan secara statistik. | Eksperimen | ✅ **Selesai (2-layer analysis)** — hasil lengkap di [02_significance_results.md](file:///d:/Seraphim/notes/02_significance_results.md). **(1) Fold-level** ([run_significance.py](file:///d:/Seraphim/run_significance.py)): semua 15 perbandingan (5 baseline × 3 metrik) signifikan p<0.05 (paired t-test), Cohen's d LARGE di semua kasus. **(2) Sample-level** ([run_significance_sample.py](file:///d:/Seraphim/run_significance_sample.py)): McNemar test pada n=2,399 prediksi — semua p<10⁻²⁶, plus paired bootstrap 95% CI yang semua excludes zero (narrowest: [+6.92, +10.08] vs emotion2vec). Sample-level mengatasi limitasi Wilcoxon di n=4 fold. |
| R2.2 | Meski Linear SVM identik menjamin fair comparison, sensitivity analysis singkat dengan classifier downstream alternatif akan memperkuat robustness perbandingan. | Eksperimen | ✅ **Selesai** — RBF ([run_sensitivity_rbf.py](file:///d:/Seraphim/run_sensitivity_rbf.py)) + MLP ([run_sensitivity_mlp.py](file:///d:/Seraphim/run_sensitivity_mlp.py)). Ranking XLSR-ID #1 tetap konsisten di semua classifier, tapi margin keunggulan menyusut (Linear 8.8pp → RBF 1.3pp → MLP 2.9pp) — nuansa ini perlu ditulis jujur, bukan cuma "ranking konsisten". |
| R2.3 | Diskusikan computational cost (inference time, model size, dimensionalitas embedding) tiap representasi untuk melengkapi perbandingan akurasi. | Eksperimen | 🧪 **Script siap, tinggal dieksekusi** — [benchmark_inference.py](file:///d:/Seraphim/benchmark_inference.py) mengukur: parameter count, embedding dim, preprocess time, extract time, total time, throughput. Semua 7 baseline (termasuk mHuBERT-147). Butuh GPU untuk SSL/CNN/emotion2vec agar timing konsisten; eGeMAPS di-time di CPU by design. Output: `outputs/computational_cost.csv`. |
| R2.4 | Future work sebaiknya memvalidasi temuan pada korpus SER Indonesia tambahan untuk menilai generalizability. | Penulisan | ❌ **Belum ditulis** — cukup 1 paragraf di section Future Work/Limitation. |
| R2.5 | Tinjau ulang format manuskrip agar sepenuhnya sesuai template konferensi IEEE. Beberapa tabel, gambar, dan heading section perlu direvisi agar konsisten. | Formatting | ❌ **Belum dicek**. |
| R2.6 | Perbaiki presentasi tabel & gambar: pastikan format caption, placement, ukuran font, dan alignment konsisten di seluruh manuskrip. | Formatting | ❌ **Belum dicek**. |
| R2.7 | Pastikan semua heading section dan subsection konsisten mengikuti panduan format IEEE. | Formatting | ❌ **Belum dicek**. |

---

## Ringkasan Beban Kerja

### ✅ Eksperimen selesai, tinggal ditulis ke paper
- R1.1 — justifikasi Linear vs RBF SVM
- R1.2 — justifikasi C=1.0 (grid sudah diperluas & di-bracket penuh)
- R1.3 — PCA pada SSL embeddings
- R2.1 — uji signifikansi statistik
- R2.2 — sensitivity analysis classifier alternatif

### 🧪 Script siap, tinggal dieksekusi (butuh GPU)
- R1.4 — layer averaging (`extract_ssl_layers.py` + `run_sensitivity_layers.py`)
- R1.5 — kontrol bahasa via **mHuBERT-147** (`extract_ssl.py --model mhubert147`) — **paling penting**, langsung menyerang klaim inti paper
- R2.3 — computational cost (`benchmark_inference.py`)

### ✍️ Murni menulis/format
- R1.6 — bersihkan author block
- R2.4 — paragraf future work
- R2.5, R2.6, R2.7 — kepatuhan template IEEE

---

## Catatan Penting untuk Penulisan Nanti

1. **Wilcoxon p=0.125** (R2.1): dengan hanya 4 LOSO fold, Wilcoxon signed-rank test secara matematis tidak bisa mencapai p<0.05 (minimum two-sided p = 2^(1−n) = 0.125 untuk n=4). Harus dijelaskan eksplisit, jangan dilaporkan tanpa konteks.
2. **Margin menyusut di classifier non-linear** (R1.1/R2.2): ranking XLSR-ID #1 robust, tapi keunggulannya jauh lebih kecil dengan RBF/MLP dibanding Linear SVM. XLSR-ID justru satu-satunya baseline yang **turun** performanya di classifier non-linear, sementara semua baseline lain naik.
3. **Ranking bergantung pada rentang C** (R1.2): XLSR-ID #1 hanya robust untuk C ≥ 0.001. Di C ekstrem rendah (≤0.0001), HuBERT mengungguli XLSR-ID. C=1.0 yang dipakai paper berada di zona aman, dan sekarang ada bukti eksplisit sampai C=10⁻⁵ untuk mendukungnya.
4. **R1.5 kontrol via mHuBERT-147**: strategi diganti dari XLSR-53 ke **mHuBERT-147** (`utter-project/mHuBERT-147`), HuBERT-base multilingual yang pretraining-nya include Indonesian (~40 jam via Common Voice + VoxLingua). Ini lebih literal ke saran reviewer ("Indonesian HuBERT") dan lebih clean secara isolasi variabel: mHuBERT-147 vs HuBERT-Eng hanya beda **pretraining language coverage** (arsitektur, size, training regime identik). XLSR-53 sebelumnya bermasalah karena juga pretrained di Indonesian (via XLSR-53's 53-language corpus), sehingga bukan kontrol "tanpa exposure Indonesian" yang bersih.
5. **PCA (R1.3) menemukan wav2vec2 anomaly**: wav2vec2 naik +4.69pp di n=64 (denoising effect). Perkuat argumen bahwa layer averaging (R1.4) kemungkinan besar akan menaikkan performa wav2vec2/HuBERT juga — margin XLSR-ID bisa menyusut lagi mirip temuan RBF (R1.1).
