# INESCO SER — Baselines (apple-to-apple)

Speaker-independent Speech Emotion Recognition on **INESCO** (Indonesian
Expressive Speech Corpus) — 3 emotions: happiness, anger, sadness.

Six frozen representations, **one identical downstream evaluator**, so
differences in score come only from the representation:

| # | Baseline | Representation | Dim | Rate | Compute |
|---|----------|----------------|-----|------|---------|
| 1 | eGeMAPS + SVM | openSMILE eGeMAPSv02 functionals | 88 | native 44.1 kHz | CPU |
| 2 | wav2vec2-base + SVM | `facebook/wav2vec2-base`, mean-pooled | 768 | 16 kHz | GPU |
| 3 | HuBERT-base + SVM | `facebook/hubert-base-ls960`, mean-pooled | 768 | 16 kHz | GPU |
| 4 | emotion2vec + SVM | `iic/emotion2vec_base`, utterance emb | 768 | 16 kHz | GPU |
| 6 | XLSR-ID + SVM | `indonesian-nlp/wav2vec2-large-xlsr-indonesian`, mean-pooled | 1024 | 16 kHz | GPU |
| 7 | mHuBERT-147 + SVM (R1.5 control) | `utter-project/mHuBERT-147`, mean-pooled | 768 | 16 kHz | GPU |

**Shared, identical across all six** (`common.py`):
- Silence-trim edges (`top_db=40`), mono downmix; **no** manual amplitude norm.
- **Leave-One-Speaker-Out** (4 speakers → 4 folds); `StandardScaler` fit on the
  training fold only (no leakage).
- **LinearSVC, C=1.0** downstream classifier (grid-search over C is a separate
  ablation, kept out to preserve apple-to-apple comparability).
- Metrics: accuracy + macro-F1 (headline), UAR, per-class P/R/F1, confusion matrix.

> Preprocessing can't be *fully* identical: eGeMAPS keeps native 44.1 kHz and its
> loudness feature, while the SSL models require 16 kHz and normalise the waveform
> (`do_normalize=True`). That is inherent to the methods — report it as a caveat.

**Baseline 5 (separate): MFCC + CNN.** A trained CNN on MFCC(40)+Δ+ΔΔ, *outside*
the frozen apple-to-apple set — here the CNN is the classifier, so it answers a
different question (trained deep model vs frozen representation on small data).
Kept comparable at reporting level only: same LOSO split + same output files.

## Files

### Core pipeline

| File | Role |
|------|------|
| `config.py` | paths, labels, shared hyperparameters, model checkpoints |
| `build_manifest.py` | filenames → `outputs/manifest.csv` (speaker/emotion/sentence) |
| `common.py` | shared audio preprocessing + LOSO/SVM evaluator |
| `extract_egemaps.py` | Baseline 1 features → `outputs/features_egemaps.csv` |
| `extract_ssl.py --model {wav2vec2,hubert,xlsr_id,mhubert147}` | Baselines 2/3/6/7 features |
| `extract_emotion2vec.py` | Baseline 4 features |
| `run_baseline.py --baseline {egemaps,wav2vec2,hubert,emotion2vec,xlsr_id,mhubert147}` | shared eval (baselines 1-4, 6-7) → `outputs/results/` |
| `run_mfcc_cnn.py` | Baseline 5 (MFCC+CNN): MFCC precompute + CNN training + LOSO |

### Reviewer response experiments

| File | Reviewer | Role |
|------|----------|------|
| `run_sensitivity_rbf.py` | R1.1 | LOSO with RBF-kernel SVM (vs the paper's linear SVM) |
| `run_sensitivity_c.py` | R1.2 | LOSO sweep over LinearSVC's C ∈ {1e-5 … 100} |
| `run_sensitivity_pca.py` | R1.3 | LOSO on PCA-reduced SSL embeddings (n ∈ {64, 128, 256}) |
| `extract_ssl_layers.py --model {wav2vec2,hubert,xlsr_id,mhubert147}` | R1.4 | SSL features with layer aggregation {last1, last4, last8, meanall} |
| `run_sensitivity_layers.py` | R1.4 | LOSO on layer-aggregated SSL features |
| `run_significance.py` | R2.1 | Fold-level significance: paired t-test + Wilcoxon + Cohen's d |
| `run_significance_sample.py` | R2.1 | Sample-level significance: McNemar + paired bootstrap 95% CI |
| `run_sensitivity_mlp.py` | R2.2 | LOSO with MLP classifier (vs LinearSVC) |
| `benchmark_inference.py` | R2.3 | Computational cost: params, embedding dim, per-clip inference time |

## Setup

Baseline 1 (CPU) works on any recent Python (3.11-3.14):
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Baselines 2-7 (torch / transformers / funasr) need a **Python 3.11 or 3.12** venv —
on Python 3.14 those deps (incl. funasr's `editdistance`) have no wheels yet and
fall back to a source build that needs a C/C++ compiler:
```bash
python3.12 -m venv .venv-deep && source .venv-deep/bin/activate
pip install -r requirements.txt -r requirements-deep.txt   # match torch to your CUDA
```

## Run

### Main baselines

```bash
python build_manifest.py

# Baseline 1 (CPU-friendly)
python extract_egemaps.py
python run_baseline.py --baseline egemaps

# Baselines 2-4, 6-7 (GPU)
python extract_ssl.py --model wav2vec2    && python run_baseline.py --baseline wav2vec2
python extract_ssl.py --model hubert      && python run_baseline.py --baseline hubert
python extract_emotion2vec.py             && python run_baseline.py --baseline emotion2vec
python extract_ssl.py --model xlsr_id     && python run_baseline.py --baseline xlsr_id
python extract_ssl.py --model mhubert147  && python run_baseline.py --baseline mhubert147

# Baseline 5 (separate deep-learning baseline; GPU, needs only torch)
python run_mfcc_cnn.py
```

> **Baseline 6 (XLSR-ID)** = `wav2vec2-large-xlsr-indonesian`, XLSR-53 large
> **fine-tuned for Indonesian ASR** — the only in-language model in the paper's
> main comparison. Tests whether in-language ASR fine-tuning helps SER (per
> Wagner et al., ASR fine-tuning may *not* help SER). Caveat: it is large
> (1024-d) and ASR-finetuned, so vs the base self-supervised models (2-4) both
> language and training objective differ — **Baseline 7 (mHuBERT-147) is the
> R1.5 control that isolates the language variable**: same HuBERT-base
> architecture and 768-d size as Baseline 3, but pretrained on 147 languages
> including Indonesian (via Common Voice + VoxLingua/VoxPopuli).

### Reviewer response experiments

Most reviewer follow-ups are pure CPU (LOSO + sklearn on cached feature CSVs).
Only R1.4 (layer re-extraction), R1.5 (mHuBERT-147 extraction), and R2.3
(inference timing) require GPU.

```bash
# --- CPU experiments (features already cached) ---
python run_sensitivity_rbf.py           # R1.1: RBF vs linear kernel
python run_sensitivity_c.py             # R1.2: C sweep {1e-5 … 100}
python run_sensitivity_pca.py           # R1.3: PCA on SSL embeddings
python run_sensitivity_mlp.py           # R2.2: MLP classifier alternative
python run_significance.py              # R2.1: fold-level significance tests
python run_significance_sample.py       # R2.1: sample-level (McNemar + bootstrap)

# --- GPU experiments (fresh feature extraction / timing) ---
# R1.4: layer aggregation. Extract once per model (all 4 configs from one pass),
# then run the shared LOSO evaluator.
python extract_ssl_layers.py --model wav2vec2
python extract_ssl_layers.py --model hubert
python extract_ssl_layers.py --model xlsr_id
python extract_ssl_layers.py --model mhubert147
python run_sensitivity_layers.py

# R2.3: computational cost benchmark (params, dim, inference time).
# Must be run on the machine reported as the paper's hardware.
python benchmark_inference.py
```

Per-experiment notes and interpretations live under `notes/` (see
`01_reviewer_breakdown.md` for the status table).

## Outputs

### Main baselines (`outputs/results/`, one set per baseline)

- `baselineN_*_per_fold_results.csv` — accuracy / macro-F1 / UAR / per-class P·R·F1 per speaker fold
- `baselineN_*_summary.csv` — mean ± std across folds (+ pooled)
- `baselineN_*_confusion_matrices.csv` — per-fold + pooled confusion counts
- `baselineN_*_confusion_matrix.png` — pooled, row-normalised
- `baseline1_egemaps_feature_importance.csv` — |SVM weight| per eGeMAPS feature

### Reviewer response experiments (`outputs/`)

- `sensitivity_c_sweep.csv` — R1.2 (C sweep, all baselines × 8 C values)
- `sensitivity_pca_sweep.csv` — R1.3 (PCA-reduced SSL, n ∈ {64, 128, 256})
- `sensitivity_layers_sweep.csv` — R1.4 (SSL layer aggregation)
- `baselineN_*_rbf_*.csv` — R1.1 (RBF SVM, per baseline)
- `baselineN_*_mlp_*.csv` — R2.2 (MLP classifier, per baseline)
- `significance_tests_{uar,accuracy,macro_f1}.csv` — R2.1 fold-level (t-test / Wilcoxon / Cohen's d)
- `significance_sample_level.csv` — R2.1 sample-level (McNemar chi² + bootstrap 95% CI)
- `computational_cost.csv` — R2.3 (params, dim, per-clip inference time)
- `features_{model}_{last1,last4,last8,meanall}.csv` — R1.4 SSL feature tables per layer config

## Caveats (for the write-up)

- INESCO is **non-parallel** (emotion correlates with sentence content) → plan a
  separate **text-only baseline** to quantify the content confound.
- Only **4 speakers** → LOSO mandatory; report per-fold, not just the mean.
- Emotions are **acted** (theatre artists) → scope claims to expressive/acted emotion.
- Dataset is **2,399** usable clips (fcim missing 1 anger; `mbaz_h138.wav` had a
  stripped WAV header, auto-repaired in `common.load_audio`).
