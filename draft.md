# Speech Emotion Recognition Baselines for the INESCO Corpus: A Comparative Study of Acoustic and Self-Supervised Representations

**Abstract**—Speech Emotion Recognition (SER) research has increasingly
shifted from classical acoustic features toward self-supervised speech
representations, yet for Indonesian, a low-resource language, no systematic
comparison of these representation families exists, particularly for newly
released corpora. This paper presents an independent comparative baseline
study on the recently introduced INESCO (Indonesian Expressive Speech
Corpus), a corpus of acted emotional speech from four speakers across three
emotion categories (happiness, anger, sadness) that currently has no
published SER baseline. We evaluate six configurations spanning two
representation families under an identical, speaker-independent
Leave-One-Speaker-Out (LOSO) protocol: two classical acoustic baselines
(eGeMAPS+SVM and an end-to-end MFCC-CNN) and four frozen self-supervised
representations (wav2vec2, HuBERT, emotion2vec, and an Indonesian
ASR-fine-tuned XLSR-Wav2Vec2, XLSR-ID), each paired with an identical linear
SVM. Self-supervised representations substantially outperform both classical
baselines, and the in-language fine-tuned XLSR-ID achieves the highest
performance, 94.83%±1.88% Unweighted Average Recall (UAR), an 8.78
percentage point improvement over the next-best baseline (emotion2vec) and a
32.21 percentage point improvement over the weakest (MFCC-CNN). These
results indicate that in-language pretraining provides a more effective
foundation than classical acoustic features or end-to-end training from
scratch for Indonesian SER on small, speaker-limited corpora, and establish
the first published baseline suite for INESCO.

**Keywords**—Speech Emotion Recognition, Indonesian SER, INESCO, Comparative
Baseline Study, Self-Supervised Learning, Speaker-Independent Evaluation

## I. INTRODUCTION

Speech Emotion Recognition (SER) research has shifted from handcrafted
acoustic features toward representations learned by large self-supervised
speech models [1], [2], raising a practical question for any given language:
which representation family, classical acoustic or self-supervised, generic
or in-language fine-tuned, actually suits the corpus at hand? Comparative
evidence for this question is well established for high-resource languages
via corpora such as IEMOCAP [3], RAVDESS [4], and EMO-DB [5], but remains
scarce for Indonesian. Indonesian SER has nonetheless progressed steadily
through a series of corpora and methodological studies [6]–[13], each
typically evaluated with a single reported architecture under a single
protocol (surveyed in Section II.C), leaving a researcher no baseline to
consult for how a different representation would perform on the same data
without re-implementing the pipeline from scratch.

The recently introduced INESCO corpus (Indonesian Expressive Speech Corpus)
[15] adds a new resource to this landscape: acted emotional speech from
theatre artists across three emotions (happiness, anger, sadness) and four
speakers (two male, two female), totaling 2,399 usable utterances. Accepted
for publication in July 2026, INESCO currently has no published SER baseline
of any kind — the gap this paper addresses by establishing a
multi-representation baseline suite from the outset, rather than the
single-architecture reports typical of prior Indonesian corpora.

Two representation families are natural candidates. Classical acoustic
features, such as eGeMAPS [16], remain attractive for interpretability and
lower overfitting risk on small corpora [17]. Self-supervised representations,
such as wav2vec2 [18] and HuBERT [19], and emotion-specialized variants such
as emotion2vec [20], have repeatedly outperformed classical features
elsewhere [21], [22]; in-language fine-tuning — whether at the level of the
pretrained checkpoint itself [14] or through further task-specific
fine-tuning as explored for Indonesian SER by Nugroho et al. [13] — adds a
further variable, since model scale and pretraining data do not always help
downstream SER in a straightforward way [23]. No
prior work compares these families under one controlled, speaker-independent
protocol for Indonesian SER, let alone on a corpus as new as INESCO —
raising our central question: which representation family is most effective
on INESCO, and does in-language fine-tuning measurably help beyond generic
multilingual pretraining?

To answer this, we present a comparative baseline study spanning six
configurations across the two families (Section III): two classical
acoustic baselines (a compact end-to-end MFCC-CNN and eGeMAPS+SVM), and four
frozen self-supervised representations (wav2vec2-base, HuBERT-base,
emotion2vec-base, and XLSR-Wav2Vec2 fine-tuned for Indonesian ASR, XLSR-ID),
each paired with an identical linear SVM. All six are evaluated under an
identical Leave-One-Speaker-Out (LOSO) protocol across the corpus's four
speakers, with preprocessing, metrics, and reporting held constant and every
configuration fully specified for exact replication.

The main contributions of this paper are threefold. First, we provide the
first published baseline suite for the INESCO corpus, spanning classical
acoustic features and self-supervised representations, evaluated under an
identical speaker-independent protocol. Second, we quantify the performance
gap between generic multilingual self-supervised representations, an
Indonesian in-language ASR-finetuned representation, and an end-to-end
trained CNN baseline, providing empirical evidence on which representation
family is most effective for Indonesian SER under speaker-limited,
low-resource conditions. Third, we fully specify every preprocessing step,
hyperparameter, and evaluation split for all six configurations, so that this
baseline suite can be exactly replicated and extended by future INESCO-based
research.

## II. RELATED WORKS

### A. Acoustic Feature Extraction and Classical Baselines in SER

Mel-Frequency Cepstral Coefficients (MFCC) are a long-standing feature choice
for SER, valued for compressing the speech spectrum into a compact
representation that approximates human auditory perception [1], [2].
Building on this tradition, the Geneva Minimalistic Acoustic Parameter Set
(eGeMAPS) [16] offers a standardized, interpretable set of functionals that
is widely used for cross-study comparability, especially alongside
lightweight classifiers such as Support Vector Machines. When paired with
deep learning, MFCC or spectrogram matrices are commonly fed into
Convolutional Neural Networks (CNNs) as two-dimensional time-frequency maps,
letting the network learn spatial-temporal patterns directly; one common
design stacks the static coefficients with their delta and delta-delta
derivatives into a pseudo-RGB, three-channel input [24]. Other work broadens
the input further by concatenating MFCC with additional descriptors such as
spectral-contrast and delta coefficients before CNN classification [25]. Even
as state-of-the-art approaches have moved toward self-supervised
representations (Section II.B), compact CNN-MFCC pipelines remain a useful
baseline, especially where the dataset is small and low-resource languages
leave larger networks prone to overfitting [17].

### B. Self-Supervised Speech Representations for SER

Self-supervised speech models pretrained on large unlabeled corpora, such as
wav2vec2 [18] and HuBERT [19], have been repurposed for SER by extracting
frozen embeddings and training a shallow downstream classifier on top,
consistently outperforming classical acoustic features on several benchmarks
[21], [22]. Emotion-specialized pretraining objectives, such as emotion2vec
[20], further improve on generic self-supervised representations by
incorporating utterance- and frame-level emotion-oriented losses during
pretraining, with reported gains across ten languages. A separate line of
work adapts self-supervised speech models to a target language before
applying them to SER. The checkpoint behind our XLSR-ID baseline,
`indonesian-nlp/wav2vec2-large-xlsr-indonesian` [14], was fine-tuned for
Indonesian ASR by its original authors; a related line of work by Nugroho et
al. [13] takes a comparable XLSR-Wav2Vec2 checkpoint and fine-tunes it
further, end-to-end, directly for SER on the IndoWaveSentiment corpus,
reporting 91.67% accuracy — evidence that in-language adaptation helps,
though under a different corpus and training regime (full fine-tuning) than
the frozen-representation setup evaluated here. Whether ASR-level
fine-tuning alone transfers positively to SER when the representation is
kept frozen is not settled: Wagner et al. [23] report that the influence of
model scale and pretraining data on downstream SER performance is complex
and not strictly monotonic, motivating an explicit empirical comparison
rather than an assumption that larger or more specialized pretraining always
helps.

### C. Progress and Baseline Practices in Indonesian SER

Indonesian SER has grown through a sequence of corpus-building and modeling
efforts rather than a single continuous benchmark. Early work produced the
Indonesian Emotional Speech Corpus (IDESC) from talk-show recordings [6] and
the Indonesian Emotional Corpus (IDEC) from television conversations [7],
followed by studies on cross-corpus training [8] and movie-dialogue-based
emotion detection [9]. Two more recent corpora raised recording quality
considerably: IndoWaveSentiment [10], collected under studio conditions, and
E-SERAVD [11], sourced from professional movie scenes. Each corpus so far has
been paired with a single reported baseline rather than a shared comparison:
on IndoWaveSentiment, a BiLSTM classifier reached 93.33% accuracy [12] and a
fine-tuned XLSR-Wav2Vec2 model reached 91.67% [13], while E-SERAVD's own
release reports a separate CNN-MFCC baseline of 90% accuracy (86% F1) [11].
None of these results were obtained under a shared, multi-representation
protocol, which limits their comparability. INESCO [15] is the newest corpus
in this line and, to our knowledge, has no published SER baseline at all —
the gap this study fills.

## III. METHODOLOGY

To isolate the effect of representation choice on INESCO performance, the
experimental pipeline keeps preprocessing, the evaluation protocol, and the
reporting format constant across all six baselines; the only element that
differs by design is the feature representation (and, for one baseline, the
downstream classifier itself).

### A. Dataset and Preprocessing

We use the INESCO corpus [15], comprising 2,399 acted utterances from four
speakers (two female: fcim, fyat; two male: mbaz, mdpa), each recorded
across three emotion categories: happiness (844 clips), anger (759 clips),
and sadness (796 clips). Recordings were produced by theatre artists
performing scripted emotional sentences, following the corpus's file-naming
and speaker-labeling convention. By design each speaker contributes 600
clips (190 anger, 211 happiness, 199 sadness; expected total 2,400); the
corpus ships with 2,399, as one anger recording is absent for speaker fcim.
Separately, `mbaz_h138.wav` (happiness) has a stripped RIFF header that we
repair in memory at load time; the clip is retained in all reported results
and this repair does not affect the 2,399 count.

Every audio sample is downmixed to mono and trimmed of leading/trailing
silence only (`top_db`=40 dB via librosa), with no additional manual
amplitude normalization applied, since loudness is itself an informative
eGeMAPS feature and the self-supervised extractors perform their own waveform
normalization internally. This preprocessing step is identical across all six
baselines. Sampling rate is the one preprocessing detail that necessarily
differs by representation: eGeMAPS is extracted at the corpus's native
44.1 kHz (openSMILE handles resampling internally where needed), while all
other representations (wav2vec2, HuBERT, emotion2vec, XLSR-ID, and the MFCC
input to the CNN) operate at 16 kHz, matching the sample rate each pretrained
model was originally trained on. We report this as an explicit caveat rather
than a fully controlled variable, since it is inherent to how each
representation family was designed to be used.

### B. Baseline Representations

Six baseline configurations are evaluated, spanning two representation
families (Table I). Two are classical acoustic representations: a compact
CNN trained end-to-end on MFCC(40) features plus their delta and delta-delta
derivatives (Section III.C), and eGeMAPS [16] (openSMILE eGeMAPSv02
functionals, 88-d), paired with the frozen downstream linear SVM described
in Section III.C. The MFCC+CNN baseline replaces both the representation and
the classifier, and therefore answers a different question from the other
five: whether a small model trained from scratch on this corpus can compete
with frozen representations pretrained on large external speech corpora. The
remaining four are frozen self-supervised representations, each paired with
the same downstream linear SVM: wav2vec2-base [18] (`facebook/wav2vec2-base`,
mean-pooled, 768-d), HuBERT-base [19] (`facebook/hubert-base-ls960`,
mean-pooled, 768-d), emotion2vec-base [20] (`iic/emotion2vec_base`,
utterance-level embedding, 768-d), and XLSR-ID
(`indonesian-nlp/wav2vec2-large-xlsr-indonesian` [14], mean-pooled, 1024-d),
an XLSR-53-large model fine-tuned for Indonesian ASR and, notably, the only
in-language representation among the six; the same base checkpoint is
fine-tuned further, end-to-end for SER, in the related work of Nugroho et
al. [13] (Section II.B), whereas here it is used strictly as a frozen
feature extractor.

TABLE I. OVERVIEW OF BASELINE CONFIGURATIONS

| Baseline | Representation | Dim | Rate | Downstream |
|----------|-----------------|-----|------|------------|
| MFCC + CNN | MFCC(40)+Δ+ΔΔ, 3-channel [24] | 3×40×125 | 16 kHz | Trained CNN |
| eGeMAPS + SVM | openSMILE eGeMAPSv02 functionals [16] | 88 | 44.1 kHz | Linear SVM |
| wav2vec2 + SVM | `facebook/wav2vec2-base` [18], mean-pooled | 768 | 16 kHz | Linear SVM |
| HuBERT + SVM | `facebook/hubert-base-ls960` [19], mean-pooled | 768 | 16 kHz | Linear SVM |
| emotion2vec + SVM | `iic/emotion2vec_base` [20], utterance emb. | 768 | 16 kHz | Linear SVM |
| XLSR-ID + SVM | `wav2vec2-large-xlsr-indonesian` [14], mean-pooled | 1024 | 16 kHz | Linear SVM |

### C. Downstream Classifiers

For the four self-supervised representations plus eGeMAPS, we use one
identical downstream pipeline so that score differences arise only from the
upstream representation: median imputation (a safety net that is a no-op in
practice), `StandardScaler` feature normalization fit on the training fold
only, and a linear SVM (`LinearSVC`, C=1.0). A linear kernel was chosen
for three reasons. First, it follows established methodology in prior
SER studies that pair frozen SSL embeddings with a linear downstream
classifier [21], [22], enabling direct methodological comparability with
existing work. Second, a linear kernel introduces no additional
hyperparameters beyond C (unlike an RBF kernel, which adds gamma), keeping
the comparison strictly focused on the upstream representation rather than
classifier tuning. Third, high-dimensional SSL embeddings (768–1024-d) are
typically well-separated by linear boundaries, making a linear classifier
a natural and sufficient choice for this feature space [21]. C is fixed at
1.0 across all five SVM-based baselines to preserve apple-to-apple
comparability; tuning C per baseline is left as a separate ablation outside
the scope of this comparison.

For the MFCC+CNN baseline, the CNN itself is the classifier, trained
end-to-end. The input is a 3-channel tensor of MFCC(40) with its delta and
delta-delta derivatives, per-utterance mean-variance normalized (CMVN) and
cropped/zero-padded to a fixed 125-frame window (4.0 s at the extraction hop
size). Light SpecAugment (one frequency mask, one time mask) is applied
during training only. Table II details the architecture: three convolutional
blocks (16→32→64 channels, batch normalization, ReLU, the first two followed
by max-pooling), global-average-pooled to a 4×4 spatial map, followed by a
two-layer classification head with dropout, for 89,603 trainable parameters
in total — kept intentionally compact relative to the corpus size to limit
overfitting. The model is trained with Adam (lr=1e-3, weight decay=1e-4),
batch size 32, dropout 0.5, for up to 60 epochs with early stopping
(patience=12) monitored on a 15% inner validation split drawn from the active
training partition; the held-out test speaker never contributes to this
inner split.

TABLE II. CNN CLASSIFIER ARCHITECTURE (MFCC+CNN BASELINE)

| Layer | Configuration | Output Shape | Params |
|-------|----------------|--------------|--------|
| Input | MFCC(40)+Δ+ΔΔ | (3, 40, 125) | 0 |
| Conv Block 1 | Conv2D(16)+BN+ReLU+MaxPool | (16, 20, 62) | 480 |
| Conv Block 2 | Conv2D(32)+BN+ReLU+MaxPool | (32, 10, 31) | 4,704 |
| Conv Block 3 | Conv2D(64)+BN+ReLU | (64, 10, 31) | 18,624 |
| Global Pool | AdaptiveAvgPool2D | (64, 4, 4) | 0 |
| Dense | Flatten+Dropout+Linear(1024→64)+ReLU+Dropout | (64) | 65,600 |
| Output | Linear(64→3) | (3) | 195 |
| **Total** | | | **89,603** |

### D. Evaluation Protocol

All six baselines are evaluated under an identical Leave-One-Speaker-Out
(LOSO) protocol: with only four speakers available, each speaker serves once
as the fully held-out test fold while the remaining three speakers form the
training set, yielding four folds per baseline. This speaker-independent
design is necessary given the corpus's limited speaker count and is stricter
than a random or stratified split, which would allow a model to exploit
speaker-specific vocal traits shared between train and test partitions.
Classification performance is reported via accuracy, macro-F1, and Unweighted
Average Recall (UAR), together with per-class precision/recall/F1 and the
confusion matrix, computed per fold and pooled across all folds. For each
emotion class *c*, precision *P<sub>c</sub>* and recall *R<sub>c</sub>* are
computed in the standard way, and the per-class F1 score is:

F1<sub>c</sub> = 2 · P<sub>c</sub> · R<sub>c</sub> / (P<sub>c</sub> + R<sub>c</sub>)  &nbsp;&nbsp;(1)

The two headline metrics aggregate over the *C* = 3 emotion classes as an
unweighted mean, so that each class contributes equally regardless of its
support:

Macro-F1 = (1/C) · Σ<sub>c=1</sub><sup>C</sup> F1<sub>c</sub>  &nbsp;&nbsp;(2)

UAR = (1/C) · Σ<sub>c=1</sub><sup>C</sup> R<sub>c</sub>  &nbsp;&nbsp;(3)

For multi-fold comparisons, metrics are reported as mean±standard deviation
across the four folds. Random seeds (NumPy, PyTorch where applicable) are
fixed at 42 across all baselines, and all experiments were run locally, with
every preprocessing step, hyperparameter, and split fixed and fully specified
above so that each configuration in Table I is exactly reproducible from its
stated settings.

## IV. EXPERIMENTAL RESULTS

### A. Main Results

Table III and Fig. 1 report LOSO performance (mean±std across the four
folds) for all six baselines. Two patterns stand out. First, the four
self-supervised SVM baselines (wav2vec2, HuBERT, emotion2vec, XLSR-ID)
outperform the end-to-end MFCC+CNN and the classical eGeMAPS baseline by a
wide margin. Second, the in-language ASR-fine-tuned XLSR-ID achieves the
highest scores by a substantial margin, +8.78 pp UAR over the next-best
baseline (emotion2vec) and +32.21 pp over the lowest (MFCC+CNN).

![Fig. 1](outputs/uar_comparison_barchart.png)

Fig. 1. UAR (%) across all six baselines (mean±std over four LOSO folds),
grouped by representation family: classical acoustic (blue), generic
self-supervised (green), and in-language fine-tuned self-supervised (red).

TABLE III. LOSO PERFORMANCE ACROSS ALL SIX BASELINES (MEAN±SD, %)

| Baseline | Accuracy | Macro-F1 | UAR |
|----------|----------|----------|-----|
| MFCC + CNN | 62.31±13.31 | 60.47±16.07 | 62.62±12.85 |
| eGeMAPS + SVM | 70.77±11.61 | 67.75±15.66 | 70.77±11.90 |
| wav2vec2 + SVM | 74.99±8.54 | 73.35±10.01 | 74.93±8.24 |
| HuBERT + SVM | 85.74±3.06 | 85.69±3.18 | 85.86±3.16 |
| emotion2vec + SVM | 86.08±1.68 | 86.03±1.69 | 86.05±1.71 |
| XLSR-ID + SVM | **94.83±1.88** | **94.82±1.87** | **94.83±1.82** |

### B. Per-Speaker Variability

Table IV breaks down accuracy by held-out test speaker. Female speaker fcim
is the hardest fold for four of six baselines (MFCC+CNN, eGeMAPS, HuBERT,
and XLSR-ID); the two exceptions are wav2vec2, hardest on mdpa, and
emotion2vec, hardest on mbaz. Cross-speaker spread is also
representation-dependent: the weaker baselines (MFCC+CNN, eGeMAPS) show the
largest standard deviation across folds (Table III, ≈12-13 pp), whereas
emotion2vec and XLSR-ID stay within ≈1.7-1.9 pp, indicating that stronger
representations are more stable across speakers, not only more accurate on
average.

TABLE IV. PER-SPEAKER ACCURACY (%)

| Speaker | MFCC-CNN | eGeMAPS | wav2vec2 | HuBERT | emotion2vec | XLSR-ID |
|---------|----------|---------|----------|--------|-------------|---------|
| fcim (F) | 44.24 | 58.76 | 68.28 | 81.30 | 87.48 | 92.65 |
| fyat (F) | 72.00 | 63.67 | 83.33 | 86.17 | 85.17 | 94.33 |
| mbaz (M) | 60.33 | 84.00 | 81.33 | 88.00 | 84.17 | 97.17 |
| mdpa (M) | 72.67 | 76.67 | 67.00 | 87.50 | 87.50 | 95.17 |

### C. Per-Emotion Analysis

Table V reports per-class recall. Sadness is the weakest class for four of
the six baselines (MFCC+CNN, eGeMAPS, wav2vec2, emotion2vec), consistent with
confusion toward the other two classes in the pooled confusion matrices.
HuBERT and XLSR-ID are the only exceptions, with happiness marginally the
lowest class in both cases — within 0.3 pp of their respective next-lowest
class (HuBERT: 83.53 vs. 83.79 sadness; XLSR-ID: 94.43 vs. 94.47 anger), a
far narrower gap than the sadness deficit seen in the other four baselines.
XLSR-ID recognizes all three emotions within a comparatively narrow band,
uniformly above 94% recall.

Fig. 2 contrasts the pooled confusion matrices of the weakest baseline
(MFCC+CNN) and the strongest (XLSR-ID). MFCC+CNN shows substantial
bidirectional confusion between happiness and anger (24.17% happiness→anger,
15.28% anger→happiness), and a one-directional confusion from sadness toward
anger (26.01%) that is not mirrored in the reverse direction (9.49%
anger→sadness). XLSR-ID is close to diagonal for all three classes (all
off-diagonal cells below 5%), confirming that its gain comes from resolving
confusions that MFCC+CNN cannot separate rather than from a shift in error
pattern.

![Fig. 2](outputs/confusion_matrix_comparison.png)

Fig. 2. Pooled LOSO confusion matrices (row-normalized) for (a) MFCC+CNN,
the weakest baseline (UAR=62.6%), and (b) XLSR-ID, the strongest (UAR=94.8%).

TABLE V. PER-CLASS RECALL (%)

| Baseline | Happiness | Anger | Sadness |
|----------|-----------|-------|---------|
| MFCC-CNN | 57.58 | 75.26 | 55.03 |
| eGeMAPS | 77.84 | 79.58 | 54.90 |
| wav2vec2 | 81.04 | 78.53 | 65.20 |
| HuBERT | 83.53 | 90.25 | 83.79 |
| emotion2vec | 87.32 | 86.03 | 84.80 |
| XLSR-ID | 94.43 | 94.47 | 95.60 |

Unlike the frozen self-supervised embeddings, eGeMAPS is paired with a
linear SVM whose feature weights are directly interpretable, offering a
partial explanation for the confusions above: inspecting the weights shows
the highest-ranked features combine spectral-balance and energy measures
(alphaRatio, spectral flux, Hammarberg index, loudness) with low-order
voiced MFCC coefficients (notably mfcc2, ranked second overall), suggesting
that voice-quality/energy-distribution cues and low-order cepstral
coefficients jointly carry the emotion signal on this corpus.

## V. DISCUSSION

### A. In-Language Fine-Tuning and Pretraining Objective

XLSR-ID's large margin over the other self-supervised baselines (+8.78 pp UAR
over emotion2vec, the next best) indicates that in-language ASR fine-tuning
transfers positively to SER on INESCO. This complements Wagner et al.'s [23]
finding that fine-tuning effects on downstream SER are not strictly
monotonic in model scale or pretraining data: here, language match appears to
matter more than pretraining objective specialization. Consistent with this,
emotion-specialized pretraining (emotion2vec) offers only a small edge over
generic HuBERT (86.05 vs. 85.86 UAR), suggesting that, on this corpus, generic
self-supervised pretraining already captures most of the emotion-relevant
signal, while in-language fine-tuning provides the larger additional gain.

### B. End-to-End Training vs. Frozen Representations on Small Data

The MFCC+CNN baseline's low and highly variable performance (62.62±12.85 UAR)
relative to every frozen-representation baseline supports the view that
training a randomly-initialized CNN end-to-end on ≈2,400 utterances is
insufficient to learn robust, speaker-invariant emotion representations.
Transfer from large external pretraining corpora appears more valuable than
architecture choice for this scale of Indonesian SER data, reinforcing frozen
self-supervised representations as the more practical default for small,
speaker-limited corpora such as INESCO.

### C. Limitations and Future Work

Three limitations bound this study. First, INESCO speech is acted by theatre
artists, so findings are scoped to expressive/acted emotion rather than
spontaneous speech. Second, only four speakers were available; LOSO is
therefore mandatory but limits statistical power and broader speaker-diversity
claims. Third, INESCO is non-parallel, so emotion category correlates with
sentence content, meaning part of the reported performance may reflect
lexical cues rather than purely paralinguistic ones; a dedicated text-only
control baseline is needed to quantify this confound. The downstream SVM's
C is also fixed rather than tuned per baseline, deliberately preserving
apple-to-apple comparability at the cost of each representation's individual
ceiling. Future work should add a text-only baseline, evaluate additional
speakers, and test whether the XLSR-ID advantage generalizes to other
Indonesian corpora.

## VI. CONCLUSION

This paper presented a comparative baseline study for speech emotion
recognition on the newly introduced INESCO corpus, evaluating six
configurations spanning classical acoustic features and self-supervised
representations under an identical, speaker-independent LOSO protocol.
Self-supervised representations substantially outperformed both the classical
eGeMAPS feature set and an end-to-end trained CNN, with the largest gain
coming from in-language ASR fine-tuning: XLSR-ID reached 94.83±1.88% UAR, an
8.78 percentage point improvement over the next-best baseline (emotion2vec)
and a 32.21 percentage point improvement over the weakest (MFCC+CNN). These
results indicate that, for Indonesian SER on small, speaker-limited corpora
such as INESCO, in-language pretraining provides a more effective foundation
than either classical acoustic features or training a compact model from
scratch. As the first published baseline suite for INESCO, this study
establishes a reference point for future work extending the comparison to a
text-only control baseline, additional Indonesian corpora, and a broader
pool of speakers.

## REFERENCES

[1] T. M. Wani, T. S. Gunawan, S. A. A. Qadri, M. Kartiwi, and E.
Ambikairajah, "A Comprehensive Review of Speech Emotion Recognition Systems,"
*IEEE Access*, vol. 9, pp. 47795–47814, 2021, doi: 10.1109/ACCESS.2021.3068045.

[2] M. B. Akçay and K. Oğuz, "Speech emotion recognition: Emotional models,
databases, features, preprocessing methods, supporting modalities, and
classifiers," *Speech Communication*, vol. 116, pp. 56–76, 2020,
doi: 10.1016/j.specom.2019.12.001.

[3] C. Busso et al., "IEMOCAP: Interactive emotional dyadic motion capture
database," *Language Resources and Evaluation*, vol. 42, no. 4, pp. 335–359,
Dec. 2008, doi: 10.1007/s10579-008-9076-6.

[4] S. R. Livingstone and F. A. Russo, "The Ryerson Audio-Visual Database of
Emotional Speech and Song (RAVDESS)," *PLoS ONE*, vol. 13, no. 5, e0196391,
May 2018, doi: 10.1371/journal.pone.0196391.

[5] F. Burkhardt, A. Paeschke, M. Rolfes, W. F. Sendlmeier, and B. Weiss,
"A database of German emotional speech," in *Proc. Interspeech 2005*,
pp. 1517–1520, doi: 10.21437/Interspeech.2005-446.

[6] N. Lubis, D. Lestari, A. Purwarianti, S. Sakti, and S. Nakamura,
"Construction and analysis of Indonesian Emotional Speech Corpus," in
*Proc. 17th Oriental COCOSDA Conf.*, 2014, doi: 10.1109/ICSDA.2014.7051413.

[7] P. Kurniawati, D. P. Lestari, and M. L. Khodra, "Speech emotion
recognition from Indonesian spoken language using acoustic and lexical
features," in *Proc. 20th Oriental COCOSDA Conf.*, Nov. 2017, pp. 1–7,
doi: 10.1109/ICSDA.2017.8384467.

[8] O. U. Kumala and A. Zahra, "Indonesian Speech Emotion Recognition using
Cross-Corpus Method with the Combination of MFCC and Teager Energy Features,"
*International Journal of Advanced Computer Science and Applications
(IJACSA)*, vol. 12, no. 4, pp. 163–168, 2021,
doi: 10.14569/IJACSA.2021.0120422.

[9] F. Fahmi, M. A. Jiwanggi, and M. Adriani, "Speech-Emotion Detection in an
Indonesian Movie," in *Proc. 1st Joint SLTU-CCURL Workshop, LREC 2020*,
Marseille, France, May 2020, pp. 185–193.

[10] A. Bustamin, A. M. Rizky, E. Warni, I. S. Areni, and Indrabayu,
"IndoWaveSentiment: Indonesian audio dataset for emotion classification,"
*Data in Brief*, vol. 57, 111138, Dec. 2024, doi: 10.1016/j.dib.2024.111138.

[11] T. B. Santoso, A. N. Budianto, and T. Dutono, "Development of a Speech
Emotion Recognition Dataset for Indonesian," *IEEE Access*, 2026,
doi: 10.1109/ACCESS.2026.3652377.

[12] M. Septiyanto, E. B. Susanto, and D. Sugianti, "Improving Indonesian
Speech Emotion Classification Using MFCC and BiLSTM with Audio Augmentation,"
*JIKO (Jurnal Informatika dan Komputer)*, vol. 8, no. 3, pp. 244–251,
Dec. 2025, doi: 10.33387/jiko.v8i3.10820.

[13] K. S. Nugroho, S. W. Iriananda, I. Akbar, M. Isnan, and B. Pardamean,
"Advancing End-to-End Indonesian Speech Emotion Recognition Using
XLSR-Wav2Vec2," in *Proc. 2025 Int. Conf. on Information Technology Research
and Innovation (ICITRI)*, 2025, doi: 10.1109/ICITRI67507.2025.11232655.

[14] Indonesian-NLP, "wav2vec2-large-xlsr-indonesian," Hugging Face model
repository. Accessed: Jul. 14, 2026. [Online]. Available:
https://huggingface.co/indonesian-nlp/wav2vec2-large-xlsr-indonesian

[15] E. Anggrayni, A. M. Hatta, D. Arifianto, Wirawan, and J. Sarwono,
"INESCO Dataset: Indonesian Expressive Speech Corpus for Emotion Speech
Synthesis," *Data in Brief*, 2026, doi: 10.1016/j.dib.2026.113058.

[16] F. Eyben, K. R. Scherer, B. W. Schuller, J. Sundberg, E. André, C.
Busso, L. Y. Devillers, J. Epps, P. Laukka, S. S. Narayanan, and K. P.
Truong, "The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for Voice
Research and Affective Computing," *IEEE Transactions on Affective
Computing*, vol. 7, no. 2, pp. 190–202, 2016,
doi: 10.1109/TAFFC.2015.2457417.

[17] S. Latif, R. Rana, S. Khalifa, R. Jurdak, J. Qadir, and B. W. Schuller,
"Survey of Deep Representation Learning for Speech Emotion Recognition,"
*IEEE Transactions on Affective Computing*, vol. 14, no. 2, pp. 1634–1654,
Apr. 2023, doi: 10.1109/TAFFC.2021.3114365.

[18] A. Baevski, Y. Zhou, A. Mohamed, and M. Auli, "wav2vec 2.0: A Framework
for Self-Supervised Learning of Speech Representations," in *Advances in
Neural Information Processing Systems (NeurIPS)*, vol. 33, 2020,
pp. 12449–12460.

[19] W.-N. Hsu, B. Bolte, Y.-H. H. Tsai, K. Lakhotia, R. Salakhutdinov, and
A. Mohamed, "HuBERT: Self-Supervised Speech Representation Learning by
Masked Prediction of Hidden Units," *IEEE/ACM Transactions on Audio, Speech,
and Language Processing*, vol. 29, pp. 3451–3460, 2021,
doi: 10.1109/TASLP.2021.3122291.

[20] Z. Ma, Z. Zheng, J. Ye, J. Li, Z. Gao, S. Zhang, and X. Chen,
"emotion2vec: Self-Supervised Pre-Training for Speech Emotion
Representation," in *Findings of the Association for Computational
Linguistics: ACL 2024*, pp. 15747–15760, Aug. 2024.

[21] L. Pepino, P. Riera, and L. Ferrer, "Emotion Recognition from Speech
Using wav2vec 2.0 Embeddings," in *Proc. Interspeech 2021*, pp. 3400–3404,
doi: 10.21437/Interspeech.2021-703.

[22] A. Chakhtouna, S. Sekkate, and A. Adib, "Unveiling embedded features in
Wav2vec2 and HuBERT models for Speech Emotion Recognition," *Procedia
Computer Science*, vol. 232, pp. 2560–2569, 2024,
doi: 10.1016/j.procs.2024.02.074.

[23] J. Wagner, A. Triantafyllopoulos, H. Wierstorf, M. Schmitt, F.
Burkhardt, F. Eyben, and B. W. Schuller, "Dawn of the transformer era in
speech emotion recognition: closing the valence gap," *IEEE Transactions on
Pattern Analysis and Machine Intelligence*, vol. 45, no. 9, pp. 10745–10759,
Sep. 2023, doi: 10.1109/TPAMI.2023.3263585.

[24] H. Zhang, R. Gou, J. Shang, F. Shen, Y. Wu, and G. Dai, "Pre-trained
Deep Convolution Neural Network Model With Attention for Speech Emotion
Recognition," *Frontiers in Physiology*, vol. 12, 643202, 2021,
doi: 10.3389/fphys.2021.643202.

[25] C. Roy, W. Kharel, P. Das, R. Panigrahi, K. S. Hareesha, M. Pramanik,
and A. K. Bhoi, "Stacked convolutional neural network for emotion
recognition using multi feature speech analysis," *Scientific Reports*,
vol. 15, 2025, doi: 10.1038/s41598-025-28766-0.
