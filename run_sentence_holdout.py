"""Diagnostic: leave-sentences-out CV to test for a lexical-content confound.

Motivation (not a reviewer comment -- an internally raised validity question):
  INESCO is a SCRIPTED corpus: each of 600 sentence_id's was written for and
  recorded under exactly ONE fixed emotion (verified: 0/600 sentence_id's span
  more than one emotion class). Nearly every sentence is read by all 4
  speakers. Under standard LOSO (grouped by speaker), every test sentence's
  exact text has already been seen -- spoken by a DIFFERENT speaker -- with
  the correct label, in every training fold. A model that is good at
  recognizing WHICH SENTENCE was uttered (lexical/ASR-style content) can
  therefore score well via a content->emotion lookup, with no genuine
  prosodic/paralinguistic emotion modelling at all.

This script re-evaluates the same frozen features + identical downstream
pipeline (impute -> z-norm -> LinearSVC C=1.0) under StratifiedGroupKFold
grouped by sentence_id instead of LeaveOneGroupOut grouped by speaker. Test
sentences are then GUARANTEED unseen (0% text overlap with training) --
a literal sentence->emotion lookup has zero coverage on the test fold, so any
residual accuracy must come from something other than memorizing the exact
scripted sentence.

Caveat this does NOT rule out: sentences written for the same emotion may
still share vocabulary/register (e.g. exclamations, word choice) even when
the literal sentence is unseen -- a softer, more diffuse form of the same
confound that cannot be fully isolated without a differently-designed corpus.

Writes:
  outputs/general/sentence_holdout_sweep.csv -- one row per (baseline, fold)

Usage:
    python run_sentence_holdout.py                    # all 6 baselines
    python run_sentence_holdout.py --baseline xlsr_id  # one baseline
    python run_sentence_holdout.py --n-splits 10       # more/fewer folds
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import config

BASELINES = {
    "egemaps":    ("egemaps",    "baseline1_egemaps"),
    "wav2vec2":   ("wav2vec2",   "baseline2_wav2vec2"),
    "hubert":     ("hubert",     "baseline3_hubert"),
    "emotion2vec":("emotion2vec","baseline4_emotion2vec"),
    "xlsr_id":    ("xlsr_id",    "baseline6_xlsr_id"),
    "mhubert147": ("mhubert147", "baseline7_mhubert147"),
}


def _make_pipeline() -> Pipeline:
    """Identical downstream pipeline to the main paper (common._make_pipeline)."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("svm", LinearSVC(C=config.SVM_C, dual="auto", max_iter=20000,
                          random_state=config.RANDOM_STATE)),
    ])


def run_sentence_holdout(df: pd.DataFrame, name: str, n_splits: int) -> list[dict]:
    feat_cols = [c for c in df.columns if c not in config.META_COLS]
    X = df[feat_cols].to_numpy(dtype=float)
    y = df["emotion"].to_numpy()
    sentence_groups = df["sentence_id"].to_numpy()
    emos = config.EMOTIONS

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                              random_state=config.RANDOM_STATE)

    rows = []
    for fold_i, (tr, te) in enumerate(cv.split(X, y, sentence_groups)):
        # Sanity check: zero sentence_id overlap between train and test.
        overlap = set(sentence_groups[tr]) & set(sentence_groups[te])
        assert not overlap, f"sentence_id leakage into test fold: {overlap}"

        pipe = _make_pipeline()
        pipe.fit(X[tr], y[tr])
        preds = pipe.predict(X[te])
        yt = y[te]

        rows.append({
            "baseline": name,
            "fold": fold_i,
            "n_test": len(te),
            "n_test_sentences": len(set(sentence_groups[te])),
            "accuracy": accuracy_score(yt, preds),
            "macro_f1": f1_score(yt, preds, average="macro", labels=emos),
            "uar": recall_score(yt, preds, average="macro", labels=emos),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", choices=list(BASELINES))
    ap.add_argument("--n-splits", type=int, default=5,
                    help="Number of StratifiedGroupKFold folds (default: 5)")
    args = ap.parse_args()

    targets = [args.baseline] if args.baseline else list(BASELINES)
    all_rows = []

    for key in targets:
        feat_name, name = BASELINES[key]
        path = config.features_csv(feat_name)
        if not Path(path).exists():
            print(f"[skip] {key}: features not found at {path}")
            continue
        df = pd.read_csv(path)
        print(f"\n{'='*60}")
        print(f"  {key.upper()}  (sentence-disjoint {args.n_splits}-fold CV)")
        print(f"{'='*60}")
        rows = run_sentence_holdout(df, name, args.n_splits)
        all_rows.extend(rows)
        uars = [r["uar"] for r in rows]
        print(f"  per-fold UAR: " + "  ".join(f"{u:.3f}" for u in uars))
        print(f"  mean UAR = {np.mean(uars)*100:.2f} +/- {np.std(uars, ddof=1)*100:.2f}")

    results_df = pd.DataFrame(all_rows)
    config.GENERAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.GENERAL_DIR / "sentence_holdout_sweep.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\n[OK] Full results saved to {out_path}")

    # -- Summary: sentence-disjoint UAR vs speaker-LOSO (paper) UAR ----------
    print(f"\n{'='*78}")
    print("SENTENCE-DISJOINT UAR vs SPEAKER-LOSO UAR (paper baseline)")
    print(f"{'='*78}")
    print(f"{'Baseline':<14}{'Speaker-LOSO':>16}{'Sentence-disjoint':>20}{'Delta':>10}")
    print("-" * 78)
    for key in targets:
        feat_name, name = BASELINES[key]
        rows = [r for r in all_rows if r["baseline"] == name]
        if not rows:
            continue
        sent_uar = np.mean([r["uar"] for r in rows])

        summary_path = config.baseline_dir(name) / f"{name}_summary.csv"
        loso_uar = np.nan
        if summary_path.exists():
            summary = pd.read_csv(summary_path, index_col=0)
            if "uar" in summary.index:
                loso_uar = summary.loc["uar", "mean"]

        delta = sent_uar - loso_uar if not np.isnan(loso_uar) else np.nan
        print(f"{key:<14}{loso_uar*100:>15.2f}%{sent_uar*100:>19.2f}%{delta*100:>+9.2f}pp")


if __name__ == "__main__":
    main()
