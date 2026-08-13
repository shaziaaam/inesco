"""Sensitivity analysis: LOSO with varying SVM C values for all SVM-based baselines.

Addresses reviewer comment:
  R1.2 — "Why was the SVM regularization parameter (C) fixed at 1.0?
           Was any preliminary hyperparameter tuning performed?"

Sweeps C ∈ {0.001, 0.01, 0.1, 1.0, 10.0} — a standard logarithmic range
used in SER literature (e.g., INTERSPEECH ComParE baselines sweep 1e-5..1;
recent eGeMAPS+SVM studies commonly use {0.01, 0.1, 1, 10, 100}).  We use
five values centered on the paper's fixed C=1.0 to show ranking robustness.

Same pipeline as the main paper (impute → z-norm → LinearSVC), only C varies.
Writes a summary CSV and prints a comparison table.

Usage:
    python run_sensitivity_c.py                    # all 5 baselines
    python run_sensitivity_c.py --baseline xlsr_id # one baseline
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import config

# ── C values to sweep ─────────────────────────────────────────────────────
# Extended range: several baselines' UAR was still improving at the edge of
# the original {0.001..10.0} grid (wav2vec2/HuBERT/emotion2vec trending up
# toward the low end, eGeMAPS trending up toward the high end), so the true
# optimum wasn't bracketed. Widened to match the eGeMAPS paper's low end
# (Eyben et al. 2016 sweep down to 2.5e-5) and the common {1,10,100,1000}
# high-end convention.
C_VALUES = [0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

BASELINES = {
    "egemaps":    ("egemaps",    "baseline1_egemaps"),
    "wav2vec2":   ("wav2vec2",   "baseline2_wav2vec2"),
    "hubert":     ("hubert",     "baseline3_hubert"),
    "emotion2vec":("emotion2vec","baseline4_emotion2vec"),
    "xlsr_id":    ("xlsr_id",    "baseline6_xlsr_id"),
    "mhubert147": ("mhubert147", "baseline7_mhubert147"),
}


def _linear_pipeline(c_val: float) -> Pipeline:
    """Linear SVM pipeline with a specific C value."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale",  StandardScaler()),
        ("svm",    LinearSVC(C=c_val, dual="auto", max_iter=20000,
                             random_state=config.RANDOM_STATE)),
    ])


def run_loso_c(df: pd.DataFrame, name: str, c_val: float) -> dict:
    """LOSO evaluation with LinearSVC at a given C value."""
    feat_cols = [c for c in df.columns if c not in config.META_COLS]
    X = df[feat_cols].to_numpy(dtype=float)
    y = df["emotion"].to_numpy()
    groups = df["speaker"].to_numpy()
    emos = config.EMOTIONS

    preds = np.empty(len(y), dtype=object)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        pipe = _linear_pipeline(c_val)
        pipe.fit(X[tr], y[tr])
        preds[te] = pipe.predict(X[te])

    # Per-fold metrics
    fold_accs, fold_f1s, fold_uars = [], [], []
    for sp in sorted(pd.unique(groups)):
        m = groups == sp
        yt, yp = y[m], preds[m]
        fold_accs.append(accuracy_score(yt, yp))
        fold_f1s.append(f1_score(yt, yp, average="macro", labels=emos))
        fold_uars.append(recall_score(yt, yp, average="macro", labels=emos))

    pooled_acc = accuracy_score(y, preds)
    pooled_f1 = f1_score(y, preds, average="macro", labels=emos)
    pooled_uar = recall_score(y, preds, average="macro", labels=emos)

    return {
        "baseline": name,
        "C": c_val,
        "accuracy_mean": np.mean(fold_accs),
        "accuracy_std": np.std(fold_accs, ddof=1),
        "macro_f1_mean": np.mean(fold_f1s),
        "macro_f1_std": np.std(fold_f1s, ddof=1),
        "uar_mean": np.mean(fold_uars),
        "uar_std": np.std(fold_uars, ddof=1),
        "pooled_accuracy": pooled_acc,
        "pooled_macro_f1": pooled_f1,
        "pooled_uar": pooled_uar,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", choices=list(BASELINES))
    args = ap.parse_args()

    targets = [args.baseline] if args.baseline else list(BASELINES)
    all_results = []

    for key in targets:
        feat_name, name = BASELINES[key]
        path = config.features_csv(feat_name)
        if not Path(path).exists():
            print(f"[skip] {key}: features not found at {path}")
            continue
        df = pd.read_csv(path)
        print(f"\n{'='*60}")
        print(f"  {key.upper()}  (features: {df.shape[1] - len(config.META_COLS)}d)")
        print(f"{'='*60}")

        for c_val in C_VALUES:
            print(f"  C={c_val:<8} ...", end=" ", flush=True)
            result = run_loso_c(df, name, c_val)
            all_results.append(result)
            print(f"UAR={result['uar_mean']*100:5.2f}±{result['uar_std']*100:5.2f}  "
                  f"Acc={result['accuracy_mean']*100:5.2f}±{result['accuracy_std']*100:5.2f}  "
                  f"F1={result['macro_f1_mean']*100:5.2f}±{result['macro_f1_std']*100:5.2f}")

    # ── Save results ──────────────────────────────────────────────────────
    results_df = pd.DataFrame(all_results)
    config.GENERAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.GENERAL_DIR / "sensitivity_c_sweep.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\n[OK] Full results saved to {out_path}")

    # ── Summary table: UAR by baseline × C ────────────────────────────────
    print(f"\n{'='*78}")
    print("SENSITIVITY ANALYSIS: Linear SVM — C sweep")
    print(f"C values: {C_VALUES}")
    print(f"{'='*78}")

    # Header
    c_header = "".join(f"{'C='+str(c):>16}" for c in C_VALUES)
    print(f"{'Baseline':<14}{c_header}")
    print("-" * 78)

    # Per baseline
    for key in targets:
        _, name = BASELINES[key]
        row_str = f"{key:<14}"
        for c_val in C_VALUES:
            match = [r for r in all_results if r["baseline"] == name and r["C"] == c_val]
            if match:
                r = match[0]
                row_str += f"{r['uar_mean']*100:5.2f}±{r['uar_std']*100:5.2f}  "
            else:
                row_str += f"{'N/A':>16}"
        print(row_str)

    # ── Ranking consistency check ─────────────────────────────────────────
    print(f"\n{'='*78}")
    print("RANKING BY UAR AT EACH C VALUE")
    print(f"{'='*78}")
    for c_val in C_VALUES:
        c_rows = [r for r in all_results if r["C"] == c_val]
        c_rows.sort(key=lambda r: r["uar_mean"], reverse=True)
        ranking = [r["baseline"].replace("baseline", "b") for r in c_rows]
        uars = [f"{r['uar_mean']*100:.2f}" for r in c_rows]
        print(f"  C={c_val:<8}  " + " > ".join(
            f"{n}({u})" for n, u in zip(ranking, uars)))

    # ── Best C per baseline ───────────────────────────────────────────────
    print(f"\n{'='*78}")
    print("BEST C PER BASELINE (by mean UAR across folds)")
    print(f"{'='*78}")
    for key in targets:
        _, name = BASELINES[key]
        baseline_rows = [r for r in all_results if r["baseline"] == name]
        if baseline_rows:
            best = max(baseline_rows, key=lambda r: r["uar_mean"])
            delta_from_1 = best["uar_mean"] - [r for r in baseline_rows if r["C"] == 1.0][0]["uar_mean"]
            print(f"  {key:<14} best C={best['C']:<8} UAR={best['uar_mean']*100:.2f}%  "
                  f"(delta vs C=1.0: {delta_from_1*100:+.2f} pp)")


if __name__ == "__main__":
    main()
