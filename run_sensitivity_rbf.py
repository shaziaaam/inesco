"""Sensitivity analysis: LOSO with RBF-kernel SVM for all SVM-based baselines.

Addresses reviewer comments:
  R1.1 — "Why Linear SVM instead of RBF?"
  R2.2 — "a brief sensitivity analysis with alternative downstream classifiers"

Same pipeline as the main paper (impute → z-norm → SVM), but swaps LinearSVC
for SVC(kernel="rbf").  Same fixed C (config.SVM_C), un-tuned gamma="scale".
Writes results to outputs/<name>_rbf_* files alongside the existing Linear SVM
results.

Usage:
    python run_sensitivity_rbf.py                    # all 5 baselines
    python run_sensitivity_rbf.py --baseline xlsr_id # one baseline
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config

BASELINES = {
    "egemaps":    ("egemaps",    "baseline1_egemaps"),
    "wav2vec2":   ("wav2vec2",   "baseline2_wav2vec2"),
    "hubert":     ("hubert",     "baseline3_hubert"),
    "emotion2vec":("emotion2vec","baseline4_emotion2vec"),
    "xlsr_id":    ("xlsr_id",    "baseline6_xlsr_id"),
    "mhubert147": ("mhubert147", "baseline7_mhubert147"),
}


def _rbf_pipeline() -> Pipeline:
    """RBF SVM pipeline — same structure as paper, different kernel."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale",  StandardScaler()),
        ("svm",    SVC(kernel="rbf", C=config.SVM_C, gamma="scale",
                       random_state=config.RANDOM_STATE)),
    ])


def run_rbf_loso(df: pd.DataFrame, name: str) -> dict:
    """LOSO evaluation with RBF SVM. Mirrors common.report_loso output format."""
    feat_cols = [c for c in df.columns if c not in config.META_COLS]
    X = df[feat_cols].to_numpy(dtype=float)
    y = df["emotion"].to_numpy()
    groups = df["speaker"].to_numpy()
    emos = config.EMOTIONS
    print(f"[{name}] X={X.shape}  classifier=SVC(rbf, C={config.SVM_C}, gamma='scale')")

    preds = np.empty(len(y), dtype=object)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        pipe = _rbf_pipeline()
        pipe.fit(X[tr], y[tr])
        preds[te] = pipe.predict(X[te])

    # --- Per-fold metrics (mirrors common.report_loso) ----------------------
    fold_rows, cm_frames = [], []
    for sp in sorted(pd.unique(groups)):
        m = groups == sp
        yt, yp = y[m], preds[m]
        row = {
            "test_speaker": sp,
            "n_test": int(m.sum()),
            "accuracy": accuracy_score(yt, yp),
            "macro_f1": f1_score(yt, yp, average="macro", labels=emos),
            "uar": recall_score(yt, yp, average="macro", labels=emos),
        }
        prec = precision_score(yt, yp, average=None, labels=emos, zero_division=0)
        rec = recall_score(yt, yp, average=None, labels=emos, zero_division=0)
        f1c = f1_score(yt, yp, average=None, labels=emos, zero_division=0)
        for i, e in enumerate(emos):
            row[f"precision_{e}"] = prec[i]
            row[f"recall_{e}"] = rec[i]
            row[f"f1_{e}"] = f1c[i]
        fold_rows.append(row)
        print(f"  fold test={sp:5}  acc={row['accuracy']:.3f}  "
              f"macroF1={row['macro_f1']:.3f}  UAR={row['uar']:.3f}")

        cm = confusion_matrix(yt, yp, labels=emos)
        cmf = pd.DataFrame(cm, index=emos, columns=emos).reset_index(names="true")
        cmf.insert(0, "fold", sp)
        cm_frames.append(cmf)

    fold_df = pd.DataFrame(fold_rows)
    metric_cols = [c for c in fold_df.columns if c not in ("test_speaker", "n_test")]

    pooled_acc = accuracy_score(y, preds)
    pooled_f1 = f1_score(y, preds, average="macro", labels=emos)
    pooled_uar = recall_score(y, preds, average="macro", labels=emos)

    print("-" * 58)
    print(f"[{name}] per-speaker mean ± std over {len(fold_df)} folds:")
    for mname in ("accuracy", "macro_f1", "uar"):
        print(f"    {mname:9} {fold_df[mname].mean():.3f} ± {fold_df[mname].std():.3f}")
    print(f"[{name}] pooled: acc={pooled_acc:.3f}  macroF1={pooled_f1:.3f}  UAR={pooled_uar:.3f}")
    print("\n" + classification_report(y, preds, labels=emos, digits=3))

    # --- Write outputs (per-baseline folder, alongside main LOSO results) ---
    # name looks like "baseline6_xlsr_id_rbf"; strip the "_rbf" suffix to get
    # the per-baseline directory the main pipeline uses.
    base_name = name[:-len("_rbf")] if name.endswith("_rbf") else name
    out_dir = config.baseline_dir(base_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    fold_df.to_csv(out_dir / f"{name}_per_fold_results.csv", index=False)

    summary = fold_df[metric_cols].agg(["mean", "std"]).T
    summary.index.name = "metric"
    summary.loc["pooled_accuracy"] = [pooled_acc, np.nan]
    summary.loc["pooled_macro_f1"] = [pooled_f1, np.nan]
    summary.loc["pooled_uar"] = [pooled_uar, np.nan]
    summary.to_csv(out_dir / f"{name}_summary.csv")

    pooled_cm = confusion_matrix(y, preds, labels=emos)
    pooled_frame = pd.DataFrame(pooled_cm, index=emos, columns=emos).reset_index(names="true")
    pooled_frame.insert(0, "fold", "POOLED")
    pd.concat(cm_frames + [pooled_frame], ignore_index=True).to_csv(
        out_dir / f"{name}_confusion_matrices.csv", index=False)

    print(f"[{name}] results written to {out_dir}")
    return {"accuracy": pooled_acc, "macro_f1": pooled_f1, "uar": pooled_uar,
            "accuracy_std": fold_df["accuracy"].std(),
            "macro_f1_std": fold_df["macro_f1"].std(),
            "uar_std": fold_df["uar"].std()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", choices=list(BASELINES))
    args = ap.parse_args()

    targets = [args.baseline] if args.baseline else list(BASELINES)
    results = {}
    for key in targets:
        feat_name, name = BASELINES[key]
        path = config.features_csv(feat_name)
        if not Path(path).exists():
            print(f"[skip] {key}: features not found at {path}")
            continue
        df = pd.read_csv(path)
        results[key] = run_rbf_loso(df, f"{name}_rbf")

    # Summary table
    print("\n" + "=" * 70)
    print("SENSITIVITY ANALYSIS: RBF SVM (C={}, gamma='scale')".format(config.SVM_C))
    print("=" * 70)
    print(f"{'Baseline':<14} {'Accuracy':>14} {'Macro-F1':>14} {'UAR':>14}")
    print("-" * 70)
    for key, r in results.items():
        if r:
            print(f"{key:<14} "
                  f"{r['accuracy']*100:5.2f}±{r['accuracy_std']*100:5.2f}  "
                  f"{r['macro_f1']*100:5.2f}±{r['macro_f1_std']*100:5.2f}  "
                  f"{r['uar']*100:5.2f}±{r['uar_std']*100:5.2f}")


if __name__ == "__main__":
    main()
