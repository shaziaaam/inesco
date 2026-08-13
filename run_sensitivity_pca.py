"""Sensitivity analysis: LOSO with PCA-reduced SSL embeddings.

Addresses reviewer comment:
  R1.3 — "Does dimensionality reduction (e.g., PCA) affect SSL embedding
          performance?"

Sweeps n_components in {64, 128, 256} for the four SSL baselines only.
eGeMAPS is excluded because it is already low-dimensional (88-d); PCA to
target dims >= 88 is impossible and PCA to 64-d is not the question the
reviewer asked (which is scoped to SSL embeddings).

Same pipeline as the main paper (impute -> z-norm -> LinearSVC C=1.0) with
PCA inserted after StandardScaler.  PCA is fit ONLY on the training fold
(handled automatically by sklearn Pipeline), preventing test-fold leakage.

Writes:
  outputs/sensitivity_pca_sweep.csv  -- one row per (baseline, n_components)

Usage:
    python run_sensitivity_pca.py                    # all 4 SSL baselines
    python run_sensitivity_pca.py --baseline xlsr_id # one baseline
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import config

# n_components to sweep. eGeMAPS excluded (already 88-d).
N_COMPONENTS = [64, 128, 256]

BASELINES = {
    "wav2vec2":   ("wav2vec2",   "baseline2_wav2vec2"),
    "hubert":     ("hubert",     "baseline3_hubert"),
    "emotion2vec":("emotion2vec","baseline4_emotion2vec"),
    "xlsr_id":    ("xlsr_id",    "baseline6_xlsr_id"),
    "mhubert147": ("mhubert147", "baseline7_mhubert147"),
}


def _pca_pipeline(n_comp: int) -> Pipeline:
    """Linear SVM pipeline with PCA inserted after z-normalization."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale",  StandardScaler()),
        ("pca",    PCA(n_components=n_comp, random_state=config.RANDOM_STATE)),
        ("svm",    LinearSVC(C=config.SVM_C, dual="auto", max_iter=20000,
                             random_state=config.RANDOM_STATE)),
    ])


def run_loso_pca(df: pd.DataFrame, name: str, n_comp: int) -> dict:
    """LOSO evaluation with PCA-reduced features."""
    feat_cols = [c for c in df.columns if c not in config.META_COLS]
    X = df[feat_cols].to_numpy(dtype=float)
    y = df["emotion"].to_numpy()
    groups = df["speaker"].to_numpy()
    emos = config.EMOTIONS

    preds = np.empty(len(y), dtype=object)
    variance_ratios = []
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        pipe = _pca_pipeline(n_comp)
        pipe.fit(X[tr], y[tr])
        preds[te] = pipe.predict(X[te])
        variance_ratios.append(pipe.named_steps["pca"].explained_variance_ratio_.sum())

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
        "n_components": n_comp,
        "original_dim": X.shape[1],
        "explained_variance_mean": float(np.mean(variance_ratios)),
        "explained_variance_std": float(np.std(variance_ratios, ddof=1)),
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
        orig_dim = df.shape[1] - len(config.META_COLS)
        print(f"\n{'='*60}")
        print(f"  {key.upper()}  (original: {orig_dim}d)")
        print(f"{'='*60}")

        for n_comp in N_COMPONENTS:
            if n_comp >= orig_dim:
                print(f"  n_components={n_comp:<4} ... [skip] >= original dim ({orig_dim})")
                continue
            print(f"  n_components={n_comp:<4} ...", end=" ", flush=True)
            result = run_loso_pca(df, name, n_comp)
            all_results.append(result)
            print(f"UAR={result['uar_mean']*100:5.2f}±{result['uar_std']*100:5.2f}  "
                  f"Acc={result['accuracy_mean']*100:5.2f}±{result['accuracy_std']*100:5.2f}  "
                  f"var_exp={result['explained_variance_mean']*100:5.2f}%")

    # -- Save results ---------------------------------------------------------
    results_df = pd.DataFrame(all_results)
    config.GENERAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.GENERAL_DIR / "sensitivity_pca_sweep.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\n[OK] Full results saved to {out_path}")

    # -- Summary table --------------------------------------------------------
    print(f"\n{'='*78}")
    print("SENSITIVITY ANALYSIS: PCA on SSL embeddings (LinearSVC, C=1.0)")
    print(f"n_components: {N_COMPONENTS}")
    print(f"{'='*78}")
    header = f"{'Baseline':<14}{'orig':>6}"
    for n in N_COMPONENTS:
        header += f"{'n='+str(n):>16}"
    print(header)
    print("-" * 78)
    for key in targets:
        _, name = BASELINES[key]
        rows = [r for r in all_results if r["baseline"] == name]
        if not rows:
            continue
        row_str = f"{key:<14}{rows[0]['original_dim']:>6}"
        for n in N_COMPONENTS:
            match = [r for r in rows if r["n_components"] == n]
            if match:
                r = match[0]
                row_str += f"  {r['uar_mean']*100:5.2f}±{r['uar_std']*100:5.2f} "
            else:
                row_str += f"{'--':>16}"
        print(row_str)

    # -- Ranking by n_components ---------------------------------------------
    print(f"\n{'='*78}")
    print("RANKING BY UAR AT EACH n_components")
    print(f"{'='*78}")
    for n_comp in N_COMPONENTS:
        rows = [r for r in all_results if r["n_components"] == n_comp]
        if not rows:
            continue
        rows.sort(key=lambda r: r["uar_mean"], reverse=True)
        line = " > ".join(
            f"{r['baseline'].replace('baseline','b')}({r['uar_mean']*100:.2f})"
            for r in rows)
        print(f"  n={n_comp:<4}  {line}")


if __name__ == "__main__":
    main()
