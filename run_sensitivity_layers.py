"""Sensitivity analysis: LOSO on SSL embeddings with layer aggregation (R1.4).

Addresses reviewer comment:
  R1.4 — "Is the SSL embedding taken only from the final transformer layer?
          Have you tried averaging the last few layers (e.g., 4)?"

Runs the paper's identical LOSO pipeline (impute -> z-norm -> LinearSVC C=1.0)
on the feature tables produced by extract_ssl_layers.py.  Reports a comparison
across four layer configurations: last1 (paper), last4, last8, meanall.

Prerequisite: run extract_ssl_layers.py first for each --model to generate the
input CSVs (features_{model}_{config}.csv).

Writes:
  outputs/sensitivity_layers_sweep.csv  -- one row per (baseline, layer_config)

Usage:
    python run_sensitivity_layers.py                    # all 3 SSL models
    python run_sensitivity_layers.py --baseline xlsr_id # one model
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import config

LAYER_CONFIGS = ["last1", "last4", "last8", "meanall"]

# emotion2vec excluded: it exposes only a task-specific utterance-level
# embedding via FunASR (Ma et al. 2024), not raw transformer hidden states.
BASELINES = {
    "wav2vec2":   ("wav2vec2",   "baseline2_wav2vec2"),
    "hubert":     ("hubert",     "baseline3_hubert"),
    "xlsr_id":    ("xlsr_id",    "baseline6_xlsr_id"),
    "mhubert147": ("mhubert147", "baseline7_mhubert147"),
}


def _linear_pipeline() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale",  StandardScaler()),
        ("svm",    LinearSVC(C=config.SVM_C, dual="auto", max_iter=20000,
                             random_state=config.RANDOM_STATE)),
    ])


def run_loso_layers(df: pd.DataFrame, name: str, layer_cfg: str) -> dict:
    feat_cols = [c for c in df.columns if c not in config.META_COLS]
    X = df[feat_cols].to_numpy(dtype=float)
    y = df["emotion"].to_numpy()
    groups = df["speaker"].to_numpy()
    emos = config.EMOTIONS

    preds = np.empty(len(y), dtype=object)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        pipe = _linear_pipeline()
        pipe.fit(X[tr], y[tr])
        preds[te] = pipe.predict(X[te])

    fold_accs, fold_f1s, fold_uars = [], [], []
    for sp in sorted(pd.unique(groups)):
        m = groups == sp
        yt, yp = y[m], preds[m]
        fold_accs.append(accuracy_score(yt, yp))
        fold_f1s.append(f1_score(yt, yp, average="macro", labels=emos))
        fold_uars.append(recall_score(yt, yp, average="macro", labels=emos))

    return {
        "baseline": name,
        "layer_config": layer_cfg,
        "feature_dim": X.shape[1],
        "accuracy_mean": np.mean(fold_accs),
        "accuracy_std": np.std(fold_accs, ddof=1),
        "macro_f1_mean": np.mean(fold_f1s),
        "macro_f1_std": np.std(fold_f1s, ddof=1),
        "uar_mean": np.mean(fold_uars),
        "uar_std": np.std(fold_uars, ddof=1),
        "pooled_accuracy": accuracy_score(y, preds),
        "pooled_macro_f1": f1_score(y, preds, average="macro", labels=emos),
        "pooled_uar": recall_score(y, preds, average="macro", labels=emos),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", choices=list(BASELINES))
    args = ap.parse_args()

    targets = [args.baseline] if args.baseline else list(BASELINES)
    all_results = []

    for key in targets:
        feat_name, name = BASELINES[key]
        print(f"\n{'='*60}")
        print(f"  {key.upper()}")
        print(f"{'='*60}")

        for cfg in LAYER_CONFIGS:
            path = config.features_csv(f"{feat_name}_{cfg}")
            if not Path(path).exists():
                print(f"  {cfg:<9} ... [skip] features not found at {path}")
                continue
            df = pd.read_csv(path)
            print(f"  {cfg:<9} ...", end=" ", flush=True)
            result = run_loso_layers(df, name, cfg)
            all_results.append(result)
            print(f"UAR={result['uar_mean']*100:5.2f}±{result['uar_std']*100:5.2f}  "
                  f"Acc={result['accuracy_mean']*100:5.2f}±{result['accuracy_std']*100:5.2f}  "
                  f"F1={result['macro_f1_mean']*100:5.2f}±{result['macro_f1_std']*100:5.2f}")

    # --- Save ---------------------------------------------------------------
    results_df = pd.DataFrame(all_results)
    config.GENERAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.GENERAL_DIR / "sensitivity_layers_sweep.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\n[OK] Full results saved to {out_path}")

    # --- Summary table ------------------------------------------------------
    print(f"\n{'='*78}")
    print("SENSITIVITY ANALYSIS: SSL layer aggregation (LinearSVC, C=1.0)")
    print(f"{'='*78}")
    header = f"{'Baseline':<14}"
    for c in LAYER_CONFIGS:
        header += f"{c:>16}"
    print(header)
    print("-" * 78)
    for key in targets:
        _, name = BASELINES[key]
        row_str = f"{key:<14}"
        for cfg in LAYER_CONFIGS:
            match = [r for r in all_results
                     if r["baseline"] == name and r["layer_config"] == cfg]
            if match:
                r = match[0]
                row_str += f"  {r['uar_mean']*100:5.2f}±{r['uar_std']*100:5.2f} "
            else:
                row_str += f"{'--':>16}"
        print(row_str)

    # --- Ranking per config -------------------------------------------------
    print(f"\n{'='*78}")
    print("RANKING BY UAR AT EACH LAYER CONFIG")
    print(f"{'='*78}")
    for cfg in LAYER_CONFIGS:
        rows = [r for r in all_results if r["layer_config"] == cfg]
        if not rows:
            continue
        rows.sort(key=lambda r: r["uar_mean"], reverse=True)
        line = " > ".join(
            f"{r['baseline'].replace('baseline', 'b')}({r['uar_mean']*100:.2f})"
            for r in rows)
        print(f"  {cfg:<9}  {line}")

    # --- Best layer per baseline --------------------------------------------
    print(f"\n{'='*78}")
    print("BEST LAYER CONFIG PER BASELINE")
    print(f"{'='*78}")
    for key in targets:
        _, name = BASELINES[key]
        rows = [r for r in all_results if r["baseline"] == name]
        if not rows:
            continue
        best = max(rows, key=lambda r: r["uar_mean"])
        last1 = [r for r in rows if r["layer_config"] == "last1"]
        delta_str = ""
        if last1:
            delta = best["uar_mean"] - last1[0]["uar_mean"]
            delta_str = f"  (delta vs last1: {delta*100:+.2f} pp)"
        print(f"  {key:<14} best={best['layer_config']:<9} "
              f"UAR={best['uar_mean']*100:.2f}%{delta_str}")


if __name__ == "__main__":
    main()
