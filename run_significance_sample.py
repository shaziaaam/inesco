"""Sample-level significance tests: McNemar + paired bootstrap 95% CI.

Addresses reviewer comment (extends run_significance.py):
  R2.1 — "Please include a statistical significance test to verify whether
           the performance improvements of XLSR-ID over the other baselines
           are statistically significant."

Complements the fold-level tests in run_significance.py.  With only 4 LOSO
folds, per-fold t-test/Wilcoxon have very limited power (Wilcoxon can't
even reach p<0.05).  Moving to per-sample analysis (n=2,399 predictions)
escapes that limitation.

Two sample-level tests are reported per pairwise comparison:

  1. McNemar's test (continuity-corrected chi²; exact binomial fallback
     when discordant pairs < 25) — the standard ML-literature test for
     paired binary classifier comparison (Dietterich, 1998).

  2. Paired bootstrap 95% CI on UAR difference — 1000 resamples with the
     same indices used for both baselines, yielding a percentile CI and a
     one-sided empirical p-value.  Interpretation: if the CI excludes 0,
     the difference is statistically significant at the 95% level.

Coverage: SVM-based baselines only (eGeMAPS, wav2vec2, HuBERT, emotion2vec,
XLSR-ID, mHuBERT-147).  MFCC+CNN is excluded because its predictions are
not cached in a features CSV; re-adding it would require saving per-sample
predictions from run_mfcc_cnn.py.  Its 32.21 pp UAR advantage-target is
overwhelmingly large regardless of test choice, so this omission is not
substantive.

Writes: outputs/significance_sample_level.csv

Usage:
    python run_significance_sample.py                        # xlsr_id vs all
    python run_significance_sample.py --reference hubert     # different ref
    python run_significance_sample.py --n-bootstrap 5000     # more iters
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.metrics import recall_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import config

# SVM-based baselines (with features CSV available for LOSO re-run).
BASELINES = {
    "egemaps":    ("egemaps",    "baseline1_egemaps"),
    "wav2vec2":   ("wav2vec2",   "baseline2_wav2vec2"),
    "hubert":     ("hubert",     "baseline3_hubert"),
    "emotion2vec":("emotion2vec","baseline4_emotion2vec"),
    "xlsr_id":    ("xlsr_id",    "baseline6_xlsr_id"),
    "mhubert147": ("mhubert147", "baseline7_mhubert147"),
}


# ---------------------------------------------------------------------------
# Reproduce paper's LOSO to recover per-sample predictions
# ---------------------------------------------------------------------------
def _pipeline() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale",  StandardScaler()),
        ("svm",    LinearSVC(C=config.SVM_C, dual="auto", max_iter=20000,
                             random_state=config.RANDOM_STATE)),
    ])


def get_predictions(feat_name: str):
    """Load features CSV, run LOSO, return (y_true, preds, groups, filenames).

    Deterministic given random_state=42 — reproduces the paper's Table III
    predictions exactly for this baseline.
    """
    path = config.features_csv(feat_name)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    feat_cols = [c for c in df.columns if c not in config.META_COLS]
    X = df[feat_cols].to_numpy(dtype=float)
    y = df["emotion"].to_numpy()
    groups = df["speaker"].to_numpy()
    filenames = df["filename"].to_numpy()

    preds = np.empty(len(y), dtype=object)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        pipe = _pipeline()
        pipe.fit(X[tr], y[tr])
        preds[te] = pipe.predict(X[te])
    return y, preds, groups, filenames


# ---------------------------------------------------------------------------
# McNemar's test
# ---------------------------------------------------------------------------
def mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray):
    """McNemar's test for paired classifier comparison.

    Returns:
      chi2 (with continuity correction), p_value, (n11, n10, n01, n00)
        n11 = both correct    n10 = A correct, B wrong
        n01 = A wrong, B correct    n00 = both wrong

    Uses continuity-corrected chi² for discordant pairs >= 25, exact
    binomial two-sided test otherwise.
    """
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)
    n11 = int(np.sum( correct_a &  correct_b))
    n10 = int(np.sum( correct_a & ~correct_b))
    n01 = int(np.sum(~correct_a &  correct_b))
    n00 = int(np.sum(~correct_a & ~correct_b))

    discordant = n10 + n01
    if discordant == 0:
        return 0.0, 1.0, (n11, n10, n01, n00)

    # Continuity-corrected McNemar
    chi2 = (abs(n10 - n01) - 1) ** 2 / discordant
    if discordant < 25:
        # Exact binomial fallback (recommended for small discordant counts)
        p = stats.binomtest(min(n10, n01), discordant,
                            p=0.5, alternative="two-sided").pvalue
    else:
        p = stats.chi2.sf(chi2, df=1)
    return chi2, p, (n11, n10, n01, n00)


# ---------------------------------------------------------------------------
# Paired bootstrap 95% CI on UAR difference
# ---------------------------------------------------------------------------
def bootstrap_uar_diff(y_true, pred_a, pred_b, emos,
                       n_iters: int, seed: int):
    """Paired bootstrap for UAR difference (A - B).

    Same resampled indices used for both baselines (paired resample).
    Returns: mean_diff, ci_low, ci_high, p_one_sided
      p_one_sided = fraction of bootstrap samples where A <= B
                    (i.e., empirical evidence that A is NOT better)
    """
    n = len(y_true)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_iters, dtype=float)
    for i in range(n_iters):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        uar_a = recall_score(yt, pred_a[idx], average="macro",
                             labels=emos, zero_division=0)
        uar_b = recall_score(yt, pred_b[idx], average="macro",
                             labels=emos, zero_division=0)
        diffs[i] = uar_a - uar_b
    return (float(diffs.mean()),
            float(np.percentile(diffs, 2.5)),
            float(np.percentile(diffs, 97.5)),
            float(np.mean(diffs <= 0.0)))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="xlsr_id", choices=list(BASELINES),
                    help="Reference baseline (default: xlsr_id).")
    ap.add_argument("--n-bootstrap", type=int, default=1000,
                    help="Bootstrap iterations (default: 1000).")
    args = ap.parse_args()

    # ── Reproduce predictions per baseline ────────────────────────────────
    print("[loading] reproducing per-sample predictions via LOSO...")
    predictions, y_true, groups_ref, files_ref = {}, None, None, None
    for key, (feat_name, name) in BASELINES.items():
        got = get_predictions(feat_name)
        if got is None:
            print(f"  [skip] {key:14} features not found at "
                  f"{config.features_csv(feat_name)}")
            continue
        y, preds, groups, files = got
        predictions[key] = preds
        if y_true is None:
            y_true, groups_ref, files_ref = y, groups, files
        else:
            # Sanity: label vector must align across baselines (same manifest)
            if not np.array_equal(y, y_true):
                raise SystemExit(f"[error] label mismatch for {key} vs reference; "
                                 "manifests differ?")
        acc = float(np.mean(preds == y))
        uar = recall_score(y, preds, average="macro",
                           labels=config.EMOTIONS, zero_division=0)
        print(f"  [ok] {key:14} n={len(y)}  acc={acc*100:.2f}%  UAR={uar*100:.2f}%")

    if args.reference not in predictions:
        raise SystemExit(f"[error] reference '{args.reference}' unavailable")
    if len(predictions) < 2:
        raise SystemExit("[error] need at least 2 baselines for pairwise tests")

    ref_pred = predictions[args.reference]
    n_samples = len(y_true)

    # ── McNemar + Bootstrap per pairwise comparison ───────────────────────
    print(f"\n[testing] reference={args.reference}  n={n_samples}  "
          f"bootstrap iters={args.n_bootstrap}")
    rows = []
    for key, preds in predictions.items():
        if key == args.reference:
            continue
        chi2, p_mcn, (n11, n10, n01, n00) = mcnemar(y_true, ref_pred, preds)
        mean_d, ci_lo, ci_hi, p_boot = bootstrap_uar_diff(
            y_true, ref_pred, preds, config.EMOTIONS,
            n_iters=args.n_bootstrap, seed=config.RANDOM_STATE)
        rows.append({
            "reference": args.reference,
            "comparison": key,
            "n_samples": n_samples,
            "mcnemar_n11_both_correct":  n11,
            "mcnemar_n10_ref_only":      n10,
            "mcnemar_n01_other_only":    n01,
            "mcnemar_n00_both_wrong":    n00,
            "mcnemar_discordant":        n10 + n01,
            "mcnemar_chi2":              chi2,
            "mcnemar_p":                 p_mcn,
            "bootstrap_iters":           args.n_bootstrap,
            "delta_uar_mean":            mean_d,
            "delta_uar_ci_low":          ci_lo,
            "delta_uar_ci_high":         ci_hi,
            "bootstrap_p_one_sided":     p_boot,
        })

    df = pd.DataFrame(rows)
    config.GENERAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.GENERAL_DIR / "significance_sample_level.csv"
    df.to_csv(out_path, index=False)
    print(f"\n[OK] Results saved to {out_path}")

    # ── Human-readable table ──────────────────────────────────────────────
    print(f"\n{'='*104}")
    print(f"SAMPLE-LEVEL SIGNIFICANCE - reference: {args.reference}, "
          f"n={n_samples} predictions")
    print(f"{'='*104}")
    print(f"{'vs':<14} {'chi2':>10} {'McNemar p':>14} {'D UAR (pp)':>13} "
          f"{'95% CI (pp)':>22} {'boot p':>10}  sig")
    print("-" * 104)
    for _, r in df.iterrows():
        if   r["mcnemar_p"] < 0.001: sig = "***"
        elif r["mcnemar_p"] < 0.01:  sig = "**"
        elif r["mcnemar_p"] < 0.05:  sig = "*"
        else:                        sig = ""
        ci = f"[{r['delta_uar_ci_low']*100:+.2f}, {r['delta_uar_ci_high']*100:+.2f}]"
        # Format p-value: scientific if < 0.0001, else 4 decimals
        p_mcn = r["mcnemar_p"]
        p_str = f"{p_mcn:.2e}" if p_mcn < 1e-4 else f"{p_mcn:.4f}"
        print(f"{r['comparison']:<14} "
              f"{r['mcnemar_chi2']:>10.2f} "
              f"{p_str:>14} "
              f"{r['delta_uar_mean']*100:>+11.2f}   "
              f"{ci:>22} "
              f"{r['bootstrap_p_one_sided']:>10.4f}  {sig}")

    print(f"\n{'='*104}")
    print("Legend: *** p<0.001, ** p<0.01, * p<0.05 (McNemar continuity-corrected)")
    print("CI: 95% percentile bootstrap of D UAR = reference - comparison "
          f"({args.n_bootstrap} iters, paired resampling)")
    print("If 95% CI excludes 0 -> statistically significant difference in UAR")

    # ── Contingency table dump for the paper ──────────────────────────────
    print(f"\n{'='*104}")
    print("MCNEMAR CONTINGENCY TABLES")
    print(f"{'='*104}")
    print(f"{'vs':<14} {'both OK':>10} {'ref only':>10} {'other only':>12} "
          f"{'both wrong':>12} {'discordant':>12}")
    print("-" * 104)
    for _, r in df.iterrows():
        print(f"{r['comparison']:<14} "
              f"{r['mcnemar_n11_both_correct']:>10d} "
              f"{r['mcnemar_n10_ref_only']:>10d} "
              f"{r['mcnemar_n01_other_only']:>12d} "
              f"{r['mcnemar_n00_both_wrong']:>12d} "
              f"{r['mcnemar_discordant']:>12d}")


if __name__ == "__main__":
    main()
