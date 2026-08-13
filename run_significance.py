"""Statistical significance tests for pairwise baseline comparisons (LOSO).

Addresses reviewer comment:
  R2.1 — "Please include a statistical significance test to verify whether
           the performance improvements of XLSR-ID over the other baselines
           are statistically significant."

Tests performed on per-fold UAR (4 folds from LOSO, 4 speakers):
  1. Paired t-test  (parametric, assumes normal differences)
  2. Wilcoxon signed-rank test (non-parametric, distribution-free)

IMPORTANT CAVEAT: With only 4 folds, both tests have very low statistical
power.  The Wilcoxon signed-rank test's minimum two-sided p-value with n=4
is 2^(1-n) = 2^(-3) = 0.125, so p < 0.05 is *impossible* — this is an
inherent limitation of the 4-speaker LOSO design, not a flaw in the test.
We report both tests with this caveat explicitly stated.

Usage:
    python run_significance.py                          # all baselines
    python run_significance.py --reference xlsr_id      # change reference
    python run_significance.py --metric uar             # default
    python run_significance.py --metric accuracy
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import config

# ── Baseline registry (must match per-fold CSV naming) ────────────────────
BASELINES = {
    "mfcc_cnn":   "baseline5_mfcc_cnn",
    "egemaps":    "baseline1_egemaps",
    "wav2vec2":   "baseline2_wav2vec2",
    "hubert":     "baseline3_hubert",
    "emotion2vec":"baseline4_emotion2vec",
    "xlsr_id":    "baseline6_xlsr_id",
    # "xlsr_53":  "baseline7_xlsr_53",  # uncomment after running extraction
}


def load_per_fold(name: str, metric: str) -> np.ndarray | None:
    """Load per-fold metric values from a baseline's per_fold_results.csv.

    Primary location: outputs/baselines/<name>/<name>_per_fold_results.csv.
    Legacy fallbacks kept for backward compatibility with older runs whose
    outputs were emitted directly under outputs/ or outputs/results/.
    """
    candidates = [
        config.baseline_dir(name) / f"{name}_per_fold_results.csv",
        config.OUTPUT_DIR / f"{name}_per_fold_results.csv",
        config.OUTPUT_DIR / "results" / f"{name}_per_fold_results.csv",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return None
    df = pd.read_csv(path)
    if metric not in df.columns:
        return None
    return df[metric].to_numpy()


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Paired Cohen's d (effect size) for paired samples."""
    diff = a - b
    if diff.std() == 0:
        return float("inf") if diff.mean() != 0 else 0.0
    return diff.mean() / diff.std()


def run_pairwise_tests(
    data: dict[str, np.ndarray], reference: str | None, metric: str
) -> pd.DataFrame:
    """Run paired t-test and Wilcoxon signed-rank test for all pairs."""
    rows = []

    if reference:
        # Compare reference vs all others
        if reference not in data:
            raise ValueError(f"Reference '{reference}' not found in loaded baselines")
        pairs = [(reference, k) for k in data if k != reference]
    else:
        # All pairwise combinations
        pairs = list(combinations(sorted(data.keys()), 2))

    for a_key, b_key in pairs:
        a, b = data[a_key], data[b_key]
        n = len(a)

        # Means
        mean_a, mean_b = a.mean(), b.mean()
        diff_mean = mean_a - mean_b

        # Paired t-test
        t_stat, t_pval = stats.ttest_rel(a, b)

        # Wilcoxon signed-rank test (requires n >= 6 ideally, but we try)
        try:
            # With n=4, Wilcoxon min p-value is 0.0625
            w_stat, w_pval = stats.wilcoxon(a, b, alternative="two-sided")
        except ValueError:
            # All differences are zero
            w_stat, w_pval = np.nan, 1.0

        # Effect size (Cohen's d for paired samples)
        d = cohens_d(a, b)

        rows.append({
            "baseline_A": a_key,
            "baseline_B": b_key,
            f"mean_{metric}_A": mean_a,
            f"mean_{metric}_B": mean_b,
            f"diff_{metric}": diff_mean,
            "n_folds": n,
            "paired_t_stat": t_stat,
            "paired_t_pval": t_pval,
            "wilcoxon_stat": w_stat,
            "wilcoxon_pval": w_pval,
            "cohens_d": d,
        })

    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="xlsr_id",
                    help="Reference baseline for pairwise comparisons (default: xlsr_id)")
    ap.add_argument("--metric", default="uar", choices=["uar", "accuracy", "macro_f1"],
                    help="Metric to test (default: uar)")
    ap.add_argument("--all-pairs", action="store_true",
                    help="Test all pairwise combinations instead of reference vs others")
    args = ap.parse_args()

    # ── Load per-fold data ────────────────────────────────────────────────
    data = {}
    for key, name in BASELINES.items():
        vals = load_per_fold(name, args.metric)
        if vals is not None:
            data[key] = vals
            print(f"  [ok] {key:14} {args.metric} per fold: "
                  + "  ".join(f"{v:.4f}" for v in vals)
                  + f"  (mean={vals.mean():.4f})")
        else:
            print(f"  [skip] {key:14} — per-fold results not found")

    if len(data) < 2:
        print("[error] Need at least 2 baselines with per-fold results")
        return

    # ── Run tests ─────────────────────────────────────────────────────────
    ref = None if args.all_pairs else args.reference
    results = run_pairwise_tests(data, ref, args.metric)

    # ── Print results ─────────────────────────────────────────────────────
    print(f"\n{'='*90}")
    print(f"STATISTICAL SIGNIFICANCE TESTS — metric: {args.metric.upper()}")
    if ref:
        print(f"Reference baseline: {ref}")
    print(f"{'='*90}")
    print(f"\n[!] CAVEAT: With only 4 LOSO folds, statistical power is very low.")
    print(f"   Wilcoxon signed-rank test minimum two-sided p-value with n=4 is 0.125 (>0.05).")
    print(f"   Results should be interpreted as indicative, not definitive.\n")

    print(f"{'Comparison':<30} {'D_'+args.metric:>10} {'t-stat':>8} {'t-pval':>8} "
          f"{'W-stat':>8} {'W-pval':>8} {'Cohen d':>8} {'Sig?':>6}")
    print("-" * 90)

    for _, r in results.iterrows():
        comp = f"{r['baseline_A']} vs {r['baseline_B']}"
        diff = r[f"diff_{args.metric}"]
        sig = "(+)" if r["paired_t_pval"] < 0.10 else ""
        if r["paired_t_pval"] < 0.05:
            sig = "*"
        if r["paired_t_pval"] < 0.01:
            sig = "**"

        print(f"{comp:<30} {diff*100:>+9.2f}pp "
              f"{r['paired_t_stat']:>8.3f} {r['paired_t_pval']:>8.4f} "
              f"{r['wilcoxon_stat']:>8.1f} {r['wilcoxon_pval']:>8.4f} "
              f"{r['cohens_d']:>8.2f} {sig:>6}")

    print(f"\n{'='*90}")
    print("Legend: ** p<0.01, * p<0.05, (+) p<0.10 (paired t-test)")
    print("Cohen's d interpretation: |d|<0.2 negligible, 0.2-0.5 small, "
          "0.5-0.8 medium, >0.8 large")

    # ── Effect size summary ───────────────────────────────────────────────
    if ref:
        print(f"\n{'='*90}")
        print(f"EFFECT SIZE SUMMARY (reference: {ref})")
        print(f"{'='*90}")
        for _, r in results.iterrows():
            d = abs(r["cohens_d"])
            if d >= 0.8:
                interp = "LARGE"
            elif d >= 0.5:
                interp = "MEDIUM"
            elif d >= 0.2:
                interp = "SMALL"
            else:
                interp = "NEGLIGIBLE"
            print(f"  vs {r['baseline_B']:<14} Cohen's d = {r['cohens_d']:>+.2f}  ({interp})")

    # ── Save results ──────────────────────────────────────────────────────
    config.GENERAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.GENERAL_DIR / f"significance_tests_{args.metric}.csv"
    results.to_csv(out_path, index=False)
    print(f"\n[OK] Results saved to {out_path}")


if __name__ == "__main__":
    main()
