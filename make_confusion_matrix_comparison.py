"""Generate outputs/confusion_matrix_comparison.png (Fig. 2 in the paper):
pooled LOSO confusion matrices for the weakest and strongest baselines,
with square cells so it stays legible when placed in a single paper column.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import config

EMOS = config.EMOTIONS

PANELS = [
    ("baseline5_mfcc_cnn", "MFCC+CNN", "weakest"),
    ("baseline6_xlsr_id", "XLSR-ID", "strongest"),
]


def pooled_confusion(name):
    cmf = pd.read_csv(config.baseline_dir(name) / f"{name}_confusion_matrices.csv")
    pooled = cmf[cmf["fold"] == "POOLED"].set_index("true")[EMOS]
    return pooled.loc[EMOS].to_numpy()


def pooled_uar(name):
    summary = pd.read_csv(config.baseline_dir(name) / f"{name}_summary.csv", index_col=0)
    return summary.loc["pooled_uar"].iloc[0]


fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.6))

for ax, (name, label, rank) in zip(axes, PANELS):
    cm = pooled_confusion(name)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    uar = pooled_uar(name)
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
        xticklabels=EMOS, yticklabels=EMOS, square=True, cbar=False, ax=ax,
        annot_kws={"size": 11},
    )
    ax.tick_params(labelsize=9)
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("True", fontsize=10)
    letter = "a" if rank == "weakest" else "b"
    ax.set_title(f"({letter}) {label} ({rank}, UAR={uar*100:.1f}%)", fontsize=10)

plt.tight_layout()
config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
dest = config.FIGURES_DIR / "confusion_matrix_comparison.png"
plt.savefig(dest, dpi=200, bbox_inches="tight")
print(f"saved {dest}")
