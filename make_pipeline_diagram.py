"""Generate outputs/figures/pipeline_diagram.png showing the experiment pipeline."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

import config

BLUE_FILL, BLUE_EDGE = "#dceafb", "#3f7fc9"
GREEN_FILL, GREEN_EDGE = "#d7f2e6", "#22945f"
RED_FILL, RED_EDGE = "#fbdcdc", "#c94040"
NEUTRAL_FILL, NEUTRAL_EDGE = "#e9e6da", "#222222"
WHITE_FILL, WHITE_EDGE = "#ffffff", "#222222"
ARROW_COLOR = "#333333"

FONT_SIZE = 10.5
ARROW_KW = dict(arrowstyle="-|>", mutation_scale=16, linewidth=1.4, color=ARROW_COLOR)
BUS_KW = dict(linewidth=1.4, color=ARROW_COLOR, solid_capstyle="round")

fig, ax = plt.subplots(figsize=(14, 7.4))
ax.set_xlim(0, 17.2)
ax.set_ylim(-0.3, 8.9)
ax.set_aspect("equal")
ax.axis("off")

ROW_H = 1.4
ROW_Y = {0: 7.0, 1: 5.0, 2: 3.0, 3: 1.0}  # bottom edge of each row's box
ROW_MID = {r: y + ROW_H / 2 for r, y in ROW_Y.items()}
CENTER_Y = (ROW_MID[0] + ROW_MID[3]) / 2  # vertical center across all 4 rows


def box(x, y, w, h, text, fill, edge, fontsize=FONT_SIZE):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0,rounding_size=0.12",
            linewidth=1.6,
            facecolor=fill,
            edgecolor=edge,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)
    return dict(x=x, y=y, w=w, h=h, cy=y + h / 2)


def straight_arrow(src, dst):
    ax.add_patch(
        FancyArrowPatch(
            (src["x"] + src["w"], src["cy"]),
            (dst["x"], dst["cy"]),
            **ARROW_KW,
        )
    )


def fan_out(src, dsts, bus_x):
    """One box -> several boxes via a right-angle bus."""
    y0, y1 = dsts[-1]["cy"], dsts[0]["cy"]
    ax.add_line(Line2D([src["x"] + src["w"], bus_x], [src["cy"], src["cy"]], **BUS_KW))
    ax.add_line(Line2D([bus_x, bus_x], [y0, y1], **BUS_KW))
    for d in dsts:
        ax.add_patch(FancyArrowPatch((bus_x, d["cy"]), (d["x"], d["cy"]), **ARROW_KW))


def fan_in(srcs, dst, bus_x):
    """Several boxes -> one box via a right-angle bus."""
    y0, y1 = srcs[-1]["cy"], srcs[0]["cy"]
    for s in srcs:
        ax.add_line(Line2D([s["x"] + s["w"], bus_x], [s["cy"], s["cy"]], **BUS_KW))
    ax.add_line(Line2D([bus_x, bus_x], [y0, y1], **BUS_KW))
    ax.add_patch(FancyArrowPatch((bus_x, dst["cy"]), (dst["x"], dst["cy"]), **ARROW_KW))


# Column 1 & 2
inesco = box(0.4, CENTER_Y - 0.7, 2.6, 1.4, "INESCO audio\n2,399 clips\n4 speakers", WHITE_FILL, WHITE_EDGE)
preprocess = box(3.6, CENTER_Y - 0.7, 2.6, 1.4, "Preprocessing\n(mono, silence\ntrim)", WHITE_FILL, WHITE_EDGE)

# Column 3: feature extractors
feat_mfcc = box(6.9, ROW_Y[0], 3.2, ROW_H, "MFCC(40)+Δ+ΔΔ", BLUE_FILL, BLUE_EDGE)
feat_ege = box(6.9, ROW_Y[1], 3.2, ROW_H, "eGeMAPS (88-d)", BLUE_FILL, BLUE_EDGE)
feat_ssl = box(6.9, ROW_Y[2], 3.2, ROW_H, "wav2vec2 / HuBERT /\nemotion2vec (768-d)", GREEN_FILL, GREEN_EDGE)
feat_xlsr = box(6.9, ROW_Y[3], 3.2, ROW_H, "XLSR-ID (1024-d)\nIndonesian ASR FT", RED_FILL, RED_EDGE)

# Column 4: models
model_cnn = box(10.9, ROW_Y[0], 2.7, ROW_H, "End-to-end CNN\n(89.6K params)", BLUE_FILL, BLUE_EDGE)
model_svm1 = box(10.9, ROW_Y[1], 2.7, ROW_H, "Linear SVM", BLUE_FILL, BLUE_EDGE)
model_svm2 = box(10.9, ROW_Y[2], 2.7, ROW_H, "Linear SVM", GREEN_FILL, GREEN_EDGE)
model_svm3 = box(10.9, ROW_Y[3], 2.7, ROW_H, "Linear SVM", RED_FILL, RED_EDGE)

# Column 5
loso = box(14.4, CENTER_Y - 0.7, 2.4, 1.4, "LOSO evaluation\n(4 folds)\nAcc / Macro-F1 / UAR", NEUTRAL_FILL, NEUTRAL_EDGE)

# Straight arrows
straight_arrow(inesco, preprocess)
for f, m in [(feat_mfcc, model_cnn), (feat_ege, model_svm1), (feat_ssl, model_svm2), (feat_xlsr, model_svm3)]:
    straight_arrow(f, m)

# Fan-out / fan-in via right-angle bus, arrowheads only at the box entry
fan_out(preprocess, [feat_mfcc, feat_ege, feat_ssl, feat_xlsr], bus_x=6.55)
fan_in([model_cnn, model_svm1, model_svm2, model_svm3], loso, bus_x=14.15)

# Legend
legend_items = [
    ("Classical acoustic", BLUE_FILL, BLUE_EDGE),
    ("Self-supervised (generic)", GREEN_FILL, GREEN_EDGE),
    ("Self-supervised (in-lang. FT)", RED_FILL, RED_EDGE),
]
lx = 3.0
ly = 0.15
for label, fill, edge in legend_items:
    ax.add_patch(
        FancyBboxPatch((lx, ly), 0.6, 0.35, boxstyle="round,pad=0,rounding_size=0.05",
                        linewidth=1.4, facecolor=fill, edgecolor=edge)
    )
    ax.text(lx + 0.8, ly + 0.175, label, ha="left", va="center", fontsize=FONT_SIZE)
    lx += 0.9 + len(label) * 0.135

plt.tight_layout()
config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
dest = config.FIGURES_DIR / "pipeline_diagram.png"
plt.savefig(dest, dpi=210, bbox_inches="tight")
print(f"saved {dest}")
