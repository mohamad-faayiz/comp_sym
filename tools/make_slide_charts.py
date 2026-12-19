"""Slide versions of the result charts: large text, no title, slide-coloured background.

    python3 tools/make_slide_charts.py     # reads vnn/log/partseg/final, writes results/slides/
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LOG = os.path.join(ROOT, "vnn", "log", "partseg", "final")
OUT = os.path.join(ROOT, "results", "slides")
os.makedirs(OUT, exist_ok=True)

INK, BODY, GRID = "#14213D", "#3B4458", "#D5DBE5"
PAPER, PAPER2 = "#FBFBF8", "#EEF2F7"   # the two slide backgrounds
MODELS = {
    "PointNet":             ("pointnet_aligned", "#257de0", "o"),
    "PointNet + SO(3) aug": ("pointnet_so3", "#f47230", "s"),
    "VN-PointNet":          ("vn_pointnet_aligned", "#00b894", "D"),
}
ROTS = [("aligned", "Aligned"), ("y", "Vertical axis (y)"), ("so3", "Any rotation, SO(3)")]
plt.rcParams.update({"font.size": 14.5, "font.family": "DejaVu Sans", "axes.edgecolor": "#9AA5B8",
                     "axes.labelcolor": BODY, "xtick.color": BODY, "ytick.color": BODY, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def miou(model, rot, frac="1.0"):
    with open(os.path.join(LOG, f"{MODELS[model][0]}_f{frac}", f"eval_{rot}.json")) as f:
        return 100 * json.load(f)["instance_miou"]


def bars(models, fname, bg):
    fig, ax = plt.subplots(figsize=(8, 4.6), facecolor=bg)   # shown at 1000 x 575 px
    ax.set_facecolor(bg)
    w = 0.84 / len(models)
    for i, m in enumerate(models):
        for j, (rot, _) in enumerate(ROTS):
            x, y = j + (i - (len(models) - 1) / 2) * w, miou(m, rot)
            ax.bar(x, y, width=w - 0.03, color=MODELS[m][1], label=m if j == 0 else None, zorder=2)
            ax.text(x, y + 1.5, f"{y:.1f}", ha="center", va="bottom", zorder=3,
                    bbox=dict(facecolor=bg, edgecolor="none", pad=0.5))
    ax.set_xticks(range(3), [l for _, l in ROTS])
    ax.set_ylim(0, 92)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("Instance mIoU (%)")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.tick_params(length=0)
    fig.legend(frameon=False, loc="upper center", ncol=len(models), columnspacing=1.4, handlelength=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(os.path.join(OUT, fname), dpi=250, facecolor=bg)


def lines(fname, bg):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, facecolor=bg)   # 1200 x 528 px
    fracs = ["0.1", "0.25", "0.5", "1.0"]
    for ax, rot, title in zip(axes, ["aligned", "so3"], ["Tested on aligned shapes", "Tested on SO(3)-rotated shapes"]):
        ax.set_facecolor(bg)
        for m in ["PointNet", "VN-PointNet"]:
            ys = [miou(m, rot, f) for f in fracs]
            _, c, mk = MODELS[m]
            ax.plot(range(4), ys, color=c, marker=mk, lw=2.5, ms=10, markeredgecolor=bg, markeredgewidth=1.5,
                    label=m if rot == "aligned" else None, zorder=3)
            below = m == "VN-PointNet" and rot == "aligned"
            for k in (0, 3):
                ax.annotate(f"{ys[k]:.1f}", (k, ys[k]), xytext=(0, -11 if below else 10), textcoords="offset points",
                            ha="center", va="top" if below else "bottom")
        ax.set_xticks(range(4), ["10%", "25%", "50%", "100%"])
        ax.set_xlim(-0.35, 3.35)
        ax.set_ylim(20, 92)
        ax.set_yticks([20, 40, 60, 80])
        ax.set_xlabel("Training data used")
        ax.set_title(title, loc="left", fontsize=14.5, color=INK)
        ax.yaxis.grid(True, color=GRID, zorder=0)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Instance mIoU (%)")
    fig.legend(frameon=False, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2)
    fig.savefig(os.path.join(OUT, fname), dpi=240, facecolor=bg)


bars(["PointNet", "VN-PointNet"], "exp1.png", PAPER)
bars(list(MODELS), "exp3.png", PAPER2)
lines("exp2.png", PAPER)
print("wrote", os.path.normpath(OUT))
