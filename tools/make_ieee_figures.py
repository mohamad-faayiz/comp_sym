"""Column-width (3.4 in) PDF figures for the IEEE two-column report, 8 pt Times-style labels.

    python3 tools/make_ieee_figures.py     # writes report/figures/ieee_*.pdf
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LOG = os.path.join(ROOT, "vnn", "log", "partseg", "final")
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)

INK, GRID, AXIS = "#111111", "#dddddd", "#777777"
GREY, BLUE = "#8c8c84", "#2f74d0"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "font.serif": ["STIXGeneral"],
                     "mathtext.fontset": "stix", "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
RUN = {"pn": "pointnet_aligned", "aug": "pointnet_so3", "vn": "vn_pointnet_aligned"}


def ev(m, rot, frac="1.0"):
    with open(os.path.join(LOG, f"{RUN[m]}_f{frac}", f"eval_{rot}.json")) as f:
        return json.load(f)


def miou(m, rot, frac="1.0"):
    return 100 * ev(m, rot, frac)["instance_miou"]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


# hatching keeps the bars distinguishable in black-and-white print
BARS = [("pn", "PointNet", GREY, ""), ("aug", "PointNet + SO(3) aug.", "#d9d9d4", "////"), ("vn", "VN-PointNet", BLUE, "")]
rots = [("aligned", "Aligned"), ("y", "Vertical axis"), ("so3", "SO(3)")]
fig, ax = plt.subplots(figsize=(3.4, 2.25), layout="constrained")
w = 0.29
for i, (m, name, c, h) in enumerate(BARS):
    for j, (rot, _) in enumerate(rots):
        v = miou(m, rot)
        x = j + (i - 1) * w
        ax.bar(x, v, w - 0.03, color=c, hatch=h, edgecolor="#9a9a92" if h else c, linewidth=0, label=name if j == 0 else None, zorder=2)
        ax.text(x, v + 1.5, f"{v:.1f}", ha="center", va="bottom", zorder=3,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.3))
ax.set_xticks(range(3), [l for _, l in rots])
ax.set_ylim(0, 95)
ax.set_yticks([0, 20, 40, 60, 80])
ax.set_ylabel("Instance mIoU (%)")
ax.set_xlabel("Rotation applied to the test shapes")
ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
ax.tick_params(length=0)
fig.legend(frameon=False, ncol=3, loc="outside upper center", columnspacing=1.0, handlelength=1.2, handletextpad=0.4)
save(fig, "ieee_rotation_robustness.pdf")

fracs = ["0.1", "0.25", "0.5", "1.0"]
fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.15), sharey=True, layout="constrained")
for ax, rot, title in zip(axes, ["aligned", "so3"], ["Aligned test shapes", "SO(3)-rotated test shapes"]):
    for m, name, c, mk in [("pn", "PointNet", GREY, "o"), ("vn", "VN-PointNet", BLUE, "D")]:
        ys = [miou(m, rot, f) for f in fracs]
        ax.plot(range(4), ys, color=c, marker=mk, lw=1.4, ms=4, label=name if rot == "aligned" else None, zorder=3)
        below = m == "vn" and rot == "aligned"
        for k in (0, 3):
            ax.annotate(f"{ys[k]:.1f}", (k, ys[k]), xytext=(0, -5 if below else 4), textcoords="offset points",
                        ha="center", va="top" if below else "bottom")
    ax.set_xticks(range(4), ["10", "25", "50", "100"])
    ax.set_xlim(-0.45, 3.45)
    ax.set_ylim(20, 92)
    ax.set_yticks([20, 40, 60, 80])
    ax.set_title(title)
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.tick_params(length=0)
axes[0].set_ylabel("Instance mIoU (%)")
fig.supxlabel("Training data used (%)", fontsize=8)
fig.legend(frameon=False, ncol=2, loc="outside upper center", handlelength=1.8)
save(fig, "ieee_data_efficiency.pdf")

pc = {m: ev(m, "aligned" if m == "pn" else "so3")["per_category_miou"] for m in RUN}
cats = sorted(pc["pn"], key=lambda c: pc["vn"][c] - pc["pn"][c], reverse=True)
fig, ax = plt.subplots(figsize=(3.4, 3.6), layout="constrained")
for i, c in enumerate(cats):
    pn, aug, vn = (100 * pc[m][c] for m in ["pn", "aug", "vn"])
    first = i == 0
    ax.plot([pn, vn], [i, i], color=BLUE, alpha=0.35, lw=2, zorder=1)
    ax.scatter(pn, i, s=18, marker="o", facecolor="white", edgecolor="#55554e", linewidth=1, zorder=3, label="PointNet, aligned" if first else None)
    ax.scatter(aug, i, s=18, marker="x", color=GREY, linewidth=1.1, zorder=2, label="PointNet + aug., SO(3)" if first else None)
    ax.scatter(vn, i, s=16, marker="D", color=BLUE, zorder=4, label="VN-PointNet, SO(3)" if first else None)
    ax.text(1.02, i, f"{vn - pn:+.1f}".replace("-", "\u2212"), transform=ax.get_yaxis_transform(), va="center", ha="left")
ax.text(1.02, len(cats) - 0.25, "Diff.", transform=ax.get_yaxis_transform(), va="bottom", ha="left", fontstyle="italic")
ax.set_yticks(range(len(cats)), cats)
ax.set_xlim(30, 100)
ax.set_ylim(-0.6, len(cats) - 0.4)
ax.set_xlabel("Instance mIoU (%)")
ax.xaxis.grid(True, color=GRID, lw=0.5, zorder=0)
ax.tick_params(length=0)
ax.spines["left"].set_visible(False)
fig.legend(frameon=False, ncol=2, loc="outside upper center", handletextpad=0.2, columnspacing=1.5)
save(fig, "ieee_per_category.pdf")
print("wrote", os.path.normpath(OUT))
