"""Vector (PDF) figures for the LaTeX report, read from the final eval JSONs.

    python3 tools/make_report_figures.py     # writes report/figures/*.pdf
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

INK, QUIET, GRID, AXIS = "#1f2430", "#5f6878", "#e3e6eb", "#9aa5b8"
GREY, BLUE = "#9a9a8e", "#2f74d0"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK, "xtick.color": QUIET, "ytick.color": QUIET,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
RUN = {"pn": "pointnet_aligned", "aug": "pointnet_so3", "vn": "vn_pointnet_aligned"}
STYLE = {"pn": ("PointNet", GREY, 1.0), "aug": ("PointNet + SO(3) aug.", GREY, 0.4), "vn": ("VN-PointNet", BLUE, 1.0)}


def ev(m, rot, frac="1.0"):
    with open(os.path.join(LOG, f"{RUN[m]}_f{frac}", f"eval_{rot}.json")) as f:
        return json.load(f)


def miou(m, rot, frac="1.0"):
    return 100 * ev(m, rot, frac)["instance_miou"]


# 1. rotation robustness (Exp 1 + 3)
rots = [("aligned", "Aligned"), ("y", "Vertical axis (y)"), ("so3", "Any rotation, SO(3)")]
fig, ax = plt.subplots(figsize=(6.3, 2.9))
w = 0.26
for i, m in enumerate(["pn", "aug", "vn"]):
    name, c, a = STYLE[m]
    for j, (rot, _) in enumerate(rots):
        v = miou(m, rot)
        x = j + (i - 1) * w
        ax.bar(x, v, w - 0.03, color=c, alpha=a, label=name if j == 0 else None, zorder=2)
        ax.text(x, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8,
                color=INK, fontweight="bold" if m == "vn" else "normal")
ax.set_xticks(range(3), [l for _, l in rots])
ax.set_ylim(0, 100)
ax.set_ylabel("Instance mIoU (%)")
ax.set_xlabel("Rotation applied to the test shapes", color=QUIET)
ax.yaxis.grid(True, color=GRID, zorder=0)
ax.tick_params(length=0)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
fig.tight_layout()
fig.savefig(os.path.join(OUT, "rotation_robustness.pdf"))
plt.close(fig)

# 2. data efficiency (Exp 2)
fracs = ["0.1", "0.25", "0.5", "1.0"]
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6), sharey=True)
for ax, rot, title in zip(axes, ["aligned", "so3"], ["Tested on aligned shapes", "Tested on SO(3)-rotated shapes"]):
    for m in ["pn", "vn"]:
        name, c, _ = STYLE[m]
        ys = [miou(m, rot, f) for f in fracs]
        ax.plot(range(4), ys, color=c, marker="o", lw=2, ms=5, label=name, zorder=3)
        below = m == "vn" and rot == "aligned"
        for k in (0, 3):
            ax.annotate(f"{ys[k]:.1f}", (k, ys[k]), xytext=(0, -9 if below else 6), textcoords="offset points",
                        ha="center", va="top" if below else "bottom", fontsize=8, color=INK)
    ax.set_xticks(range(4), ["10%", "25%", "50%", "100%"])
    ax.set_xlim(-0.4, 3.4)
    ax.set_ylim(20, 90)
    ax.set_title(title, loc="left", fontsize=9, color=INK)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.tick_params(length=0)
    ax.set_xlabel("Share of training shapes", color=QUIET)
axes[0].set_ylabel("Instance mIoU (%)")
axes[0].legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "data_efficiency.pdf"))
plt.close(fig)

# 3. per category
pc = {m: ev(m, "aligned" if m == "pn" else "so3")["per_category_miou"] for m in RUN}
cats = sorted(pc["pn"], key=lambda c: pc["vn"][c] - pc["pn"][c], reverse=True)
fig, ax = plt.subplots(figsize=(6.3, 4.5))
for i, c in enumerate(cats):
    pn, aug, vn = (100 * pc[m][c] for m in ["pn", "aug", "vn"])
    ax.plot([pn, vn], [i, i], color=BLUE, alpha=0.3, lw=3, zorder=1)
    ax.scatter(aug, i, s=28, color=GREY, alpha=0.45, zorder=2, label="PointNet + SO(3) aug., rotated test" if i == 0 else None)
    ax.scatter(pn, i, s=28, facecolor="white", edgecolor=GREY, linewidth=1.5, zorder=3, label="PointNet, aligned test" if i == 0 else None)
    ax.scatter(vn, i, s=28, color=BLUE, zorder=4, label="VN-PointNet, any pose" if i == 0 else None)
    d = vn - pn
    ax.text(103, i, f"{d:+.1f}".replace("-", "\u2212"), va="center", ha="left", fontsize=8,
            color=INK if d < -12 else QUIET, fontweight="bold" if d < -12 else "normal")
ax.text(103, len(cats) - 0.1, "VN \u2212 PN", va="bottom", fontsize=8, color=QUIET, fontweight="bold")
ax.set_yticks(range(len(cats)), cats)
ax.set_xlim(30, 100)
ax.set_ylim(-0.7, len(cats) - 0.3)
ax.set_xlabel("Instance mIoU (%)")
ax.xaxis.grid(True, color=GRID, zorder=0)
ax.tick_params(length=0)
ax.spines["left"].set_visible(False)
h, l = ax.get_legend_handles_labels()
order = [l.index(x) for x in ["PointNet, aligned test", "PointNet + SO(3) aug., rotated test", "VN-PointNet, any pose"]]
ax.legend([h[k] for k in order], [l[k] for k in order], frameon=False, ncol=3, loc="upper center",
          bbox_to_anchor=(0.5, -0.12), fontsize=8, handletextpad=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "per_category.pdf"))
plt.close(fig)
print("wrote", os.path.normpath(OUT))
