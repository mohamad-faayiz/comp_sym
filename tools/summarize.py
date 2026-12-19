"""Collect experiment results into tables + charts for the report / slides.

Run any time (missing runs are skipped):
    python3 tools/summarize.py            # reads vnn/log/partseg/final, writes results/
"""
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TAG = sys.argv[1] if len(sys.argv) > 1 else "final"
LOG = os.path.join(ROOT, "vnn", "log", "partseg", TAG)
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)

# fixed colour per entity (default categorical slots 1-3), plus marker/linestyle as secondary encoding
STYLE = {
    "PointNet":             dict(color="#257de0", marker="o", ls="-"),
    "PointNet + SO(3) aug": dict(color="#f47230", marker="s", ls="--"),
    "VN-PointNet":          dict(color="#00b894", marker="D", ls="-"),
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ROTS = ["aligned", "y", "so3"]
ROT_LABEL = {"aligned": "Aligned", "y": "Y-rotated\n(vertical axis)", "so3": "SO(3)-rotated"}
plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})


def name(model, train_rot):
    if model.startswith("vn_"):
        return "VN-PointNet"
    return "PointNet + SO(3) aug" if train_rot == "so3" else "PointNet"


# ---------------- load ----------------
runs = {}  # (name, frac) -> {test_rot: result}
for d in sorted(glob.glob(os.path.join(LOG, "*_f*"))):
    m = re.match(r"(vn_pointnet|pointnet)_(aligned|so3|y|z)_f([\d.]+)$", os.path.basename(d))
    if not m:
        continue
    key = (name(m.group(1), m.group(2)), float(m.group(3)))
    for f in glob.glob(os.path.join(d, "eval_*.json")):
        r = json.load(open(f))
        runs.setdefault(key, {})[r["test_rot"]] = r

times = {}
tf = os.path.join(LOG, "train_times.tsv")
if os.path.exists(tf):
    for line in open(tf):
        d, model, rot, frac, sec = line.split("\t")
        times[(name(model, rot), float(frac))] = int(sec)


def miou(n, frac, rot, kind="instance_miou"):
    r = runs.get((n, frac), {}).get(rot)
    return None if r is None else 100 * r[kind]


fmt = lambda v: "–" if v is None else f"{v:.1f}"
md = [f"# Results ({TAG})\n", "Instance mIoU (%) on the ShapeNetPart test set; class mIoU in brackets.\n"]

# ---------------- Exp 1 + 3: rotation robustness ----------------
md.append("## Exp 1 & 3: rotational robustness (100% training data)\n")
md.append("| Model (training) | " + " | ".join(ROT_LABEL[r].replace("\n", " ") for r in ROTS) + " | Drop aligned→SO(3) |")
md.append("|---|" + "---|" * (len(ROTS) + 1))
for n in STYLE:
    vals = [miou(n, 1.0, r) for r in ROTS]
    cls = [miou(n, 1.0, r, "class_miou") for r in ROTS]
    drop = None if None in (vals[0], vals[2]) else vals[0] - vals[2]
    cells = [f"{fmt(v)} ({fmt(c)})" for v, c in zip(vals, cls)]
    md.append(f"| {n} | " + " | ".join(cells) + f" | {fmt(drop)} |")


def bar_chart(models, fname, title):
    present = [n for n in models if (n, 1.0) in runs]
    if not present:
        return
    fig, ax = plt.subplots(figsize=(8, 4.6))
    w = 0.8 / len(present)
    for i, n in enumerate(present):
        xs = [j + (i - (len(present) - 1) / 2) * w for j in range(len(ROTS))]
        ys = [miou(n, 1.0, r) or 0 for r in ROTS]
        ax.bar(xs, ys, width=w - 0.03, color=STYLE[n]["color"], label=n, zorder=2)
        for x, y in zip(xs, ys):
            if y:
                ax.text(x, y + 1, f"{y:.1f}", ha="center", va="bottom", fontsize=10, color=TEXT)
    ax.set_xticks(range(len(ROTS)), [ROT_LABEL[r] for r in ROTS])
    ax.set_ylabel("Instance mIoU (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_title(title, loc="left", color=TEXT, fontsize=13)
    ax.legend(frameon=False, loc="upper right", ncol=len(present), bbox_to_anchor=(1, 1.02))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=200)
    plt.close(fig)


bar_chart(["PointNet", "VN-PointNet"], "exp1_rotation_robustness.png",
          "Exp 1: trained on aligned shapes, tested under rotation")
bar_chart(list(STYLE), "exp3_rotation_augmentation.png",
          "Exp 3: rotation augmentation vs. built-in equivariance")

# ---------------- Exp 2: data efficiency ----------------
FRACS = [0.1, 0.25, 0.5, 1.0]
md.append("\n## Exp 2: training-data efficiency (trained on aligned shapes)\n")
md.append("| Model | Test | " + " | ".join(f"{int(f*100)}%" for f in FRACS) + " |")
md.append("|---|---|" + "---|" * len(FRACS))
for n in ["PointNet", "VN-PointNet"]:
    for r in ["aligned", "so3"]:
        md.append(f"| {n} | {r} | " + " | ".join(fmt(miou(n, f, r)) for f in FRACS) + " |")

if any((n, f) in runs for n in ["PointNet", "VN-PointNet"] for f in FRACS):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, r in zip(axes, ["aligned", "so3"]):
        for n in ["PointNet", "VN-PointNet"]:
            pts = [(f * 100, miou(n, f, r)) for f in FRACS if miou(n, f, r) is not None]
            if not pts:
                continue
            xs, ys = zip(*pts)
            st = STYLE[n]
            ax.plot(xs, ys, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2, ms=8, label=n,
                    markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            ax.annotate(n, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=10, color=TEXT)
        ax.set_xscale("log")
        ax.set_xticks([10, 25, 50, 100], ["10%", "25%", "50%", "100%"])
        ax.minorticks_off()
        ax.set_xlim(8, 190)
        ax.set_xlabel("Training data used")
        ax.set_title(f"Tested on {'aligned' if r == 'aligned' else 'SO(3)-rotated'} shapes",
                     loc="left", color=TEXT, fontsize=12)
        ax.yaxis.grid(True, color=GRID, zorder=0)
    axes[0].set_ylabel("Instance mIoU (%)")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Exp 2: training-data efficiency", x=0.01, ha="left", color=TEXT, fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp2_data_efficiency.png"), dpi=200)
    plt.close(fig)

# ---------------- compute cost ----------------
md.append("\n## Compute cost\n")
md.append("| Model | Parameters | Train time, 100% data (min) | Test time, 2874 shapes (s) |")
md.append("|---|---|---|---|")
for n in STYLE:
    r = runs.get((n, 1.0), {}).get("aligned")
    if r:
        t = times.get((n, 1.0))
        md.append(f"| {n} | {r['n_params']/1e6:.2f} M | {fmt(t/60 if t else None)} | {r['eval_seconds']:.1f} |")
md.append("\nTrain times were measured with the two queues sharing one RTX 4090, so they include "
          "contention; isolated benchmark at 1024 points, batch 16: VN-PointNet 127 ms/iter, PointNet 12 ms/iter.")

# ---------------- per-category (100% data, SO(3) test) ----------------
cats = None
rows = []
for n in STYLE:
    for r in ["aligned", "so3"]:
        res = runs.get((n, 1.0), {}).get(r)
        if res:
            cats = cats or sorted(res["per_category_miou"])
            rows.append(f"| {n} | {r} | " + " | ".join(f"{100*res['per_category_miou'][c]:.1f}" for c in cats) + " |")
if cats:
    md.append("\n## Per-category instance mIoU (100% data)\n")
    md.append("| Model | Test | " + " | ".join(cats) + " |")
    md.append("|---|---|" + "---|" * len(cats))
    md += rows

# ---------------- training curves ----------------
curves = {}
for f in glob.glob(os.path.join(LOG, "*_f1.0.train.out")):
    m = re.match(r"(vn_pointnet|pointnet)_(aligned|so3)_f1\.0\.train\.out", os.path.basename(f))
    if m:
        pts = [(int(e), 100 * float(v)) for e, v in
               re.findall(r"Epoch (\d+) test Accuracy: [\d.]+\s+Class avg mIOU: [\d.]+\s+Inctance avg mIOU: ([\d.]+)",
                          open(f).read())]
        if pts:
            curves[name(m.group(1), m.group(2))] = pts
if curves:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for n in STYLE:
        if n in curves:
            xs, ys = zip(*curves[n])
            st = STYLE[n]
            ax.plot(xs, ys, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2, ms=7, label=n,
                    markeredgecolor="white", markeredgewidth=1.2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test instance mIoU (%)")
    ax.yaxis.grid(True, color=GRID)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Training progress (test rotation = training rotation)", loc="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "training_curves.png"), dpi=200)
    plt.close(fig)

open(os.path.join(OUT, "results.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
print("\nwrote", OUT)
