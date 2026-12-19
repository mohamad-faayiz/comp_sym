"""Point-cloud figures for the slides (transparent PNGs)."""
import glob, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = "data/shapenetcore_partanno_segmentation_benchmark_v0_normal"
OUT = "results/figures"
PART_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647", "#f2a600"]
cats = dict(l.split() for l in open(f"{ROOT}/synsetoffset2category.txt"))

def rot_y(deg):
    t = np.radians(deg); c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def rot_so3(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q *= np.sign(np.diag(r)); q[:, 0] *= np.sign(np.linalg.det(q))
    return q

def draw(ax, pts, lab, size=5):
    lab = lab - lab.min()
    ax.scatter(pts[:, 0], pts[:, 2], pts[:, 1], c=[PART_COLORS[i] for i in lab], s=size, linewidths=0, depthshade=False)
    ax.set_box_aspect((1, 1, 1)); lim = 0.78
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim, lim)); ax.set_axis_off()
    ax.view_init(elev=18, azim=-60)

def load(path, n=2000, seed=0):
    d = np.loadtxt(path); idx = np.random.default_rng(seed).choice(len(d), min(n, len(d)), replace=False)
    p = d[idx, :3]; p = p - p.mean(0); p /= np.linalg.norm(p, axis=1).max() * 1.05
    return p, d[idx, 6].astype(int)

# 1) same chair: aligned / y-rotated / SO(3)
p, l = load(glob.glob(f"{ROOT}/03001627/4a9ed043*.txt")[0])
fig = plt.figure(figsize=(15, 5))
for i, R in enumerate([np.eye(3), rot_y(120), rot_so3(3)]):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d"); draw(ax, p @ R.T, l, 7)
fig.subplots_adjust(0, 0, 1, 1, 0, 0)
fig.savefig(f"{OUT}/chair_rotations.png", dpi=160, transparent=True); plt.close(fig)

# 2) one example per category
picks = ["Airplane", "Chair", "Lamp", "Motorbike", "Guitar", "Mug"]
fig = plt.figure(figsize=(15, 8.5))
for i, c in enumerate(picks):
    files = sorted(glob.glob(f"{ROOT}/{cats[c]}/*.txt"))
    # pick a shape that shows all of the category's parts
    for f in files[::7]:
        p, l = load(f)
        if len(set(l)) == len(set(np.loadtxt(files[0])[:, 6].astype(int))) or c in ("Lamp", "Motorbike"):
            if len(set(l)) >= 3 or c in ("Mug",): break
    ax = fig.add_subplot(2, 3, i + 1, projection="3d"); draw(ax, p, l, 5)
fig.subplots_adjust(0, 0, 1, 1, 0, 0)
fig.savefig(f"{OUT}/categories.png", dpi=160, transparent=True); plt.close(fig)
print("ok")
