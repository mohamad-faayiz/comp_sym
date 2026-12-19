"""Visualise ShapeNetPart point clouds, coloured by part label.

Examples:
    python tools/visualize.py Chair                  # 4 random chairs -> PNG
    python tools/visualize.py Airplane -n 6 --show   # interactive window (drag to rotate)
    python tools/visualize.py Chair --rot so3        # random SO(3) rotation applied
    python tools/visualize.py --file data/.../02691156/<id>.txt
"""
import argparse
import glob
import os

import matplotlib
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "data",
                    "shapenetcore_partanno_segmentation_benchmark_v0_normal")


def load_categories():
    with open(os.path.join(ROOT, "synsetoffset2category.txt")) as f:
        return dict(line.split() for line in f)  # name -> folder id


def random_rotation(kind, rng):
    if kind == "z":  # rotation about the dataset's up axis (y in ShapeNet)
        t = rng.uniform(0, 2 * np.pi)
        c, s = np.cos(t), np.sin(t)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    if kind == "so3":  # uniform random rotation via QR of a Gaussian matrix
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q *= np.sign(np.diag(r))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        return q
    return np.eye(3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("category", nargs="?", default="Chair")
    p.add_argument("--file", help="plot one specific .txt file instead")
    p.add_argument("-n", type=int, default=4, help="number of shapes")
    p.add_argument("--rot", choices=["aligned", "z", "so3"], default="aligned")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--show", action="store_true", help="open an interactive window")
    p.add_argument("--out", default="tools/viz.png")
    a = p.parse_args()

    if not a.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(a.seed)
    if a.file:
        files = [a.file]
    else:
        cats = load_categories()
        files = sorted(glob.glob(os.path.join(ROOT, cats[a.category], "*.txt")))
        files = list(rng.choice(files, size=min(a.n, len(files)), replace=False))

    fig = plt.figure(figsize=(4 * len(files), 4.4))
    for i, f in enumerate(files):
        d = np.loadtxt(f)
        pts, labels = d[:, :3] @ random_rotation(a.rot, rng).T, d[:, 6].astype(int)
        ax = fig.add_subplot(1, len(files), i + 1, projection="3d")
        # ShapeNet's up axis is y; matplotlib's is z, so plot (x, z, y) to stand shapes upright
        ax.scatter(pts[:, 0], pts[:, 2], pts[:, 1], c=labels - labels.min(),
                   cmap="tab10", vmin=0, vmax=9, s=2)
        ax.set_box_aspect((1, 1, 1))
        lim = 0.55
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim, lim))
        ax.set_axis_off()
        ax.set_title(f"{os.path.basename(f)[:8]}  {len(pts)} pts\n"
                     f"parts: {sorted(set(labels.tolist()))}", fontsize=9)
    fig.suptitle(f"{a.category if not a.file else ''}  rotation={a.rot}")
    plt.tight_layout()

    if a.show:
        plt.show()
    else:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        plt.savefig(a.out, dpi=120)
        print("saved", a.out)


if __name__ == "__main__":
    main()
