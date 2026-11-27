"""
Figure: camera positions of the training scene without and with marker masking.

Reads two COLMAP models (text format) and their databases, and draws a top view of the
registered cameras. The 11 close-up photographs are coloured by the area of the scene they
show; red lines are cross-place links (close-ups of DIFFERENT areas with >= 15 verified matches).

Usage (from the project root, in the .venv):
    python make_camera_figure.py
Outputs: figures/camera_positions.pdf (for LaTeX) and figures/camera_positions.png
"""
import re
import sqlite3
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("outputs/th_0082/reconstruction")
VARIANTS = [  # (folder, panel title)
    ("sparse_superpoint_relaxed", "(a) Learned matching, no masking"),
    ("sparse_superpoint_masked", "(b) Learned matching with marker masking"),
]
# close-ups of th_0082 and the area of the scene they show (timestamp in the file name)
AREA = {"110434": "table", "110438": "table", "110446": "table", "110449": "table",
        "110500": "floor, bowl fragments", "110504": "floor, bowl fragments",
        "110509": "floor, bowl fragments", "110554": "floor near rug",
        "110600": "shelf", "110606": "shelf", "110611": "shelf"}
COLOURS = {"table": "#1f77b4", "floor, bowl fragments": "#ff7f0e",
           "floor near rug": "#2ca02c", "shelf": "#9467bd"}
MIN_MATCHES = 15


def stamp(name):
    m = re.search(r"(\d{6})\.(?:jpg|jpeg|png)$", name, re.I)
    return m.group(1) if m else name


def quat_to_R(qw, qx, qy, qz):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def find_images_txt(folder):
    for cand in [folder / "models_txt" / "0" / "images.txt", folder / "0" / "images.txt",
                 folder / "images.txt"]:
        if cand.is_file():
            return cand
    hits = sorted(folder.rglob("images.txt"))
    if not hits:
        raise FileNotFoundError(
            f"No images.txt under {folder}. Convert the binary model first, e.g.\n"
            f"  colmap model_converter --input_path {folder}/sparse/0 "
            f"--output_path {folder}/models_txt/0 --output_type TXT")
    return hits[0]


def read_cameras(images_txt):
    """name -> (centre, up, forward) in the model frame."""
    cams = {}
    for l in images_txt.read_text().splitlines():
        p = l.split()
        # image records: ID QW QX QY QZ TX TY TZ CAMERA_ID NAME (the following points line,
        # which may be empty, consists only of numbers)
        if l.startswith("#") or len(p) < 10 or not re.search(r"\.(jpe?g|png|tif+)$", p[9], re.I):
            continue
        qw, qx, qy, qz, tx, ty, tz = map(float, p[1:8])
        R = quat_to_R(qw, qx, qy, qz)
        t = np.array([tx, ty, tz])
        cams[p[9]] = (-R.T @ t, R.T @ np.array([0, -1.0, 0]), R.T @ np.array([0, 0, 1.0]))
    return cams


def top_view(cams):
    """Project camera centres onto the plane perpendicular to the mean 'up' of the cameras."""
    up = np.mean([u for _, u, _ in cams.values()], 0)
    up /= np.linalg.norm(up)
    a = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(up, a); e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    C = np.array([c for c, _, _ in cams.values()])
    c0 = C.mean(0)
    xy = {n: np.array([(c - c0) @ e1, (c - c0) @ e2]) for n, (c, _, _) in cams.items()}
    fw = {n: np.array([f @ e1, f @ e2]) for n, (_, _, f) in cams.items()}
    spread = np.median([np.linalg.norm(v) for v in xy.values()]) or 1.0
    return {n: v / spread for n, v in xy.items()}, fw


def cross_place_links(db_path, registered):
    """Pairs of close-ups of different areas with >= MIN_MATCHES verified matches."""
    if not db_path.is_file():
        return [], 0
    db = sqlite3.connect(str(db_path))
    ids = {i: n for i, n in db.execute("select image_id, name from images")}
    links, n_cross = [], 0
    for pid, rows in db.execute("select pair_id, rows from two_view_geometries where rows >= ?",
                                (MIN_MATCHES,)):
        b = pid % 2147483647
        a = (pid - b) // 2147483647
        A, B = ids.get(a), ids.get(b)
        if not A or not B:
            continue
        sa, sb = stamp(A), stamp(B)
        if sa in AREA and sb in AREA and AREA[sa] != AREA[sb]:
            n_cross += 1
            if A in registered and B in registered:
                links.append((A, B))
    return links, n_cross


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, (folder, title) in zip(axes, VARIANTS):
        d = ROOT / folder
        cams = read_cameras(find_images_txt(d))
        xy, fw = top_view(cams)
        links, n_cross = cross_place_links(d / "database.db", set(cams))
        for A, B in links:
            ax.plot(*zip(xy[A], xy[B]), color="#d62728", lw=0.8, alpha=0.6, zorder=1)
        for n, p in xy.items():
            s = stamp(n)
            col = COLOURS.get(AREA.get(s), "0.55")
            size = 70 if s in AREA else 35
            ax.scatter(*p, s=size, color=col, edgecolor="k", lw=0.4, zorder=3,
                       marker="o" if s in AREA else "^")
            f = fw[n]
            if np.linalg.norm(f) > 1e-6:
                f = 0.18 * f / np.linalg.norm(f)
                ax.annotate("", xy=p + f, xytext=p, zorder=2,
                            arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
        n_close = sum(stamp(n) in AREA for n in cams)
        ax.set_title(f"{title}\n{len(cams)}/24 photographs registered, {n_close} close-ups; "
                     f"cross-place links: {n_cross}", fontsize=9)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("0.7")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markeredgecolor="k", label=a)
               for a, c in COLOURS.items()]
    handles += [plt.Line2D([], [], marker="^", ls="", color="0.55", markeredgecolor="k",
                           label="overview / mid-range"),
                plt.Line2D([], [], color="#d62728", label="cross-place link")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = Path("figures"); out.mkdir(exist_ok=True)
    fig.savefig(out / "camera_positions.pdf")
    fig.savefig(out / "camera_positions.png", dpi=300)
    print("Saved figures/camera_positions.pdf and .png")


if __name__ == "__main__":
    main()