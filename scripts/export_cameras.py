#!/usr/bin/env python
"""Export the registered cameras of a sparse model as small pyramids (PLY points),
so they can be viewed together with the sparse points in CloudCompare.

    python scripts/export_cameras.py --scene th_0082 --variant superpoint_relaxed

Writes outputs/<scene>/reconstruction/sparse_<variant>/cameras_model_0.ply
Each camera is drawn as a pyramid whose tip is the camera centre and whose base
shows the viewing direction. Colours: red = landscape group (cam0),
blue = portrait group (cam1). Also prints a table of camera positions.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fdt.reconstruction.colmap_io import quat_to_R, read_text_model  # noqa: E402

COLOURS = {0: (230, 40, 40), 1: (40, 90, 230)}


def pyramid_points(center, R, w, h, size, n=40):
    """Points along the 8 edges of a camera pyramid (tip at the centre)."""
    aspect = w / h
    corners_cam = np.array([[-aspect, -1, 2], [aspect, -1, 2], [aspect, 1, 2], [-aspect, 1, 2]]) * size / 2
    corners = (R.T @ corners_cam.T).T + center          # camera -> model coordinates
    edges = [(center, c) for c in corners] + [(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    t = np.linspace(0, 1, n)[:, None]
    return np.vstack([a + (b - a) * t for a, b in edges])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--variant", default="superpoint_relaxed")
    ap.add_argument("--model", default="0")
    a = ap.parse_args()

    work = ROOT / "outputs" / a.scene / "reconstruction" / f"sparse_{a.variant}"
    m = read_text_model(work / "models_txt" / a.model)
    pts = m["points_xyz"]
    extent = np.percentile(np.linalg.norm(pts - np.median(pts, 0), axis=1), 90) if len(pts) else 1.0
    size = 0.08 * extent                                  # pyramid size relative to the scene

    xyz, rgb = [], []
    print(f"{'photo':<34}{'group':>6}{'x':>9}{'y':>9}{'z':>9}{'points':>8}")
    for name, img in sorted(m["images"].items()):
        q, t = img["qvec"], np.array(img["tvec"])
        R = quat_to_R(*q)
        c = np.array(img["center"])
        cam = m["cameras"][img["camera_id"]]
        group = int(Path(name).parts[0][3:]) if name.startswith("cam") else 0
        p = pyramid_points(c, R, cam["width"], cam["height"], size)
        xyz.append(p)
        rgb.append(np.tile(COLOURS.get(group, (40, 160, 40)), (len(p), 1)))
        print(f"{Path(name).name:<34}{'cam' + str(group):>6}{c[0]:>9.2f}{c[1]:>9.2f}{c[2]:>9.2f}{img['n_triangulated']:>8}")

    xyz, rgb = np.vstack(xyz).astype(np.float32), np.vstack(rgb).astype(np.uint8)
    arr = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                    ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    arr["x"], arr["y"], arr["z"] = xyz.T
    arr["red"], arr["green"], arr["blue"] = rgb.T
    out = work / f"cameras_model_{a.model}.ply"
    with open(out, "wb") as fh:
        fh.write(("ply\nformat binary_little_endian 1.0\n"
                  f"element vertex {len(arr)}\n"
                  "property float x\nproperty float y\nproperty float z\n"
                  "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        fh.write(arr.tobytes())
    print(f"\n{len(m['images'])} cameras written to {out}")
    print(f"Open it in CloudCompare together with {work / f'sparse_model_{a.model}.ply'}")


if __name__ == "__main__":
    main()
