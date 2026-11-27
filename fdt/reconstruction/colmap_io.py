"""Read a COLMAP model exported as text (cameras.txt, images.txt, points3D.txt).

images.txt stores two lines per registered photo:
    IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
    X Y POINT3D_ID  X Y POINT3D_ID ...      (2D features; POINT3D_ID -1 = not triangulated)
The camera centre in model coordinates is C = -R^T t, with R from the quaternion.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def quat_to_R(qw, qx, qy, qz) -> np.ndarray:
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def _lines(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        return [l.rstrip("\n") for l in fh if not l.startswith("#")]


def read_text_model(folder: Path) -> dict:
    cameras = {}
    for l in _lines(folder / "cameras.txt"):
        if not l.strip():
            continue
        p = l.split()
        cameras[int(p[0])] = dict(camera_id=int(p[0]), model=p[1], width=int(p[2]), height=int(p[3]),
                                  params=[float(v) for v in p[4:]])

    images = {}
    lines = _lines(folder / "images.txt")
    for k in range(0, len(lines) - 1, 2):
        p = lines[k].split()
        if len(p) < 10:
            continue
        qw, qx, qy, qz, tx, ty, tz = map(float, p[1:8])
        R, t = quat_to_R(qw, qx, qy, qz), np.array([tx, ty, tz])
        pts = lines[k + 1].split()
        n_obs = sum(1 for v in pts[2::3] if v != "-1")
        images[p[9]] = dict(image_id=int(p[0]), camera_id=int(p[8]), name=p[9],
                            qvec=[qw, qx, qy, qz], tvec=[tx, ty, tz],
                            center=(-R.T @ t).tolist(), n_features=len(pts) // 3, n_triangulated=n_obs)

    xyz, rgb, err, track = [], [], [], []
    for l in _lines(folder / "points3D.txt"):
        if not l.strip():
            continue
        p = l.split()
        xyz.append([float(v) for v in p[1:4]])
        rgb.append([int(v) for v in p[4:7]])
        err.append(float(p[7]))
        track.append((len(p) - 8) // 2)
    return dict(cameras=cameras, images=images,
                points_xyz=np.array(xyz).reshape(-1, 3), points_rgb=np.array(rgb, np.uint8).reshape(-1, 3),
                points_error=np.array(err), points_track=np.array(track))


def model_summary(m: dict) -> dict:
    err, track = m["points_error"], m["points_track"]
    return dict(
        n_registered=len(m["images"]),
        n_points=int(len(err)),
        mean_reproj_error_px=round(float(err.mean()), 4) if len(err) else None,
        median_reproj_error_px=round(float(np.median(err)), 4) if len(err) else None,
        mean_track_length=round(float(track.mean()), 3) if len(track) else None,
        mean_triangulated_per_image=round(float(np.mean([i["n_triangulated"] for i in m["images"].values()])), 1)
        if m["images"] else None,
    )
