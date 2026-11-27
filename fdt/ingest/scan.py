"""Laser-scan ingestion (ground truth for validation only).

1. Pick a valid scan file (colour preferred). A file that is all zeros or has no
   LAS signature is rejected with a clear message (this happened with the first
   th_0082 colour upload).
2. Pass 1 over the file, in chunks: height histogram -> floor and ceiling heights.
3. Pass 2: remove the ceiling and stray points below the floor, shift heights so
   the floor is z = 0, and thin the cloud on a 5 mm voxel grid.
4. Write the result as a binary PLY (opens in CloudCompare, Open3D, MeshLab).

The original .las file is never modified; it stays the reference for final results.
"""
from __future__ import annotations

from pathlib import Path

import laspy
import numpy as np

from ..utils import LOG, sha256_file


class ScanError(RuntimeError):
    pass


def check_las(path: Path) -> str | None:
    """Return None if the file looks like a real LAS file, else the reason it is not."""
    if not path.is_file():
        return "file not found"
    with open(path, "rb") as fh:
        head = fh.read(4)
        fh.seek(max(0, path.stat().st_size // 2))
        middle = fh.read(4096)
    if head != b"LASF":
        if head == b"\x00\x00\x00\x00" and not middle.strip(b"\x00"):
            return "file contains only zero bytes (incomplete download or cloud placeholder)"
        return f"not a LAS file (starts with {head!r}, expected b'LASF')"
    try:
        with laspy.open(path) as f:
            if f.header.point_count == 0:
                return "LAS header reports 0 points"
    except Exception as exc:                                  # corrupt header
        return f"unreadable LAS header: {exc}"
    return None


def choose_scan(scene) -> tuple[str, Path]:
    files = scene.scene_cfg.get("scan") or {}
    if not files:
        raise ScanError(f"No scan configured for {scene.scene_id}")
    problems = []
    for kind in scene.cfg["ingest"]["scan"]["prefer"]:
        if kind not in files:
            continue
        p = scene.data(files[kind])
        reason = check_las(p)
        if reason is None:
            return kind, p
        problems.append(f"{kind} ({p.name}): {reason}")
        LOG.warning("Skipping %s scan %s: %s", kind, p.name, reason)
    raise ScanError("No usable scan file. " + "; ".join(problems))


def _mode_height(hist, edges, lo, hi):
    """Height of the most populated histogram bin between lo and hi."""
    centers = (edges[:-1] + edges[1:]) / 2
    m = (centers >= lo) & (centers <= hi)
    if not m.any():
        raise ScanError("Could not find floor/ceiling: empty height window")
    return float(centers[m][np.argmax(hist[m])])


def _write_ply(path: Path, xyz: np.ndarray, intensity: np.ndarray | None, rgb: np.ndarray | None):
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    props = ["property float x", "property float y", "property float z"]
    if intensity is not None:
        fields.append(("intensity", "<u2")); props.append("property ushort intensity")
    if rgb is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
        props += ["property uchar red", "property uchar green", "property uchar blue"]
    arr = np.empty(len(xyz), dtype=fields)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if intensity is not None:
        arr["intensity"] = intensity
    if rgb is not None:
        arr["red"], arr["green"], arr["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(arr)}\n" + "\n".join(props) + "\nend_header\n")
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(arr.tobytes())


def ingest_scan(scene) -> dict:
    sc = scene.cfg["ingest"]["scan"]
    kind, path = choose_scan(scene)
    LOG.info("Scan: using %s file %s (%.0f MB)", kind, path.name, path.stat().st_size / 1e6)

    with laspy.open(path) as f:
        h = f.header
        dims = list(h.point_format.dimension_names)
        has_rgb = all(d in dims for d in ("red", "green", "blue"))
        mins, maxs, n_total = h.mins.astype(float), h.maxs.astype(float), int(h.point_count)

    # ---- pass 1: height histogram ------------------------------------------
    edges = np.arange(mins[2] - sc["histogram_bin"], maxs[2] + 2 * sc["histogram_bin"], sc["histogram_bin"])
    hist = np.zeros(len(edges) - 1, np.int64)
    with laspy.open(path) as f:
        for ch in f.chunk_iterator(sc["chunk_points"]):
            hist += np.histogram(np.asarray(ch.z), bins=edges)[0]
    cum = np.cumsum(hist) / hist.sum()
    z_lo = edges[np.searchsorted(cum, 1e-4)]          # ignore the 0.01 % lowest noise
    z_hi = edges[np.searchsorted(cum, 1 - 1e-4)]
    floor = _mode_height(hist, edges, z_lo, z_lo + sc["floor_search_below"])
    ceiling = _mode_height(hist, edges, z_hi - sc["floor_search_below"], z_hi)
    if ceiling - floor < 1.8:
        LOG.warning("Floor-to-ceiling height %.2f m is unusually low - check the scan", ceiling - floor)

    # ---- pass 2: crop, level, voxel-thin -----------------------------------
    v = sc["voxel_size"]
    z_min_keep, z_max_keep = floor - 0.05, ceiling - sc["ceiling_margin"]
    nx = int(np.ceil((maxs[0] - mins[0]) / v)) + 1
    ny = int(np.ceil((maxs[1] - mins[1]) / v)) + 1
    nz = int(np.ceil((z_max_keep - z_min_keep) / v)) + 1
    keys_all, xyz_all, int_all, rgb_all = [], [], [], []
    n_kept_before = 0
    with laspy.open(path) as f:
        for ch in f.chunk_iterator(sc["chunk_points"]):
            x, y, z = np.asarray(ch.x), np.asarray(ch.y), np.asarray(ch.z)
            m = (z >= z_min_keep) & (z <= z_max_keep)
            n_kept_before += int(m.sum())
            x, y, z = x[m], y[m], z[m]
            ix = ((x - mins[0]) / v).astype(np.int64)
            iy = ((y - mins[1]) / v).astype(np.int64)
            iz = ((z - z_min_keep) / v).astype(np.int64)
            key = (ix * ny + iy) * nz + iz
            key, first = np.unique(key, return_index=True)      # thin inside the chunk
            keys_all.append(key)
            xyz_all.append(np.column_stack([x[first], y[first], z[first] - floor]).astype(np.float32))
            int_all.append(np.asarray(ch.intensity)[m][first])
            if has_rgb:
                rgb = np.column_stack([np.asarray(ch[c])[m][first] for c in ("red", "green", "blue")])
                rgb_all.append(rgb)
    keys = np.concatenate(keys_all)
    keys, first = np.unique(keys, return_index=True)            # thin across chunks
    xyz = np.concatenate(xyz_all)[first]
    inten = np.concatenate(int_all)[first].astype(np.uint16)
    rgb = None
    if has_rgb:
        rgb16 = np.concatenate(rgb_all)[first]
        rgb = (rgb16 >> 8 if rgb16.max() > 255 else rgb16).astype(np.uint8)   # LAS stores 16-bit colour

    out_ply = scene.out("ingest", f"scan_{kind}_clean_{int(v * 1000)}mm.ply")
    _write_ply(out_ply, xyz, inten, rgb)
    info = dict(
        file=path.name, kind=kind, sha256=sha256_file(path),
        point_format=h.point_format.id, fields=dims, has_colour=has_rgb,
        n_points=n_total, units="metres (assumed; verify with a known distance)",
        frame="scanner-local: x, y horizontal; heights in the output are relative to the floor",
        bounds_min=mins.tolist(), bounds_max=maxs.tolist(),
        floor_z=floor, ceiling_z=ceiling, room_height_m=round(ceiling - floor, 3),
        scanner_xy_inside_bounds=bool(mins[0] <= 0 <= maxs[0] and mins[1] <= 0 <= maxs[1]),
        ceiling_share_pct=round(100 * (1 - n_kept_before / n_total), 1),
        clean_file=out_ply.name, clean_voxel_m=v, clean_n_points=int(len(xyz)),
    )
    LOG.info("Scan: %d points, floor %.3f, ceiling %.3f (room %.2f m), ceiling share %.1f %%",
             n_total, floor, ceiling, ceiling - floor, info["ceiling_share_pct"])
    LOG.info("Scan: cleaned cloud %d points -> %s", len(xyz), out_ply.name)
    return info
