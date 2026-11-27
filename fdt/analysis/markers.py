"""Module B, part 1: find the yellow evidence markers in each photo.

The markers are bright yellow plastic tents with black digits and a printed
centimetre ruler. Bright saturated yellow is rare elsewhere in a room, so a colour
threshold finds them reliably:

  1. convert the photo to HSV (hue / saturation / value)
  2. keep pixels with yellow hue, high saturation and high brightness
  3. clean the mask (morphological closing) and split it into connected regions
  4. drop regions that are too small, too thin or not compact enough
  5. take each region's convex hull: this also covers the black digits and the
     ruler printed on the marker (they are holes in the yellow mask)

Uses today:   marker-aware matching (keypoints on markers are ignored, because all
              markers look alike and cause false matches between different photos)
Uses later:   reading marker numbers, metric scale from the ruler, 3D evidence pins

This is a colour heuristic, not a trained detector. Its limits (yellow non-marker
objects such as a yellow card or trolley, markers in deep shadow) are reported in
the overlays so they can be checked by eye.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..utils import LOG, load_json, save_json


def yellow_mask(bgr: np.ndarray, mc: dict) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lo = np.array([mc["hue_min"], mc["sat_min"], mc["val_min"]], np.uint8)
    hi = np.array([mc["hue_max"], 255, 255], np.uint8)
    m = cv2.inRange(hsv, lo, hi)
    k = max(3, int(round(min(bgr.shape[:2]) * mc["close_frac"])) | 1)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def detect_markers(bgr: np.ndarray, mc: dict) -> list[dict]:
    """Return marker candidates in pixel coordinates of the given image."""
    h, w = bgr.shape[:2]
    mask = yellow_mask(bgr, mc)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    markers = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < mc["min_area_frac"] * h * w:
            continue
        pts = np.column_stack(np.nonzero(labels[y:y + bh, x:x + bw] == i)[::-1]) + [x, y]
        hull = cv2.convexHull(pts.astype(np.int32))
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area else 0
        aspect = max(bw, bh) / max(1, min(bw, bh))
        if solidity < mc["min_solidity"] or aspect > mc["max_aspect"]:
            continue
        markers.append(dict(bbox=[int(x), int(y), int(bw), int(bh)], area_px=int(area),
                            area_frac=round(area / (h * w), 5), solidity=round(solidity, 3),
                            hull=hull.reshape(-1, 2).tolist(),
                            center=[float(x + bw / 2), float(y + bh / 2)]))
    return markers


def marker_mask(shape: tuple[int, int], markers: list[dict], dilate_frac: float) -> np.ndarray:
    """Binary mask (255 = marker) of the marker hulls, enlarged by dilate_frac of the marker size."""
    m = np.zeros(shape, np.uint8)
    for mk in markers:
        _, _, bw, bh = mk["bbox"]
        k = max(3, int(round(max(bw, bh) * dilate_frac)) | 1)
        # dilate each marker separately so the margin scales with its size
        single = np.zeros(shape, np.uint8)
        cv2.fillPoly(single, [np.array(mk["hull"], np.int32)], 255)
        m |= cv2.dilate(single, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return m


def _read(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)   # works with any path
    if img is None:
        raise IOError(f"Cannot read {path}")
    return img


def run_markers(scene) -> dict:
    mc = scene.cfg["analysis"]["markers"]
    ingest = load_json(scene.out("ingest", "scene.json"))
    out_dir = scene.out_dir / "analysis"
    ov_dir = out_dir / "marker_overlays"
    ov_dir.mkdir(parents=True, exist_ok=True)

    result = {}
    for ph in ingest["photos"]:
        img = _read(scene.data_dir / ph["path"])
        s = mc["work_size"] / max(img.shape[:2])                      # detect on a smaller copy
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
        found = detect_markers(small, mc)
        inv = 1 / s if s < 1 else 1.0
        for mk in found:                                               # back to full resolution
            mk["bbox"] = [int(round(v * inv)) for v in mk["bbox"]]
            mk["hull"] = [[int(round(x * inv)), int(round(y * inv))] for x, y in mk["hull"]]
            mk["center"] = [round(v * inv, 1) for v in mk["center"]]
            mk["area_px"] = int(round(mk["area_px"] * inv * inv))
        result[ph["name"]] = dict(width=img.shape[1], height=img.shape[0], markers=found)

        ov = small.copy()
        for mk in found:
            hull = (np.array(mk["hull"]) / inv).astype(np.int32)
            cv2.polylines(ov, [hull], True, (255, 0, 255), 3)
        cv2.putText(ov, f"{len(found)} marker(s)", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 0, 255), 3)
        cv2.imwrite(str(ov_dir / ph["name"]), ov, [cv2.IMWRITE_JPEG_QUALITY, 80])
        LOG.info("Markers: %-28s %d found", ph["name"], len(found))

    save_json(dict(settings=mc, photos=result), out_dir / "markers.json")
    total = sum(len(v["markers"]) for v in result.values())
    LOG.info("Markers: %d candidates in %d photos -> %s (check the overlays in %s)",
             total, len(result), out_dir / "markers.json", ov_dir)
    return result
