"""Module B, part 2: read the number printed on each detected evidence marker.

For every marker found by markers.py:
  1. cut out the marker (with a small margin) from the full-resolution photo
  2. enlarge small crops: markers in overview photos are only ~40-80 px tall
  3. run EasyOCR (a neural text reader) restricted to digits, on the crop and on
     slightly rotated copies (markers stand at angles)
  4. keep only readings that are marker numbers listed in the scene inventory
     -> the reader chooses among ~14 valid numbers instead of any number

Marker 1 (the body) has no physical marker, so numbers whose inventory entry has
physical_marker = false are not allowed either.

Output: analysis/marker_numbers.json and a crop sheet image for checking by eye.
Accuracy is measured against hand labels with scripts/eval_marker_numbers.py.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..utils import LOG, load_json, save_json


def _reader(languages=("en",)):
    try:
        import easyocr
    except ImportError as exc:
        raise ImportError("Reading marker numbers needs EasyOCR:  pip install easyocr") from exc
    import torch
    return easyocr.Reader(list(languages), gpu=torch.cuda.is_available(), verbose=False)


def _rotate(img, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def read_number(reader, crop: np.ndarray, allowed: set[int], nc: dict) -> dict:
    """Best valid number in a marker crop, with its confidence and all candidates."""
    h = crop.shape[0]
    if h < nc["min_height_px"]:
        s = nc["min_height_px"] / h
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    candidates = {}
    for angle in nc["angles"]:
        img = _rotate(crop, angle) if angle else crop
        for _, text, conf in reader.readtext(img, allowlist="0123456789", detail=1):
            text = text.strip()
            if not text.isdigit():
                continue
            n = int(text)
            if n in allowed:
                candidates[n] = max(candidates.get(n, 0.0), float(conf))
    if not candidates:
        return dict(number=None, confidence=0.0, candidates={})
    best = max(candidates, key=candidates.get)
    ok = candidates[best] >= nc["min_confidence"]
    return dict(number=best if ok else None, confidence=round(candidates[best], 3),
                candidates={str(k): round(v, 3) for k, v in sorted(candidates.items(), key=lambda kv: -kv[1])})


def run_marker_numbers(scene) -> dict:
    nc = scene.cfg["analysis"]["marker_numbers"]
    ingest = load_json(scene.out("ingest", "scene.json"))
    det = load_json(scene.out_dir / "analysis" / "markers.json")["photos"]
    allowed = {it["marker"] for it in ingest["inventory"] if it.get("physical_marker", True)}
    if not allowed:
        raise ValueError("The inventory lists no physical markers - nothing to read")
    reader = _reader()
    LOG.info("Marker numbers: allowed values %s", sorted(allowed))

    crops_for_sheet = []
    for ph in ingest["photos"]:
        entry = det.get(ph["name"])
        if not entry or not entry["markers"]:
            continue
        img = cv2.imdecode(np.fromfile(str(scene.data_dir / ph["path"]), np.uint8), cv2.IMREAD_COLOR)
        H, W = img.shape[:2]
        for i, mk in enumerate(entry["markers"]):
            x, y, w, h = mk["bbox"]
            m = int(nc["margin_frac"] * max(w, h))
            crop = img[max(0, y - m):min(H, y + h + m), max(0, x - m):min(W, x + w + m)]
            res = read_number(reader, crop, allowed, nc)
            mk.update(index=i, **res)
            crops_for_sheet.append((ph["name"], i, res["number"], res["confidence"], crop))
        found = [mk["number"] for mk in entry["markers"] if mk["number"] is not None]
        LOG.info("Numbers: %-26s %s", ph["name"], found or "-")

    out = scene.out_dir / "analysis" / "marker_numbers.json"
    save_json(dict(allowed=sorted(allowed), settings=nc, photos=det), out)
    _crop_sheet(crops_for_sheet, scene.out_dir / "analysis" / "marker_number_crops.jpg")
    n_all = len(crops_for_sheet)
    n_read = sum(c[2] is not None for c in crops_for_sheet)
    LOG.info("Numbers: read %d of %d marker candidates -> %s", n_read, n_all, out)
    return det


def _crop_sheet(crops, path: Path, tile=150, cols=10):
    """One image with every marker crop and its reading, for checking by eye."""
    tiles = []
    for name, i, num, conf, crop in crops:
        s = (tile - 30) / max(crop.shape[:2])
        c = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        t = np.full((tile, tile, 3), 255, np.uint8)
        t[:c.shape[0], :c.shape[1]] = c
        label = f"{name[-10:-4]}#{i}: {num if num is not None else '?'}"
        cv2.putText(t, label, (3, tile - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (0, 140, 0) if num is not None else (0, 0, 220), 1)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.full((tile, tile, 3), 255, np.uint8))
    rows = [np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
