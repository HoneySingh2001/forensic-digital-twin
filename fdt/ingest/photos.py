"""Photo ingestion.

For every documentation photo we record:
  - SHA-256 fingerprint of the untouched original (chain of custody)
  - pixel size as stored in the file, and portrait/landscape orientation
  - camera settings from EXIF (model, focal length, exposure, ISO, time)
  - a camera group id

Camera groups matter for COLMAP: a portrait and a landscape photo from the same
phone have swapped width/height, so they must be calibrated as two separate
cameras. Photos are never rotated or modified.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from pathlib import Path

from PIL import Image

from ..utils import LOG, sha256_file

EXIF_IFD = 0x8769
TAG_ORIENTATION = 274
TAG_MAKE, TAG_MODEL = 271, 272
TAG_DATETIME_ORIGINAL = 36867
TAG_EXPOSURE, TAG_ISO, TAG_FOCAL = 33434, 34855, 37386


def _num(v):
    """EXIF rationals -> float (None if missing)."""
    if v is None:
        return None
    try:
        return float(Fraction(v)) if not isinstance(v, (int, float)) else float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None


def read_photo(path: Path) -> dict:
    with Image.open(path) as im:
        width, height = im.size              # pixels as stored, before any EXIF rotation
        exif = im.getexif()
        sub = exif.get_ifd(EXIF_IFD)
    exposure = _num(sub.get(TAG_EXPOSURE))
    orientation_tag = exif.get(TAG_ORIENTATION, 1)
    return dict(
        name=path.name,
        path=path.as_posix(),
        sha256=sha256_file(path),
        bytes=path.stat().st_size,
        width=width,
        height=height,
        orientation="portrait" if height > width else "landscape",
        exif_orientation_tag=int(orientation_tag) if orientation_tag else 1,
        make=(exif.get(TAG_MAKE) or "").strip() or None,
        model=(exif.get(TAG_MODEL) or "").strip() or None,
        datetime=sub.get(TAG_DATETIME_ORIGINAL) or exif.get(306),
        focal_mm=_num(sub.get(TAG_FOCAL)),
        exposure_s=exposure,
        shutter=f"1/{round(1 / exposure)}" if exposure else None,
        iso=int(sub.get(TAG_ISO)) if sub.get(TAG_ISO) else None,
    )


def ingest_photos(scene) -> dict:
    cfg = scene.cfg["ingest"]
    folder = scene.data(scene.scene_cfg.get("photos", "photos"))
    if folder is None or not folder.is_dir():
        raise FileNotFoundError(f"Photo folder not found: {folder}")
    exts = {e.lower() for e in cfg["photo_extensions"]}
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)
    if not paths:
        raise FileNotFoundError(f"No photos in {folder}")

    # Header check first: very large images (e.g. a stitched panorama stored with the photos)
    # are not documentation photos and would trip Pillow's decompression-bomb guard.
    max_px = cfg.get("photo_max_megapixels", 50) * 1e6
    Image.MAX_IMAGE_PIXELS = None
    kept, warnings = [], []
    for p in paths:
        with Image.open(p) as im:
            w, h = im.size
        if w * h > max_px:
            warnings.append(f"{p.name}: {w}x{h} px ({w * h / 1e6:.0f} MP) is far larger than a camera photo - "
                            "left out (probably a panorama or composite)")
            continue
        kept.append(p)
    paths = kept
    photos = []
    for i, p in enumerate(paths):
        rec = read_photo(p)
        rec["id"] = i
        rec["path"] = p.relative_to(scene.data_dir).as_posix()   # e.g. photos/IMG_x.jpg
        photos.append(rec)
        if rec["exif_orientation_tag"] not in (0, 1):
            warnings.append(f"{rec['name']}: EXIF orientation tag {rec['exif_orientation_tag']} - "
                            "COLMAP ignores this tag, so the photo is used as stored")

    # one camera group per (camera model, focal length, stored image size)
    groups: dict[tuple, int] = {}
    for rec in photos:
        key = (rec["model"], rec["focal_mm"], rec["width"], rec["height"])
        rec["camera_id"] = groups.setdefault(key, len(groups))
    cameras = [dict(camera_id=cid, model=k[0], focal_mm=k[1], width=k[2], height=k[3],
                    n_photos=sum(r["camera_id"] == cid for r in photos))
               for k, cid in groups.items()]

    orient = Counter(r["orientation"] for r in photos)
    if len(orient) > 1:
        warnings.append(f"Mixed orientation ({dict(orient)}): photos are split into "
                        f"{len(cameras)} camera groups for calibration")
    dup = [h for h, c in Counter(r["sha256"] for r in photos).items() if c > 1]
    if dup:
        warnings.append(f"{len(dup)} duplicate photo(s) found (identical SHA-256)")

    LOG.info("Photos: %d (%s), %d camera group(s)", len(photos),
             ", ".join(f"{v} {k}" for k, v in orient.items()), len(cameras))
    return dict(photos=photos, cameras=cameras, warnings=warnings)
