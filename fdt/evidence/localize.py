"""Module E: put every evidence marker in 3D and give the model a metric scale.

Inputs
  - a sparse model (camera positions and lens values of the registered photos)
  - marker detections with numbers, from one of two sources:
      'ocr' : automatic reading (analysis/marker_numbers.json)
      'gt'  : hand labels (data/<scene>/annotations/marker_ids_gt.json)
    Using 'gt' measures localisation on its own; using 'ocr' measures the full
    automatic chain. Comparing both shows how much number-reading errors cost.

For each marker number:
  1. collect its image position (centre of the yellow face) in every registered photo
  2. turn each position into a viewing ray (undistort, then camera pose)
  3. triangulate the point closest to all rays (linear least squares, 'DLT')
  4. with 3+ photos, try every pair first and keep the views that agree
     (RANSAC-style), so one wrongly read number cannot drag the point away
  5. report the reprojection error and the largest angle between rays:
     a small angle means the photos were taken from nearly the same direction,
     so the depth is uncertain

Metric scale: all markers have the same physical face width (config value). In
every view, face width in pixels x depth / focal length = face width in model
units. The ratio real / model width over all views gives the scale; its spread is
reported as the scale uncertainty. Validation against the laser scan later
measures how good this estimate really is.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from ..reconstruction.colmap_io import quat_to_R, read_text_model
from ..utils import LOG, load_json, save_json

import cv2


# ---------- camera geometry -------------------------------------------------------
def _intr(cam: dict):
    m, p = cam["model"], cam["params"]
    if m == "SIMPLE_RADIAL":
        return p[0], p[0], p[1], p[2], p[3], 0.0
    if m == "RADIAL":
        return p[0], p[0], p[1], p[2], p[3], p[4]
    if m == "SIMPLE_PINHOLE":
        return p[0], p[0], p[1], p[2], 0.0, 0.0
    if m in ("PINHOLE", "OPENCV"):
        k1, k2 = (p[4], p[5]) if m == "OPENCV" else (0.0, 0.0)
        return p[0], p[1], p[2], p[3], k1, k2
    raise ValueError(f"Camera model {m} not supported here")


def undistort(px, cam) -> np.ndarray:
    """Pixel -> normalised image coordinates without lens distortion (radial model).
    COLMAP pixels have the top-left pixel centre at (0.5, 0.5)."""
    fx, fy, cx, cy, k1, k2 = _intr(cam)
    d = np.array([(px[0] - cx) / fx, (px[1] - cy) / fy])
    u = d.copy()
    for _ in range(20):                                   # fixed-point iteration
        r2 = u @ u
        u = d / (1 + k1 * r2 + k2 * r2 * r2)
    return u


def project(X, R, t, cam) -> np.ndarray:
    fx, fy, cx, cy, k1, k2 = _intr(cam)
    Xc = R @ X + t
    u = Xc[:2] / Xc[2]
    r2 = u @ u
    u = u * (1 + k1 * r2 + k2 * r2 * r2)
    return np.array([fx * u[0] + cx, fy * u[1] + cy])


def triangulate(views) -> np.ndarray:
    """Linear triangulation from >= 2 views (each: normalised point u, R, t)."""
    A = []
    for u, R, t in views:
        P = np.hstack([R, t[:, None]])
        A.append(u[0] * P[2] - P[0])
        A.append(u[1] * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.array(A))
    X = Vt[-1]
    return X[:3] / X[3]


def _ray_angle_deg(X, centers) -> float:
    rays = [(X - c) / np.linalg.norm(X - c) for c in centers]
    best = 0.0
    for a, b in combinations(rays, 2):
        best = max(best, float(np.degrees(np.arccos(np.clip(a @ b, -1, 1)))))
    return best


def _apparent_width_px(v: dict, measure: str) -> float | None:
    """Width of the marker in the photo, in pixels.
    bbox_max : longest side of the axis-aligned box (inflated when the marker appears rotated)
    rect_long: long side of the smallest rotated rectangle around the yellow outline"""
    if measure == "rect_long" and v.get("hull"):
        (_, _), (w, h), _ = cv2.minAreaRect(np.array(v["hull"], np.float32))
        return float(max(w, h))
    if v.get("bbox"):
        return float(max(v["bbox"][2], v["bbox"][3]))
    return None


# ---------- marker observations -----------------------------------------------------
def _observations(scene, source: str) -> dict[int, list[dict]]:
    """{marker number: [{photo, center, size_px}, ...]} over all photos."""
    det = load_json(scene.out_dir / "analysis" / "markers.json")["photos"]
    obs = defaultdict(list)
    if source == "ocr":
        num = load_json(scene.out_dir / "analysis" / "marker_numbers.json")["photos"]
        for photo, entry in num.items():
            for mk in entry["markers"]:
                if mk.get("number") is not None:
                    obs[mk["number"]].append(dict(photo=photo, center=mk["center"], bbox=mk["bbox"],
                                                  hull=mk.get("hull"), confidence=mk.get("confidence")))
    elif source == "gt":
        rel = (scene.scene_cfg.get("annotations") or {}).get("marker_ids")
        if not rel:
            raise ValueError("No marker_ids annotation configured for this scene")
        gt = load_json(scene.data(rel))["photos"]
        for photo, labels in gt.items():
            dets = det.get(photo, {}).get("markers", [])
            for lab in labels:
                # attach the detector's bounding box (needed for the scale) by nearest centre
                bbox, hull = None, None
                if dets:
                    d = min(dets, key=lambda m: np.hypot(m["center"][0] - lab["center"][0],
                                                         m["center"][1] - lab["center"][1]))
                    bbox, hull = d["bbox"], d.get("hull")
                obs[lab["number"]].append(dict(photo=photo, center=lab["center"], bbox=bbox, hull=hull,
                                               confidence=1.0))
    else:
        raise ValueError(f"Unknown id source '{source}' (use 'gt' or 'ocr')")
    return obs


# ---------- main ----------------------------------------------------------------------
def localize_evidence(scene, variant: str | None = None, source: str | None = None) -> dict:
    ec = scene.cfg["evidence"]
    variant = variant or ec["model_variant"]
    source = source or ec["id_source"]
    model_dir = scene.out_dir / "reconstruction" / f"sparse_{variant}" / "models_txt" / "0"
    if not model_dir.is_dir():
        raise FileNotFoundError(f"No sparse model at {model_dir} - run the sparse step with --variant {variant}")
    model = read_text_model(model_dir)
    ingest = load_json(scene.out("ingest", "scene.json"))

    cams = {}                                   # photo file name -> pose and camera
    for name, img in model["images"].items():
        R = quat_to_R(*img["qvec"])
        cams[Path(name).name] = dict(R=R, t=np.array(img["tvec"]), center=np.array(img["center"]),
                                     cam=model["cameras"][img["camera_id"]])

    obs = _observations(scene, source)
    thr = ec["inlier_px"]
    results = {}
    scale_samples = []
    for number, views_all in sorted(obs.items()):
        reg = [v for v in views_all if v["photo"] in cams]
        rec = dict(marker=number, photos_all=sorted({v["photo"] for v in views_all}),
                   n_views_registered=len(reg), status="not_in_registered_photos")
        if len(reg) == 1:
            rec["status"] = "one_view_only"
        if len(reg) >= 2:
            prepared = [(v, undistort(v["center"], cams[v["photo"]]["cam"]), cams[v["photo"]]) for v in reg]

            def reproj(X, subset):
                return [float(np.linalg.norm(project(X, c["R"], c["t"], c["cam"]) - np.array(v["center"])))
                        for v, _, c in subset]

            best_inl = None
            for a, b in combinations(range(len(prepared)), 2):          # all pairs as hypotheses
                X = triangulate([(prepared[i][1], prepared[i][2]["R"], prepared[i][2]["t"]) for i in (a, b)])
                if any((c["R"] @ X + c["t"])[2] <= 0 for _, _, c in (prepared[a], prepared[b])):
                    continue                                          # behind a camera
                err = reproj(X, prepared)
                inl = [i for i, e in enumerate(err) if e < thr]
                if best_inl is None or len(inl) > len(best_inl):
                    best_inl = inl
            if best_inl and len(best_inl) >= 2:
                use = [prepared[i] for i in best_inl]
                X = triangulate([(u, c["R"], c["t"]) for _, u, c in use])
                err = reproj(X, use)
                angle = _ray_angle_deg(X, [c["center"] for _, _, c in use])
                rec.update(status="located" if angle >= ec["min_ray_angle_deg"] else "located_weak_geometry",
                           position_model=X.tolist(), views_used=[v["photo"] for v, _, _ in use],
                           views_rejected=[v["photo"] for i, (v, _, _) in enumerate(prepared) if i not in best_inl],
                           reproj_px_mean=round(float(np.mean(err)), 2),
                           reproj_px_max=round(float(np.max(err)), 2),
                           max_ray_angle_deg=round(angle, 1))
                weak = angle < ec["min_ray_angle_deg"]
                for v, _, c in ([] if weak else use):                 # metric-scale samples
                    # (markers with weak geometry have unreliable depth -> no scale samples)
                    w_px = _apparent_width_px(v, ec["scale_width_measure"])
                    if w_px is None:
                        continue
                    depth = (c["R"] @ X + c["t"])[2]
                    fx = _intr(c["cam"])[0]
                    width_model = w_px * depth / fx
                    if width_model > 0:
                        scale_samples.append(dict(marker=number, photo=v["photo"], width_px=round(w_px, 1),
                                                  width_model=float(width_model),
                                                  scale=ec["marker_face_width_m"] / width_model))
            else:
                rec["status"] = "views_disagree"
        results[number] = rec

    # ---- metric scale -----------------------------------------------------------------
    scale = None
    if scale_samples:
        s = np.array([x["scale"] for x in scale_samples])
        if ec["scale_aggregate"] == "per_marker_min":
            # original rule: each marker's widest view, then the median over markers
            per_marker = defaultdict(list)
            for x in scale_samples:
                per_marker[x["marker"]].append(x["scale"])
            vals = np.array([min(v) for v in per_marker.values()])
        else:
            # median over ALL views: oblique views (too wide or too narrow) cancel out
            vals = s
        scale = dict(metres_per_model_unit=float(np.median(vals)),
                     spread_iqr=[float(np.percentile(vals, 25)), float(np.percentile(vals, 75))],
                     n_markers=len({x["marker"] for x in scale_samples}), n_samples=len(s),
                     method=f"{ec['scale_width_measure']} / {ec['scale_aggregate']}",
                     assumed_face_width_m=ec["marker_face_width_m"])
        for rec in results.values():
            if "position_model" in rec:
                rec["position_m"] = (np.array(rec["position_model"]) * scale["metres_per_model_unit"]).round(3).tolist()

    # ---- join with the inventory ---------------------------------------------------------
    items = []
    for it in ingest["inventory"]:
        rec = results.get(it["marker"], dict(marker=it["marker"], status="never_detected", photos_all=[]))
        items.append({**it, **rec})
    summary = dict(
        scale_samples=scale_samples,
        scene=scene.scene_id, model_variant=variant, id_source=source,
        n_inventory=len(items),
        n_located=sum(i["status"] == "located" for i in items),
        n_located_weak=sum(i["status"] == "located_weak_geometry" for i in items),
        status_counts={s: sum(i["status"] == s for i in items) for s in sorted({i["status"] for i in items})},
        scale=scale,
    )
    out = scene.out_dir / "evidence" / f"evidence_{variant}_{source}.json"
    save_json(dict(summary=summary, items=items), out)

    LOG.info("Evidence (%s ids, model %s): %d of %d inventory items located (%d weak geometry)",
             source, variant, summary["n_located"], len(items), summary["n_located_weak"])
    for i in items:
        extra = ""
        if "position_model" in i:
            extra = (f"views {len(i['views_used'])}, reproj {i['reproj_px_mean']} px, "
                     f"ray angle {i['max_ray_angle_deg']} deg")
        LOG.info("  marker %2d %-38s %-22s %s", i["marker"], (i["description"].get("en") or "")[:38], i["status"], extra)
    if scale:
        LOG.info("Scale: %.4f m per model unit (IQR %.4f-%.4f, %d markers, face width %.3f m assumed)",
                 scale["metres_per_model_unit"], *scale["spread_iqr"], scale["n_markers"],
                 scale["assumed_face_width_m"])
    LOG.info("Saved %s", out)
    return dict(summary=summary, items=items)
