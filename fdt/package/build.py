"""Module F: the scene package - everything the investigator viewer shows, in one place.

Coordinate frame of the package ("scene frame", metres):
  * levelled: the floor is horizontal at height 0 (floor through the markers, or the largest
    low horizontal plane of the reconstruction)
  * metric:   model units x marker-width scale (no laser scan involved)
  The laser scan is only added as an optional, clearly labelled VALIDATION layer.

Contents
  points    reconstruction points (colour, and a reliability value from track length and
            reprojection error)
  cameras   position and viewing direction of every registered photo ("show photo position")
  evidence  every inventory item: located position, status, photos showing it, recapture advice
  photos    thumbnails of all documentation photos (registered or not) + SHA-256 of the originals
  scale     how the metres were obtained, and its uncertainty
  scan      (optional) laser scan in the same frame, from the validation alignment
"""
from __future__ import annotations

import base64
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from ..reconstruction.colmap_io import quat_to_R, read_text_model
from ..utils import LOG, load_json, save_json
from ..validation.scan_markers import level_model


# ---------- helpers ----------------------------------------------------------------------------
def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def _read_ply(path: Path) -> np.ndarray:
    """Structured array with every vertex property of a binary little-endian PLY."""
    types = {"float": "<f4", "double": "<f8", "uchar": "u1", "ushort": "<u2", "int": "<i4",
             "uint": "<u4", "short": "<i2", "char": "i1"}
    with open(path, "rb") as fh:
        props, n = [], 0
        while True:
            line = fh.readline().decode("ascii").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                _, typ, name = line.split()
                props.append((name, types[typ]))
            elif line == "end_header":
                break
        return np.frombuffer(fh.read(n * np.dtype(props).itemsize), dtype=props, count=n)


def _thumb(path: Path, size: int) -> str:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = size / max(h, w)
    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")


ADVICE = {
    "one_view_only": "Seen in only one connected photo, so its 3D position cannot be computed. "
                     "Take one or two more photos of it that also show the surrounding room.",
    "not_in_registered_photos": "Its photos could not be connected to the rest of the scene. Take "
                                "overlapping wider photos that link this area to the overview.",
    "views_disagree": "The photos disagree about where it is (possibly a misread marker number). "
                      "Check the marker number and photograph it again from two or three angles.",
    "never_detected": "Its marker was not recognised in any photo. Photograph it with the marker "
                      "clearly visible.",
    "located_weak_geometry": "Located, but the photos look at it from almost the same direction, so "
                             "its depth is uncertain. Add a photo from the side.",
}


def _advice(it: dict, pc: dict) -> str | None:
    if it["status"] in ADVICE:
        return ADVICE[it["status"]]
    if it["status"] == "located" and (it.get("reproj_px_mean", 0) > pc["warn_reproj_px"]):
        return (f"Located, but the photos agree less well than usual ({it['reproj_px_mean']:.0f} px). "
                "Treat its position with caution; another photo would help.")
    return None


# ---------- main --------------------------------------------------------------------------------
def build_package(scene, variant: str | None = None, source: str | None = None,
                  with_scan: bool = True) -> dict:
    pc = scene.cfg["package"]
    ec = scene.cfg["evidence"]
    variant = variant or ec["model_variant"]
    source = source or ec["id_source"]
    ev = load_json(scene.out_dir / "evidence" / f"evidence_{variant}_{source}.json")
    ingest = load_json(scene.out("ingest", "scene.json"))
    model = read_text_model(scene.out_dir / "reconstruction" / f"sparse_{variant}" / "models_txt" / "0")
    scale = ev["summary"].get("scale")
    if not scale:
        raise ValueError("The evidence step produced no metric scale - at least one marker must be located")
    s = scale["metres_per_model_unit"]

    located = {it["marker"]: np.array(it["position_model"]) for it in ev["items"] if "position_model" in it}
    Rl, c0, level_src = level_model(model, located, s, scene.cfg["validation"]["scan_markers"])
    T = lambda X: s * (Rl @ (np.atleast_2d(X) - c0).T).T                    # model -> scene frame
    LOG.info("Package: scene frame levelled from %s, scale %.4f m per model unit", level_src, s)

    # ---- reconstruction points ------------------------------------------------------------
    pts = T(model["points_xyz"])
    err, track = model["points_error"], model["points_track"]
    # reliability 0..1: seen in more photos and lower reprojection error = more reliable
    rel = np.clip((track - 2) / 4, 0, 1) * 0.6 + np.clip(1 - err / 3, 0, 1) * 0.4
    points = dict(n=len(pts), xyz_mm=_b64(np.round(pts * 1000).astype(np.int32)),
                  rgb=_b64(model["points_rgb"].astype(np.uint8)),
                  reliability=_b64(np.round(rel * 255).astype(np.uint8)))

    # ---- cameras -------------------------------------------------------------------------------
    cameras = {}
    for name, img in model["images"].items():
        R = quat_to_R(*img["qvec"])
        fwd = Rl @ (R.T @ np.array([0, 0, 1.0]))
        up = Rl @ (R.T @ np.array([0, -1.0, 0]))
        cam = model["cameras"][img["camera_id"]]
        cameras[Path(name).name] = dict(center=T(img["center"])[0].round(4).tolist(),
                                        forward=fwd.round(5).tolist(), up=up.round(5).tolist(),
                                        fov_y_deg=round(float(np.degrees(2 * np.arctan(
                                            cam["height"] / 2 / cam["params"][0]))), 1))

    # ---- evidence ------------------------------------------------------------------------------
    evidence = []
    for it in ev["items"]:
        rec = dict(marker=it["marker"], description=it["description"], category=it["category"],
                   status=it["status"], photos=it.get("photos_all", []),
                   views_used=it.get("views_used", []), advice=_advice(it, pc))
        if "position_model" in it:
            p = T(it["position_model"])[0]
            rec.update(position=p.round(3).tolist(), height_m=round(float(p[2]), 3),
                       reproj_px=it.get("reproj_px_mean"), ray_angle_deg=it.get("max_ray_angle_deg"))
        evidence.append(rec)

    # ---- photos --------------------------------------------------------------------------------
    photos = []
    for ph in ingest["photos"]:
        photos.append(dict(name=ph["name"], sha256=ph["sha256"], datetime=ph.get("datetime"),
                           registered=ph["name"] in cameras,
                           src=_thumb(scene.data_dir / ph["path"], pc["thumbnail_px"])))

    # ---- validation layer (optional) -----------------------------------------------------------
    validation, scan = None, None
    vfile = scene.out_dir / "validation" / f"validation_{variant}_{source}.json"
    if vfile.is_file():
        v = load_json(vfile)
        validation = dict(marker_error_m=v.get("marker_loo_stats_m"),
                          scale_error_pct=(v.get("scale") or {}).get("estimate_error_pct"),
                          distance_error_pct=v.get("pairwise_abs_error_pct"),
                          surface_m=v.get("sparse_points_to_scan_m"),
                          reference=v.get("reference_markers"), reliable=v.get("reliable", True))
        # per marker: leave-one-out error and the scan reference position in the scene frame
        refs = {}
        rfile = scene.data_dir / "annotations" / (v.get("reference_markers") or "")
        if v.get("reference_markers") and rfile.is_file():
            import csv as _csv
            for row in _csv.DictReader(open(rfile, encoding="utf-8")):
                refs[int(float(row["marker"]))] = [float(row["x"]), float(row["y"]), float(row["z"])]
        trm = v.get("transform_markers")
        mrows = []
        for mk in v.get("markers_common", []) + v.get("markers_outliers", []):
            rec = dict(marker=mk, loo_error_m=(v.get("marker_loo_error_m") or {}).get(str(mk),
                       (v.get("marker_loo_error_m") or {}).get(mk)),
                       outlier=mk in v.get("markers_outliers", []))
            if trm and mk in refs:
                sv_, Rv_, tv_ = trm["scale"], np.array(trm["R"]), np.array(trm["t"])
                Xm = (Rv_.T @ (np.array(refs[mk]) - tv_)) / sv_          # scan -> model
                rec["ref_position_m"] = T(Xm)[0].round(4).tolist()       # model -> scene frame
            mrows.append(rec)
        validation["markers"] = mrows
        if with_scan:
            tr = v["transform_markers"]
            sv, Rv, tv = tr["scale"], np.array(tr["R"]), np.array(tr["t"])
            info = ingest.get("scan") or {}
            sp = scene.out_dir / "ingest" / (info.get("clean_file") or scene.cfg["validation"]["scan_file"])
            if sp.is_file():
                arr = _read_ply(sp)
                Y = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
                vox = pc["scan_voxel_m"]
                key = np.unique(np.floor(Y / vox).astype(np.int64) @ np.array([1 << 40, 1 << 20, 1]),
                                return_index=True)[1]
                if len(key) > pc["scan_max_points"]:
                    key = np.random.default_rng(0).choice(key, pc["scan_max_points"], replace=False)
                Y = Y[key]
                Xm = (Rv.T @ (Y - tv).T).T / sv                              # scan -> model
                Ys = T(Xm)                                                    # model -> scene frame
                if "red" in arr.dtype.names:
                    rgb = np.column_stack([arr["red"][key], arr["green"][key], arr["blue"][key]])
                else:
                    g = arr["intensity"][key].astype(float)
                    lo, hi = np.percentile(g, [2, 98])
                    g = np.clip((g - lo) / max(hi - lo, 1) * 255, 0, 255)
                    rgb = np.column_stack([g, g, g])
                scan = dict(n=len(Ys), xyz_mm=_b64(np.round(Ys * 1000).astype(np.int32)),
                            rgb=_b64(rgb.astype(np.uint8)), source=sp.name)
                LOG.info("Package: laser scan added as validation layer (%d points, %.0f mm voxel)",
                         len(Ys), vox * 1000)

    room = None
    rfile = scene.data_dir / "annotations" / "room.json"
    if rfile.is_file():
        room = load_json(rfile)
        fr = room.get("frame") or {}
        if fr.get("model_variant") not in (None, variant) or (
                fr.get("metres_per_model_unit") and abs(fr["metres_per_model_unit"] / s - 1) > 0.01):
            LOG.warning("Package: room.json was annotated on a different reconstruction (%s, %.4f m/unit) than "
                        "this viewer (%s, %.4f m/unit) - positions may not match; re-annotate if they look off",
                        fr.get("model_variant"), fr.get("metres_per_model_unit") or 0, variant, s)
        LOG.info("Package: room annotation with %d element(s) included", len(room.get("elements", [])))

    paths = None
    pfile = scene.out_dir / "scenarios" / "paths.json"
    if pfile.is_file():
        pj = load_json(pfile)
        if pj.get("run") == variant:
            paths = dict(geometry_source=pj["geometry_source"], entries=pj["entries"],
                         paths=[p for p in pj["paths"] if p.get("polyline")])
            LOG.info("Package: %d paths included", len(paths["paths"]))
        else:
            LOG.warning("Package: paths.json belongs to run %s, not %s - not included", pj.get("run"), variant)

    scen = None
    sfile = scene.out_dir / "scenarios" / "scenarios.json"
    if sfile.is_file() and paths is not None:
        sj = load_json(sfile)
        shown = [x for x in sj["scenarios"] if x.get("shown")]
        scen = dict(templates=sj["templates"], template_best=sj.get("template_best", []),
                    excluded_entries=sj["excluded_entries"], note=sj["note"],
                    grammar=sj["grammar"], knowledge=sj["knowledge"], scenarios=shown,
                    considered=[dict(rank=x["rank"], title=x["title"], score=x["score"])
                                for x in sj["scenarios"] if not x.get("shown")])
        LOG.info("Package: %d scenarios shown, %d listed as considered", len(shown), len(scen["considered"]))

    package = dict(
        scene=scene.scene_id, description=scene.scene_cfg.get("description"),
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        model_variant=variant, id_source=source, frame=dict(levelled_from=level_src, units="metres"),
        scale=dict(metres_per_model_unit=s, method=scale.get("method"),
                   assumed_marker_width_m=scale.get("assumed_face_width_m"),
                   spread_pct=[round(100 * (scale["spread_iqr"][0] / s - 1), 1),
                               round(100 * (scale["spread_iqr"][1] / s - 1), 1)]),
        points=points, cameras=cameras, evidence=evidence, photos=photos,
        validation=validation, scan=scan, room=room, paths=paths, scenarios=scen,
    )
    meta = {k: v for k, v in package.items() if k not in ("points", "photos", "scan")}
    meta["photos"] = [{k: v for k, v in p.items() if k != "src"} for p in photos]
    save_json(meta, scene.out("package", "scene_package.json"))
    n_loc = sum("position" in e for e in evidence)
    LOG.info("Package: %d reconstruction points, %d cameras, %d of %d evidence items located, %d photos",
             len(pts), len(cameras), n_loc, len(evidence), len(photos))
    return package
