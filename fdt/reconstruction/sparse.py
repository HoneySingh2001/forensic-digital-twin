"""Module D, part 1: baseline sparse reconstruction with COLMAP.

What happens:
  1. Photos are copied into one sub-folder per camera group (cam0/, cam1/ ...).
     COLMAP's 'single_camera_per_folder' then calibrates each group as one camera:
     all landscape photos share one set of lens parameters, all portrait photos another.
  2. feature_extractor  - finds SIFT keypoints in every photo
  3. exhaustive_matcher - matches every photo pair and keeps geometrically consistent matches
  4. mapper             - incremental Structure-from-Motion: estimates every camera's
                          position and orientation, the lens parameters (self-calibration)
                          and a sparse 3D point cloud
  5. The result is exported as text (for our analysis) and PLY (for CloudCompare),
     and summarised: which photos were registered, reprojection error, lens values.

This is the BASELINE (COLMAP's own pipeline). Later the selection module will feed
COLMAP its own features and chosen photos, and results are compared to this run.
The model has no real-world scale yet; metric scaling comes from the markers later.
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from ..utils import LOG, load_json, save_json
from .colmap import Colmap, ColmapError
from .colmap_io import model_summary, read_text_model


def _stage_images(scene, photos: list[dict], img_dir: Path) -> dict[str, str]:
    """Copy photos into cam<id>/ folders. Returns {colmap_name: original_name}."""
    names = {}
    for ph in photos:
        sub = img_dir / f"cam{ph['camera_id']}"
        sub.mkdir(parents=True, exist_ok=True)
        src, dst = scene.data_dir / ph["path"], sub / ph["name"]
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            if dst.exists():
                dst.unlink()
            try:
                os.link(src, dst)           # hard link: no extra disk space, original untouched
            except OSError:
                shutil.copy2(src, dst)      # e.g. different drive: fall back to a copy
        names[f"cam{ph['camera_id']}/{ph['name']}"] = ph["name"]
    return names


def _intrinsics(cam: dict) -> dict:
    """Readable lens parameters for the common COLMAP camera models."""
    p, m = cam["params"], cam["model"]
    keys = {"SIMPLE_PINHOLE": ["f", "cx", "cy"], "PINHOLE": ["fx", "fy", "cx", "cy"],
            "SIMPLE_RADIAL": ["f", "cx", "cy", "k1"], "RADIAL": ["f", "cx", "cy", "k1", "k2"],
            "OPENCV": ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"]}.get(m)
    out = dict(model=m, width=cam["width"], height=cam["height"])
    out.update({k: round(v, 6) for k, v in zip(keys, p)} if keys else {"params": p})
    return out


def focal_prior_px(cam: dict, sensors: dict) -> float | None:
    """Starting focal length in pixels: focal_mm / sensor_long_side_mm * image_long_side_px.

    The sensor's long side always maps to the image's long side, so the same value
    works for portrait and landscape photos."""
    sensor = sensors.get(cam["model"])
    if not sensor or not cam.get("focal_mm"):
        return None
    return cam["focal_mm"] / sensor["long_side_mm"] * max(cam["width"], cam["height"])


def camera_params(model: str, f: float, w: int, h: int) -> str:
    """COLMAP camera_params string with the focal prior, principal point at the centre,
    and zero distortion as starting values."""
    cx, cy = w / 2, h / 2
    return {"SIMPLE_PINHOLE": f"{f},{cx},{cy}", "PINHOLE": f"{f},{f},{cx},{cy}",
            "SIMPLE_RADIAL": f"{f},{cx},{cy},0", "RADIAL": f"{f},{cx},{cy},0,0",
            "OPENCV": f"{f},{f},{cx},{cy},0,0,0,0"}[model]


def resolve_variant(rc: dict, variant: str) -> dict:
    variants = rc.get("variants") or {}
    if variant not in variants:
        raise KeyError(f"Variant '{variant}' not in reconstruction.variants "
                       f"(available: {', '.join(variants) or 'none'})")
    settings = {k: v for k, v in rc.items() if k != "variants"}
    for k, v in (variants[variant] or {}).items():
        settings[k] = {**settings.get(k, {}), **v} if isinstance(v, dict) else v
    return settings


EXTRACT_PREFIXES = ("SiftExtraction.", "FeatureExtraction.")
MATCH_PREFIXES = ("SiftMatching.", "FeatureMatching.", "TwoViewGeometry.")


def extra_options(cm, command: str, opts: dict, prefixes: tuple = ()) -> dict:
    """Translate short option names from the config (e.g. 'estimate_affine_shape') into the
    full name this COLMAP version uses (e.g. 'SiftExtraction.estimate_affine_shape').
    Options this version does not know are skipped with a warning."""
    out = {}
    for key, value in (opts or {}).items():
        names = [key] if "." in key else [p + key for p in prefixes]
        name = cm.option(command, *names)
        if name is None:
            LOG.warning("%s: option '%s' is not supported by this COLMAP version - ignored", command, key)
            continue
        out[name] = int(value) if isinstance(value, bool) else value
    return out


def run_sparse(scene, variant: str = "baseline", run_name: str | None = None, seed: int | None = None) -> dict:
    """run_name: output folder suffix (default = variant), e.g. 'superpoint_masked_r2' for repeat 2.
    seed:     COLMAP random seed (repeats with different seeds measure run-to-run variation)."""
    rc = resolve_variant(scene.cfg["reconstruction"], variant)
    run_name = run_name or variant
    ingest = load_json(scene.out("ingest", "scene.json"))
    photos = ingest["photos"]

    work = scene.out_dir / "reconstruction" / f"sparse_{run_name}"
    if work.exists():
        shutil.rmtree(work)                  # always start clean, so results are reproducible
    work.mkdir(parents=True)
    img_dir, db, sparse_dir = work / "images", work / "database.db", work / "sparse"
    sparse_dir.mkdir()
    cm = Colmap(rc["colmap_bin"], work / "colmap.log")

    names = _stage_images(scene, photos, img_dir)
    use_gpu = cm.has_cuda if rc["use_gpu"] == "auto" else bool(rc["use_gpu"])
    gpu_ext = cm.option("feature_extractor", "FeatureExtraction.use_gpu", "SiftExtraction.use_gpu")
    size_ext = cm.option("feature_extractor", "FeatureExtraction.max_image_size", "SiftExtraction.max_image_size")
    nfeat = cm.option("feature_extractor", "SiftExtraction.max_num_features", "FeatureExtraction.max_num_features")
    gpu_match = cm.option(rc["matcher"], "FeatureMatching.use_gpu", "SiftMatching.use_gpu")
    threads_ext = cm.option("feature_extractor", "FeatureExtraction.num_threads", "SiftExtraction.num_threads")
    threads_match = cm.option(rc["matcher"], "FeatureMatching.num_threads", "SiftMatching.num_threads")
    per_folder = cm.option("feature_extractor", "ImageReader.single_camera_per_folder")
    extract_extra = extra_options(cm, "feature_extractor", rc.get("extractor"), EXTRACT_PREFIXES)
    if per_folder is None:
        raise ColmapError("This COLMAP version has no 'ImageReader.single_camera_per_folder' option, "
                          "which is needed to calibrate portrait and landscape photos separately")

    times, priors, learned = {}, {}, None
    cam_params = {}
    if rc.get("focal_prior") == "sensor":
        for cam in ingest["cameras"]:
            f = focal_prior_px(cam, rc.get("sensors") or {})
            if f is None:
                raise ColmapError(f"No sensor size for camera model '{cam['model']}' in reconstruction.sensors")
            priors[f"cam{cam['camera_id']}"] = round(f, 1)
            cam_params[cam["camera_id"]] = camera_params(rc["camera_model"], f, cam["width"], cam["height"])

    def per_group_lists():
        for cam in ingest["cameras"]:
            lst = work / f"images_cam{cam['camera_id']}.txt"
            lst.write_text("\n".join(n for n in names if n.startswith(f"cam{cam['camera_id']}/")) + "\n",
                           encoding="utf-8")
            yield cam["camera_id"], lst

    if rc.get("features", "colmap_sift") == "learned":
        # ---- module C: learned features + LightGlue, imported into COLMAP --------------
        from ..selection.learned_matching import extract_and_match
        markers = None
        if rc["learned"].get("mask_markers"):
            mfile = scene.out_dir / "analysis" / "markers.json"
            if not mfile.is_file():
                raise FileNotFoundError(f"{mfile} not found - run the 'markers' step first")
            markers = {k: v["markers"] for k, v in load_json(mfile)["photos"].items()}
        import hashlib
        import json as _json
        key = hashlib.sha256(_json.dumps([sorted(names), rc["learned"], bool(markers)],
                                         sort_keys=True).encode()).hexdigest()[:12]
        cache = scene.out_dir / "cache" / f"learned_{key}"
        learned = extract_and_match(sorted(names), img_dir, work, rc["learned"], markers,
                                    scene.cfg["analysis"]["markers"]["dilate_frac"], cache_dir=cache)
        times["features_s"], times["matching_s"] = learned["features_s"], learned["matching_s"]
        t = time.perf_counter()
        base = {"database_path": db, "image_path": img_dir, "import_path": learned["feature_dir"],
                "ImageReader.camera_model": rc["camera_model"]}
        if cam_params:
            for cid, lst in per_group_lists():
                cm.run("feature_importer", {**base, "image_list_path": lst, "ImageReader.single_camera": 1,
                                            "ImageReader.camera_params": cam_params[cid]},
                       f"1/3 import learned features, cam{cid}")
        else:
            cm.run("feature_importer", {**base, "ImageReader.single_camera_per_folder": 1},
                   "1/3 import learned features")
        cm.run("matches_importer", {"database_path": db, "match_list_path": learned["match_file"],
                                    "match_type": "raw",
                                    **extra_options(cm, "matches_importer", rc.get("matching"), MATCH_PREFIXES)},
               "2/3 import learned matches + geometric verification")
        times["import_verify_s"] = round(time.perf_counter() - t, 1)
    else:
        # ---- COLMAP's own SIFT pipeline -----------------------------------------------
        t = time.perf_counter()
        common = {"database_path": db, "image_path": img_dir, "ImageReader.camera_model": rc["camera_model"],
                  gpu_ext: int(use_gpu), size_ext: rc["max_image_size"], nfeat: rc["max_num_features"],
                  threads_ext: rc["num_threads"],
                  **extract_extra}
        if cam_params:
            for cid, lst in per_group_lists():
                cm.run("feature_extractor", {**common, "image_list_path": lst, "ImageReader.single_camera": 1,
                                             "ImageReader.camera_params": cam_params[cid]},
                       f"1/3 feature extraction, cam{cid} (focal prior {priors[f'cam{cid}']:.0f} px)")
        else:
            cm.run("feature_extractor", {**common, per_folder: 1}, "1/3 feature extraction")
        times["features_s"] = round(time.perf_counter() - t, 1)

        t = time.perf_counter()
        cm.run(rc["matcher"], {"database_path": db, gpu_match: int(use_gpu), threads_match: rc["num_threads"],
                               **extra_options(cm, rc["matcher"], rc.get("matching"), MATCH_PREFIXES)},
               "2/3 matching")
        times["matching_s"] = round(time.perf_counter() - t, 1)

    t = time.perf_counter()
    mapper_opts = extra_options(cm, "mapper", rc.get("mapper"))
    if seed is not None:
        seed_opt = cm.option("mapper", "random_seed")
        if seed_opt:
            mapper_opts[seed_opt] = seed
        else:
            LOG.warning("This COLMAP version has no random_seed option - repeats may be identical")
    cm.run("mapper", {"database_path": db, "image_path": img_dir, "output_path": sparse_dir, **mapper_opts},
           "3/3 mapping (structure from motion)")
    times["mapping_s"] = round(time.perf_counter() - t, 1)

    model_dirs = sorted(d for d in sparse_dir.iterdir() if d.is_dir())
    if not model_dirs:
        raise ColmapError("COLMAP registered no photos (no model was created). See colmap.log")

    models = []
    for d in model_dirs:
        txt, ply = work / "models_txt" / d.name, work / f"sparse_model_{d.name}.ply"
        txt.mkdir(parents=True, exist_ok=True)
        cm.run("model_converter", {"input_path": d, "output_path": txt, "output_type": "TXT"}, f"export model {d.name}")
        cm.run("model_converter", {"input_path": d, "output_path": ply, "output_type": "PLY"}, f"export model {d.name} as PLY")
        m = read_text_model(txt)
        models.append(dict(model=d.name, folder=d, txt=txt, ply=ply.name, data=m, summary=model_summary(m)))
    models.sort(key=lambda x: -x["summary"]["n_registered"])
    best = models[0]

    reg_any = {names.get(n, n): mdl["model"] for mdl in models for n in mdl["data"]["images"]}
    per_photo = []
    for ph in photos:
        cname = f"cam{ph['camera_id']}/{ph['name']}"
        img = best["data"]["images"].get(cname)
        per_photo.append(dict(
            name=ph["name"], camera_id=ph["camera_id"], shutter=ph["shutter"],
            registered=img is not None,
            model=reg_any.get(ph["name"]),
            n_triangulated=img["n_triangulated"] if img else 0,
            center=img["center"] if img else None))

    report = dict(
        run=run_name, colmap=cm.version, cuda_used=use_gpu, settings={k: rc.get(k) for k in
            ("features", "camera_model", "matcher", "max_image_size", "max_num_features", "num_threads",
             "focal_prior", "extractor", "matching", "mapper", "learned")},
        focal_priors_px=priors, seed=seed, variant=variant,
        learned_matching={k: v for k, v in (learned or {}).items() if k not in ("feature_dir", "match_file")} or None,
        times=times, n_photos=len(photos), n_models=len(models),
        best_model=best["model"], best_summary=best["summary"],
        registered_in_best=sum(p["registered"] for p in per_photo),
        registered_in_any_model=len(reg_any),
        cameras={f"cam{cid}": _intrinsics(c) for cid, c in
                 ((int(Path(n).parts[0][3:]), best["data"]["cameras"][img["camera_id"]])
                  for n, img in best["data"]["images"].items())},
        other_models=[dict(model=m["model"], **m["summary"]) for m in models[1:]],
        photos=per_photo, best_model_ply=best["ply"],
    )
    save_json(report, work / "sparse_report.json")

    s = best["summary"]
    LOG.info("Sparse result: %d of %d photos registered in the main model (%d models in total)",
             report["registered_in_best"], len(photos), len(models))
    LOG.info("Sparse result: %d 3D points, mean reprojection error %.2f px, mean track length %.1f",
             s["n_points"], s["mean_reproj_error_px"] or 0, s["mean_track_length"] or 0)
    missing = [p["name"] for p in per_photo if not p["registered"]]
    if missing:
        LOG.warning("Not in the main model: %s", ", ".join(missing))
    LOG.info("Report: %s", work / "sparse_report.json")
    return report
