"""Module H, part 1: validate the reconstruction against the laser scan.

Reference points: marker centres picked by hand in the cleaned scan
(data/<scene>/annotations/scan_markers.csv, columns marker,x,y,z, metres, floor = 0).

1. Alignment  - the similarity transform (scale s, rotation R, translation t) that maps
               the reconstructed marker positions onto the scan picks with the smallest
               squared error (Umeyama's closed-form method).
2. Marker errors, leave-one-out - each marker is left out, the transform is computed
               from the others, and the left-out marker's distance to its scan position
               is its error. This is the honest error: the marker did not help the fit.
3. Scale check - s from the alignment is the true metres-per-model-unit. It is compared
               with the scale estimated from the marker width alone (no scan needed),
               which is what an investigator would have in practice.
4. Distances between evidence items - every marker pair is measured twice: in the model
               with the marker-width scale, and in the scan. This answers "how accurately
               could an investigator measure between two items using only the photos?"
5. Cloud comparison - every sparse 3D point (and camera) is moved into the scan frame and
               its distance to the nearest scan point is computed. Written as PLY files
               with a 'distance' scalar field for CloudCompare.
"""
from __future__ import annotations

import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from ..reconstruction.colmap_io import read_text_model
from ..utils import LOG, load_json, save_json


# ---------- geometry -------------------------------------------------------------------
def umeyama(src: np.ndarray, dst: np.ndarray):
    """Similarity transform minimising sum |s R src + t - dst|^2. Returns s, R, t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:          # avoid a mirror solution
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = np.trace(np.diag(D) @ S) / var_s
    t = mu_d - s * R @ mu_s
    return float(s), R, t


def apply(s, R, t, X: np.ndarray) -> np.ndarray:
    return (s * (R @ X.T)).T + t


def icp_similarity(src: np.ndarray, tree, scan_xyz: np.ndarray, s, R, t, trims=(0.30, 0.15, 0.08, 0.05),
                   iters_per_trim=10):
    """Refine a similarity transform by ICP: match every transformed source point to its nearest
    scan point, keep pairs closer than the trim distance, re-fit, repeat with tighter trims.
    Uses all sparse points, so it does not depend on the hand-picked markers."""
    for trim in trims:
        for _ in range(iters_per_trim):
            cur = apply(s, R, t, src)
            d, idx = tree.query(cur, k=1)
            m = d < trim
            if m.sum() < 20:
                break
            s, R, t = umeyama(src[m], scan_xyz[idx[m]])
    return s, R, t


def scan_clean_file(scene) -> Path:
    """The cleaned scan written by the ingest step (colour or intensity version)."""
    scene_json = scene.out_dir / "ingest" / "scene.json"
    if scene_json.is_file():
        info = load_json(scene_json).get("scan") or {}
        if info.get("clean_file"):
            p = scene.out_dir / "ingest" / info["clean_file"]
            if p.is_file():
                return p
    p = scene.out_dir / "ingest" / scene.cfg["validation"]["scan_file"]
    if not p.is_file():
        raise FileNotFoundError(f"No cleaned scan in {p.parent} - run the ingest step WITH the scan "
                                "(without --no-scan) and check that a valid .las file is configured")
    return p


# ---------- file helpers ----------------------------------------------------------------
def read_scan_markers(path: Path) -> dict[int, np.ndarray]:
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            row = {k.strip().lower(): v for k, v in row.items() if k}
            if not row.get("marker"):
                continue
            out[int(float(row["marker"]))] = np.array([float(row["x"]), float(row["y"]), float(row["z"])])
    return out


def read_ply_struct(path: Path) -> np.ndarray:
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


def read_ply_xyz(path: Path) -> np.ndarray:
    """Read x, y, z from a binary little-endian PLY written by this project (or COLMAP)."""
    with open(path, "rb") as fh:
        header, props, n = [], [], 0
        while True:
            line = fh.readline().decode("ascii").strip()
            header.append(line)
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                _, typ, name = line.split()
                props.append((name, {"float": "<f4", "double": "<f8", "uchar": "u1", "ushort": "<u2",
                                     "int": "<i4", "uint": "<u4", "short": "<i2"}[typ]))
            elif line == "end_header":
                break
        if "format binary_little_endian 1.0" not in header:
            raise ValueError(f"{path.name}: only binary little-endian PLY is supported")
        data = np.frombuffer(fh.read(n * np.dtype(props).itemsize), dtype=props, count=n)
    return np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)


def write_ply_scalar(path: Path, xyz: np.ndarray, scalar: np.ndarray, name: str = "distance"):
    arr = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), (name, "<f4")])
    arr["x"], arr["y"], arr["z"] = xyz.T
    arr[name] = scalar
    with open(path, "wb") as fh:
        fh.write(("ply\nformat binary_little_endian 1.0\n"
                  f"element vertex {len(arr)}\nproperty float x\nproperty float y\nproperty float z\n"
                  f"property float {name}\nend_header\n").encode())
        fh.write(arr.tobytes())


# ---------- main ------------------------------------------------------------------------
def validate(scene, variant: str | None = None, source: str | None = None) -> dict:
    vc = scene.cfg["validation"]
    ec = scene.cfg["evidence"]
    variant = variant or ec["model_variant"]
    source = source or ec["id_source"]

    ref_mode = scene.scene_cfg.get("reference_markers", vc.get("reference_markers", "auto"))
    if ref_mode == "auto":
        ref_file = scene.data_dir / "annotations" / "scan_markers_auto.csv"
        if not ref_file.is_file():
            raise FileNotFoundError(f"{ref_file} not found - run the 'scanmarkers' step first")
    else:
        ann = (scene.scene_cfg.get("annotations") or {}).get("scan_markers")
        if not ann or not scene.data(ann).is_file():
            raise FileNotFoundError("Scan marker picks not found. Pick marker centres in the cleaned scan and save "
                                    "them as data/<scene>/annotations/scan_markers.csv (marker,x,y,z), and set "
                                    "annotations.scan_markers in config/scenes.yaml")
        ref_file = scene.data(ann)
    LOG.info("Validation: reference marker positions from %s", ref_file.name)
    scan_pts = read_scan_markers(ref_file)
    ev = load_json(scene.out_dir / "evidence" / f"evidence_{variant}_{source}.json")
    # only well-determined markers take part: 'located_weak_geometry' positions can be far off
    model_pts = {it["marker"]: np.array(it["position_model"]) for it in ev["items"]
                 if "position_model" in it and it["status"] == "located"}
    weak = sorted(it["marker"] for it in ev["items"] if it["status"] == "located_weak_geometry")
    if weak:
        LOG.info("Validation: markers %s have weak geometry and are left out", weak)
    common = sorted(set(scan_pts) & set(model_pts))
    LOG.info("Validation: %d markers located in the model, %d picked in the scan, %d in common: %s",
             len(model_pts), len(scan_pts), len(common), common)
    if len(common) < 3:
        raise ValueError("At least 3 markers must be both located in the model and picked in the scan")

    A_all = np.array([model_pts[m] for m in common])
    B_all = np.array([scan_pts[m] for m in common])
    # Robust alignment: one badly located marker must not drag the whole alignment away.
    # Every triple of markers proposes an alignment; the one most markers agree with
    # (within outlier_m) wins; markers that disagree are reported as outliers.
    from itertools import combinations as _comb
    best_inl = list(range(len(common)))
    if len(common) >= 4:
        best_n = -1
        for tri in _comb(range(len(common)), 3):
            st, Rt, tt = umeyama(A_all[list(tri)], B_all[list(tri)])
            res = np.linalg.norm(apply(st, Rt, tt, A_all) - B_all, axis=1)
            inl = [i for i in range(len(common)) if res[i] < vc["outlier_m"]]
            if len(inl) > best_n or (len(inl) == best_n and res[inl].sum() < best_cost):
                best_n, best_inl, best_cost = len(inl), inl, res[inl].sum()
        if len(best_inl) < 3:
            best_inl = list(range(len(common)))
    outliers = [common[i] for i in range(len(common)) if i not in best_inl]
    A, B = A_all[best_inl], B_all[best_inl]
    s, R, t = umeyama(A, B)
    outlier_err = {m: float(np.linalg.norm(apply(s, R, t, A_all[i:i + 1])[0] - B_all[i]))
                   for i, m in enumerate(common) if m in outliers}
    if outliers:
        LOG.warning("Validation: markers %s disagree with the others (errors %s cm) - reported as outliers, "
                    "not used for the alignment", outliers, [round(100 * v, 1) for v in outlier_err.values()])
    common_all, common = common, [common[i] for i in best_inl]
    fit_res = np.linalg.norm(apply(s, R, t, A) - B, axis=1)

    # ---- leave-one-out errors --------------------------------------------------------------
    loo = {}
    if len(common) >= 4:
        for i, m in enumerate(common):
            keep = [j for j in range(len(common)) if j != i]
            si, Ri, ti = umeyama(A[keep], B[keep])
            loo[m] = float(np.linalg.norm(apply(si, Ri, ti, A[i:i + 1])[0] - B[i]))
    else:
        LOG.warning("Leave-one-out needs at least 4 common markers - only fit residuals are reported")

    # ---- scale check ---------------------------------------------------------------------------
    est = (ev["summary"].get("scale") or {}).get("metres_per_model_unit")
    samples = ev["summary"].get("scale_samples") or []
    apparent_w = float(np.median([x["width_model"] for x in samples]) * s) if samples else None
    scale = dict(true_m_per_unit=s, estimated_m_per_unit=est,
                 method=(ev["summary"].get("scale") or {}).get("method"),
                 apparent_marker_width_m=round(apparent_w, 4) if apparent_w else None,
                 estimate_error_pct=round(100 * (est - s) / s, 1) if est else None)

    # ---- distances between evidence items -------------------------------------------------------
    pair_rows = []
    if est:
        for a, b in combinations(common, 2):
            d_scan = float(np.linalg.norm(scan_pts[a] - scan_pts[b]))
            d_model = float(np.linalg.norm(model_pts[a] - model_pts[b]) * est)
            pair_rows.append(dict(pair=f"{a}-{b}", scan_m=round(d_scan, 3), photos_m=round(d_model, 3),
                                  error_m=round(d_model - d_scan, 3),
                                  error_pct=round(100 * (d_model - d_scan) / d_scan, 1)))
    pe = np.array([abs(r["error_m"]) for r in pair_rows]) if pair_rows else np.array([])
    pr = np.array([abs(r["error_pct"]) for r in pair_rows]) if pair_rows else np.array([])

    # ---- cloud comparison (and ICP refinement) -----------------------------------------------
    from scipy.spatial import cKDTree
    work = scene.out_dir / "reconstruction" / f"sparse_{variant}"
    model = read_text_model(work / "models_txt" / "0")
    scan_file = scan_clean_file(scene)
    LOG.info("Validation: loading %s ...", scan_file.name)
    scan_xyz = read_ply_xyz(scan_file)
    tree = cKDTree(scan_xyz)
    d_markers_fit, _ = tree.query(apply(s, R, t, model["points_xyz"]), k=1)

    icp = None
    if vc.get("icp_refine", True):
        si, Ri, ti = icp_similarity(model["points_xyz"], tree, scan_xyz, s, R, t)
        if abs(si / s - 1) > vc.get("max_icp_scale_change", 0.10):
            LOG.warning("ICP wanted to change the scale by %+.0f %% - rejected (false optimum); "
                        "keeping the marker alignment", 100 * (si / s - 1))
            si, Ri, ti = s, R, t
        err_icp = {m: float(np.linalg.norm(apply(si, Ri, ti, A[i:i + 1])[0] - B[i])) for i, m in enumerate(common)}
        icp = dict(scale=si, R=Ri.tolist(), t=ti.tolist(),
                   marker_error_m={m: round(v, 4) for m, v in err_icp.items()},
                   marker_error_stats_m=None)
        s_use, R_use, t_use = si, Ri, ti
    else:
        s_use, R_use, t_use = s, R, t
    pts = apply(s_use, R_use, t_use, model["points_xyz"])
    d_pts, _ = tree.query(pts, k=1)
    cams = {Path(n).name: np.array(i["center"]) for n, i in model["images"].items()}
    cam_xyz = apply(s_use, R_use, t_use, np.array(list(cams.values())))
    out_dir = scene.out_dir / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_ply_scalar(out_dir / f"sparse_aligned_{variant}_{source}.ply", pts, d_pts)
    write_ply_scalar(out_dir / f"markers_aligned_{variant}_{source}.ply", apply(s_use, R_use, t_use, A),
                     np.array([loo.get(m, fit_res[i]) for i, m in enumerate(common)]), "loo_error")
    write_ply_scalar(out_dir / f"cameras_aligned_{variant}_{source}.ply", cam_xyz,
                     np.zeros(len(cam_xyz)), "camera")

    def stats(x):
        x = np.asarray(x)
        return dict(n=int(len(x)), mean=round(float(x.mean()), 4), median=round(float(np.median(x)), 4),
                    rmse=round(float(np.sqrt((x ** 2).mean())), 4), p90=round(float(np.percentile(x, 90)), 4),
                    max=round(float(x.max()), 4))

    if icp:
        icp["marker_error_stats_m"] = stats(list(icp["marker_error_m"].values()))
        scale["true_m_per_unit_icp"] = icp["scale"]
        if est:
            scale["estimate_error_pct_vs_icp"] = round(100 * (est - icp["scale"]) / icp["scale"], 1)
    within = {f"within_{int(c * 100)}cm_pct": round(100 * float((d_pts < c).mean()), 1) for c in vc["thresholds_m"]}
    report = dict(
        scene=scene.scene_id, model_variant=variant, id_source=source,
        reference_markers=ref_file.name,
        markers_common=common, markers_outliers=outliers,
        marker_outlier_error_m={m: round(v, 4) for m, v in outlier_err.items()},
        markers_weak_geometry=weak,
        transform_markers=dict(scale=s, R=R.tolist(), t=t.tolist()),
        transform_icp=icp,
        sparse_points_to_scan_markers_only_m=stats(d_markers_fit),
        marker_fit_residual_m={m: round(float(fit_res[i]), 4) for i, m in enumerate(common)},
        marker_loo_error_m={m: round(v, 4) for m, v in loo.items()},
        marker_loo_stats_m=stats(list(loo.values())) if loo else None,
        scale=scale,
        pairwise_distances=pair_rows,
        pairwise_abs_error_m=stats(pe) if len(pe) else None,
        pairwise_abs_error_pct=stats(pr) if len(pr) else None,
        sparse_points_to_scan_m={**stats(d_pts), **within},
        camera_positions_scan_frame={n: c.round(3).tolist() for n, c in zip(cams, cam_xyz)},
    )
    # picking aid: where the reconstruction puts every located marker in the scan frame
    with open(out_dir / f"predicted_marker_positions_{variant}_{source}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["marker", "x", "y", "z"])
        for m, X in sorted(model_pts.items()):
            w.writerow([m, *np.round(apply(s_use, R_use, t_use, X[None])[0], 3)])
    reasons = []
    if len(common) < 3:
        reasons.append("fewer than 3 consistent markers")
    if float(fit_res.mean()) > vc["max_fit_residual_m"]:
        reasons.append(f"marker fit residual {100 * fit_res.mean():.1f} cm")
    if within.get("within_5cm_pct", 100) < vc["min_surface_within_5cm_pct"]:
        reasons.append(f"only {within.get('within_5cm_pct')} % of points within 5 cm of the scan")
    report["reliable"] = not reasons
    report["unreliable_reasons"] = reasons
    if reasons:
        LOG.warning("Validation NOT reliable for this run: %s", "; ".join(reasons))
    out = out_dir / f"validation_{variant}_{source}.json"
    save_json(report, out)

    # ---- console summary --------------------------------------------------------------------
    LOG.info("Alignment on %d markers: true scale %.4f m/unit, fit residual mean %.1f cm",
             len(common), s, 100 * fit_res.mean())
    if loo:
        st = report["marker_loo_stats_m"]
        LOG.info("Marker position error (leave-one-out): mean %.1f cm, median %.1f cm, max %.1f cm",
                 100 * st["mean"], 100 * st["median"], 100 * st["max"])
        for m in common:
            LOG.info("  marker %2d: %.1f cm", m, 100 * loo[m])
    if est:
        LOG.info("Scale from marker width (%s): %.4f m/unit -> %+.1f %% error", scale["method"], est,
                 scale["estimate_error_pct"])
        if apparent_w:
            LOG.info("Apparent marker width in the photos, measured with the true scale: %.1f cm "
                     "(the setting assumes %.1f cm)", 100 * apparent_w, 100 * ec["marker_face_width_m"])
        LOG.info("Distances between evidence items (%d pairs, marker-width scale): "
                 "median error %.1f cm (%.1f %%), max %.1f cm",
                 len(pair_rows), 100 * report["pairwise_abs_error_m"]["median"],
                 report["pairwise_abs_error_pct"]["median"], 100 * report["pairwise_abs_error_m"]["max"])
    if icp:
        st = icp["marker_error_stats_m"]
        LOG.info("After ICP on all sparse points: scale %.4f m/unit; marker position error mean %.1f cm, "
                 "median %.1f cm, max %.1f cm", icp["scale"], 100 * st["mean"], 100 * st["median"], 100 * st["max"])
        for m in common:
            LOG.info("  marker %2d: %.1f cm", m, 100 * icp["marker_error_m"][m])
    sp = report["sparse_points_to_scan_m"]
    LOG.info("Sparse points to scan: median %.1f cm, %s", 100 * sp["median"],
             ", ".join(f"{k.split('_')[1]}: {v} %" for k, v in within.items()))
    LOG.info("Saved %s and PLY files for CloudCompare in %s", out.name, out_dir)
    return report
