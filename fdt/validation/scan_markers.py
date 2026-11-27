"""Module H, part 0: find the evidence markers in the laser scan automatically,
and align the reconstruction to the scan without any manual picking.

Step 1 - marker candidates in the scan (by SHAPE, the scan has no colour)
  A marker is a small tent (~9 cm wide, ~6-7 cm high) standing on a floor or table.
  * the scan is gridded in 1 cm cells; each cell keeps its lowest point
  * the local supporting surface (floor, table top, shelf) of every cell is the
    30th percentile of the lowest points in a 31 x 31 cm window
  * cells rising 3-11.5 cm above their local surface are "raised"
  * raised cells are grouped into blobs; blobs with a marker-sized footprint
    (5-20 cm long, at most 13 cm wide) are marker candidates
  Other small objects (bowl pieces, a spoon, a phone...) also pass this test. That is
  fine: step 2 only keeps candidates where the reconstruction expects a marker.

Step 2 - automatic coarse alignment (no manual picks)
  * level the reconstruction: 'up' from the cameras (photos are held upright),
    the floor as the largest horizontal plane, cameras above it
  * try every pair of reconstructed markers against every pair of scan candidates:
    each gives a 2D similarity (scale, rotation about the vertical, shift);
    count how many reconstructed markers then land on a candidate (3D check);
    hypotheses with implausible scale or camera heights are skipped
  * refine the best one with all its matched markers, then with ICP on all
    sparse points against the scan surface

Step 3 - reference positions
  Each reconstructed marker is moved into the scan with the final alignment; the
  nearest candidate within the search radius becomes its reference position. The
  POSITION comes from the scan points (independent of the photos); the reconstruction
  only says where to look. Errors larger than the search radius cannot be measured
  this way, which is reported. Markers with two candidates in reach are flagged
  'ambiguous' for a visual check.
"""
from __future__ import annotations

import csv
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ..reconstruction.colmap_io import quat_to_R, read_text_model
from ..utils import LOG, load_json, save_json
from .align import apply, icp_similarity, read_ply_struct, read_ply_xyz, scan_clean_file, umeyama, write_ply_scalar


# ---------- step 1: candidates in the scan ------------------------------------------------
def detect_candidates(P: np.ndarray, sc: dict) -> np.ndarray:
    """Return rows [x, y, z, length, width, height] of marker-sized raised blobs."""
    P = P[P[:, 2] < sc["max_height_m"]]
    lo, hi = np.percentile(P[:, :2], [0.5, 99.5], axis=0)          # drop stray far points
    P = P[np.all((P[:, :2] >= lo) & (P[:, :2] <= hi), axis=1)]
    cell = sc["cell_m"]
    mn = np.floor(P[:, :2].min(0) / cell) * cell
    ij = np.floor((P[:, :2] - mn) / cell).astype(int)
    H, W = ij.max(0) + 1
    lin = ij[:, 0] * W + ij[:, 1]
    zmin = np.full(H * W, 10.0)
    np.minimum.at(zmin, lin, P[:, 2])
    zmin = zmin.reshape(H, W)
    win = int(round(sc["surface_window_m"] / cell)) | 1
    base = ndimage.percentile_filter(zmin, sc["surface_percentile"], size=win)
    h = P[:, 2] - base.reshape(-1)[lin]
    hmax = np.zeros(H * W)
    np.maximum.at(hmax, lin, np.where((h > 0) & (h < 0.5), h, 0))
    hmax = hmax.reshape(H, W)
    raised = (hmax > sc["min_rise_m"]) & (hmax < sc["max_rise_m"])
    lab, _ = ndimage.label(raised, structure=np.ones((3, 3)))
    out = []
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == k
        n = int(m.sum())
        if not sc["min_cells"] <= n <= sc["max_cells"]:
            continue
        ys, xs = np.nonzero(m)
        pts = np.column_stack([ys, xs]).astype(float) * cell
        c = pts - pts.mean(0)
        _, evec = np.linalg.eigh(np.cov(c.T))
        proj = c @ evec
        L, Wd = np.ptp(proj[:, 1]) + cell, np.ptp(proj[:, 0]) + cell
        top = float(hmax[sl][m].max())
        if not (sc["min_length_m"] <= L <= sc["max_length_m"] and Wd <= sc["max_width_m"]
                and sc["min_top_m"] <= top <= sc["max_rise_m"]):
            continue
        out.append([(ys.mean() + sl[0].start) * cell + mn[0] + cell / 2,
                    (xs.mean() + sl[1].start) * cell + mn[1] + cell / 2,
                    float(base[sl][m].mean()) + top / 2, L, Wd, top])
    return np.array(out).reshape(-1, 6)


def detect_colour_candidates(arr: np.ndarray, sc: dict) -> np.ndarray:
    """Marker candidates from a COLOUR scan: clusters of bright yellow points.
    Rows [x, y, z, length, width, height] like detect_candidates()."""
    import cv2
    cc = sc["colour"]
    keep = arr["z"] < sc["max_height_m"]
    a = arr[keep]
    rgb = np.column_stack([a["red"], a["green"], a["blue"]]).astype(np.uint8)
    hsv = cv2.cvtColor(rgb[:, None, :][:, :, ::-1], cv2.COLOR_BGR2HSV)[:, 0, :]
    yel = ((hsv[:, 0] >= cc["hue_min"]) & (hsv[:, 0] <= cc["hue_max"]) &
           (hsv[:, 1] >= cc["sat_min"]) & (hsv[:, 2] >= cc["val_min"]))
    P = np.column_stack([a["x"], a["y"], a["z"]]).astype(np.float64)[yel]
    if len(P) == 0:
        return np.zeros((0, 6))
    cell = cc["cluster_cell_m"]
    # Sparse clustering: only occupied 1 cm voxels are stored (a dense 3D grid over a large or
    # exterior scan can need tens of GB). Neighbouring voxels (26-neighbourhood) are joined.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    vox = np.floor(P / cell).astype(np.int64)
    uniq, inv = np.unique(vox, axis=0, return_inverse=True)
    inv = inv.ravel()
    tree = cKDTree(uniq.astype(np.float64))
    pairs = tree.query_pairs(r=1.75, output_type="ndarray")      # sqrt(3) = diagonal neighbour
    m = len(uniq)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(m, m)) if len(pairs) \
        else coo_matrix((m, m))
    n, vlab = connected_components(graph, directed=False)
    pl = vlab[inv] + 1
    out = []
    order = np.argsort(pl, kind="stable")                         # group points by cluster once
    bounds = np.flatnonzero(np.diff(pl[order])) + 1
    for idx in np.split(order, bounds):
        if len(idx) < cc["min_points"]:
            continue
        Q = P[idx]
        ext = np.ptp(Q, axis=0)
        horiz = np.sort(ext[:2])
        if not (cc["min_size_m"] <= max(horiz[1], ext[2]) <= cc["max_size_m"]):
            continue
        c = Q.mean(0)
        out.append([c[0], c[1], c[2], horiz[1], horiz[0], ext[2]])
    return np.array(out).reshape(-1, 6)


# ---------- step 2: levelling and coarse alignment ---------------------------------------------
def _frame_from_normal(nrm, c):
    e1 = np.cross(nrm, [1.0, 0, 0])
    if np.linalg.norm(e1) < 0.1:
        e1 = np.cross(nrm, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(nrm, e1)
    return np.vstack([e1, e2, nrm]), c


def level_from_markers(M: np.ndarray, centers: np.ndarray, up: np.ndarray, tol: float, sc: dict):
    """Floor plane through the located markers: most markers stand on the floor, so the plane
    containing the most markers (cameras above it, roughly horizontal) is the floor.
    More robust than sparse points when the floor itself has little texture."""
    best = None
    for i, j, k in combinations(range(len(M)), 3):
        nrm = np.cross(M[j] - M[i], M[k] - M[i])
        if np.linalg.norm(nrm) < 1e-12:
            continue
        nrm /= np.linalg.norm(nrm)
        if nrm @ up < 0:
            nrm = -nrm
        if nrm @ up < np.cos(np.radians(sc["max_floor_tilt_deg"])):
            continue
        d = (M - M[i]) @ nrm
        if np.median((centers - M[i]) @ nrm) <= 0:
            continue
        inl = np.abs(d) < tol
        key = (int(inl.sum()), -float(np.abs(d[inl]).mean()))
        if best is None or key > best[0]:
            best = (key, inl)
    if best is None or best[0][0] < 4:
        return None
    inl = best[1]
    c = M[inl].mean(0)
    _, _, Vt = np.linalg.svd(M[inl] - c)
    nrm = Vt[2] if Vt[2] @ up > 0 else -Vt[2]
    Rl, c = _frame_from_normal(nrm, c)
    return Rl, c, int(inl.sum())


def level_frame(model: dict, sc: dict):
    """Rotation + offset that make the reconstruction's floor horizontal at height 0."""
    ups, centers = [], []
    for img in model["images"].values():
        R = quat_to_R(*img["qvec"])
        ups.append(R.T @ np.array([0.0, -1.0, 0.0]))                # image 'up' in the model
        centers.append(np.array(img["center"]))
    up = np.mean(ups, 0)
    up /= np.linalg.norm(up)
    centers = np.array(centers)
    X = model["points_xyz"]
    rng = np.random.default_rng(0)
    best = None
    scale_ref = np.median(np.linalg.norm(X - np.median(X, 0), axis=1))
    tol = sc.get("floor_tol_frac", 0.015) * scale_ref
    for _ in range(3000):                                            # RANSAC: horizontal planes only
        p = X[rng.choice(len(X), 3, replace=False)]
        nrm = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(nrm) < 1e-12:
            continue
        nrm /= np.linalg.norm(nrm)
        if nrm @ up < 0:
            nrm = -nrm
        if nrm @ up < np.cos(np.radians(sc["max_floor_tilt_deg"])):
            continue
        d = (X - p[0]) @ nrm
        if np.median((centers - p[0]) @ nrm) <= 0:                   # cameras must be above the floor
            continue
        # the floor is the LOWEST large horizontal plane: penalise planes with many points below
        score = int((np.abs(d) < tol).sum()) - int((d < -5 * tol).sum())
        if best is None or score > best[0]:
            best = (score, nrm, p[0])
    if best is None:
        raise RuntimeError("Could not find a floor plane in the reconstruction")
    _, nrm, p0 = best
    inl = np.abs((X - p0) @ nrm) < tol
    c = X[inl].mean(0)
    U, S, Vt = np.linalg.svd(X[inl] - c)
    nrm2 = Vt[2] if Vt[2] @ nrm > 0 else -Vt[2]                      # least-squares refinement
    e1 = np.cross(nrm2, [1.0, 0, 0])
    if np.linalg.norm(e1) < 0.1:
        e1 = np.cross(nrm2, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(nrm2, e1)
    Rl = np.vstack([e1, e2, nrm2])                                   # model -> level frame
    return Rl, c, int(inl.sum())


def coarse_align(M_lvl: np.ndarray, cam_h: np.ndarray, C: np.ndarray, s_est: float | None, sc: dict,
                 keep: int = 60) -> list:
    """Candidate 2D similarities (+ vertical scale) mapping levelled model markers onto scan candidates.
    Returns the best `keep` hypotheses as (n_matched, cost, s, R2, t2), best first."""
    tree = cKDTree(C[:, :3])
    r = sc["coarse_match_radius_m"]
    s_lo, s_hi = (s_est * sc["scale_search"][0], s_est * sc["scale_search"][1]) if s_est else (1e-3, 1e3)
    hyps = []
    for i, j in combinations(range(len(M_lvl)), 2):
        dm = M_lvl[j, :2] - M_lvl[i, :2]
        lm = np.linalg.norm(dm)
        if lm < 1e-9:
            continue
        for a, b in permutations(range(len(C)), 2):
            dc = C[b, :2] - C[a, :2]
            s = np.linalg.norm(dc) / lm
            if not s_lo <= s <= s_hi:
                continue
            if abs(s * (M_lvl[j, 2] - M_lvl[i, 2]) - (C[b, 2] - C[a, 2])) > 0.15:
                continue                                              # heights must agree
            hcam = np.median(cam_h) * s
            if not sc["camera_height_m"][0] <= hcam <= sc["camera_height_m"][1]:
                continue
            ang = np.arctan2(dc[1], dc[0]) - np.arctan2(dm[1], dm[0])
            ca, sa = np.cos(ang), np.sin(ang)
            R2 = np.array([[ca, -sa], [sa, ca]])
            t2 = C[a, :2] - s * R2 @ M_lvl[i, :2]
            P = np.column_stack([(s * (R2 @ M_lvl[:, :2].T)).T + t2, s * M_lvl[:, 2]])
            d, _ = tree.query(P, k=1)
            hyps.append((int((d < r).sum()), float(np.minimum(d, r).sum()), s, R2, t2))
    hyps.sort(key=lambda h: (-h[0], h[1]))
    return hyps[:keep]


def surface_agreement(X: np.ndarray, scan_tree, s, R, t, tol: float) -> float:
    """Share of reconstructed points that land within `tol` of the scan surface."""
    d, _ = scan_tree.query(apply(s, R, t, X), k=1)
    return float((d < tol).mean())


def level_model(model: dict, located: dict, s_est: float | None, sc: dict):
    """Best available levelling of a reconstruction: floor through the markers if at least four
    markers share a horizontal plane, otherwise the largest low horizontal plane of the points.
    Returns (Rl, c0, source): level coordinates are Rl @ (X - c0), floor at height 0."""
    ups = [quat_to_R(*i["qvec"]).T @ np.array([0.0, -1.0, 0.0]) for i in model["images"].values()]
    up = np.mean(ups, 0) / np.linalg.norm(np.mean(ups, 0))
    centers = np.array([i["center"] for i in model["images"].values()])
    if s_est and len(located) >= 4:
        lv = level_from_markers(np.array(list(located.values())), centers, up,
                                sc["marker_floor_tol_m"] / s_est, sc)
        if lv is not None:
            return lv[0], lv[1], "markers"
    Rl, c0, _ = level_frame(model, sc)
    return Rl, c0, "points"


# ---------- main ------------------------------------------------------------------------------
def find_scan_markers(scene, variant: str | None = None, source: str | None = None) -> dict:
    sc = scene.cfg["validation"]["scan_markers"]
    ec = scene.cfg["evidence"]
    variant = variant or ec["model_variant"]
    source = source or ec["id_source"]
    ev = load_json(scene.out_dir / "evidence" / f"evidence_{variant}_{source}.json")
    located = {it["marker"]: np.array(it["position_model"]) for it in ev["items"]
               if "position_model" in it and it["status"] == "located"}
    if len(located) < 3:
        raise ValueError("At least 3 markers must be located in the reconstruction (run the evidence step)")
    model = read_text_model(scene.out_dir / "reconstruction" / f"sparse_{variant}" / "models_txt" / "0")
    scan_path = scan_clean_file(scene)
    LOG.info("Scan markers: using %s", scan_path.name)
    arr = read_ply_struct(scan_path)
    scan = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)

    source_mode = sc.get("candidate_source", "auto")
    has_colour = all(c in arr.dtype.names for c in ("red", "green", "blue"))
    C, cand_src = None, None
    if source_mode in ("auto", "colour") and has_colour:
        LOG.info("Scan markers: searching yellow marker-coloured clusters in the colour scan ...")
        C = detect_colour_candidates(arr, sc)
        cand_src = "colour"
        LOG.info("Scan markers: %d yellow candidates", len(C))
        if len(C) < 3 and source_mode == "auto":
            C = None
    if C is None:
        if source_mode == "colour":
            raise RuntimeError("No colour in this scan (or < 3 yellow candidates) - cannot use candidate_source: colour")
        LOG.info("Scan markers: searching marker-shaped objects in the scan ...")
        C = detect_candidates(scan, sc)
        cand_src = "shape"
        LOG.info("Scan markers: %d marker-sized candidates", len(C))

    ids = sorted(located)
    s_est = (ev["summary"].get("scale") or {}).get("metres_per_model_unit")
    ups = [quat_to_R(*i["qvec"]).T @ np.array([0.0, -1.0, 0.0]) for i in model["images"].values()]
    up = np.mean(ups, 0) / np.linalg.norm(np.mean(ups, 0))
    centers = np.array([i["center"] for i in model["images"].values()])
    frames = []
    if s_est:
        lv = level_from_markers(np.array([located[m] for m in ids]), centers, up,
                                sc["marker_floor_tol_m"] / s_est, sc)
        if lv is not None:
            frames.append(("markers",) + lv)
    try:
        frames.append(("points",) + level_frame(model, sc))
    except RuntimeError as exc:
        LOG.warning("Scan markers: %s", exc)
    if not frames:
        raise RuntimeError("Could not level the reconstruction (no floor plane found)")

    scan_sub = scan[::max(1, len(scan) // 400000)]
    scan_tree = cKDTree(scan_sub)
    X = model["points_xyz"]
    cam_all = np.array([i["center"] for i in model["images"].values()])

    def compose(Rl, c0, s2, R2, t2):
        R3 = np.eye(3)
        R3[:2, :2] = R2
        return s2, R3 @ Rl, np.append(t2, 0.0) - s2 * (R3 @ Rl @ c0)

    # Many wrong hypotheses can match a few markers by chance (55 candidates!). Each promising
    # hypothesis gets a short ICP (scale change limited), and the deciding test is whether the
    # WHOLE reconstruction then lies on the scan surface. The short ICP also corrects a slightly
    # tilted floor estimate.
    scored = []
    for name, Rl, c0, n_floor in frames:
        to_lvl = lambda Y, Rl=Rl, c0=c0: (Rl @ (np.atleast_2d(Y) - c0).T).T
        M_lvl = to_lvl(np.array([located[m] for m in ids]))
        cam_h = to_lvl(cam_all)[:, 2]
        LOG.info("Scan markers: floor from %s (%d items); coarse alignment over %d x %d pairs ...",
                 name, n_floor, len(ids) * (len(ids) - 1) // 2, len(C) * (len(C) - 1))
        hyps = coarse_align(M_lvl, cam_h, C, s_est, sc, keep=sc["hypotheses_checked"])
        for h in hyps:
            if h[0] < 3:
                continue
            s_, R_, t_ = compose(Rl, c0, *h[2:])
            s_i, R_i, t_i = icp_similarity(X, scan_tree, scan_sub, s_, R_, t_, trims=(0.30, 0.15, 0.08),
                                           iters_per_trim=5)
            if abs(s_i / s_ - 1) > sc["max_scale_change"]:
                s_i, R_i, t_i = s_, R_, t_
            scored.append((surface_agreement(X, scan_tree, s_i, R_i, t_i, sc["surface_tol_m"]),
                           h[0], name, (s_i, R_i, t_i)))
    if not scored:
        raise RuntimeError("Automatic alignment failed: fewer than 3 markers matched a scan candidate. "
                           "Use manual picks (annotations/scan_markers.csv) for this scene.")
    scored.sort(key=lambda x: (-x[0], -x[1]))
    agree, n_in, floor_src, (s, R, t) = scored[0]
    s_coarse = s
    LOG.info("Scan markers: best of %d hypotheses (floor from %s) matches %d of %d markers, "
             "%.0f %% of points on the scan surface (scale %.4f m/unit)",
             len(scored), floor_src, n_in, len(ids), 100 * agree, s)

    # refine on matched markers, then ICP - the scale may only change a little, because a
    # free-scale ICP can 'shrink' the model into a dense part of the scan (a false optimum)
    P = apply(s, R, t, np.array([located[m] for m in ids]))
    tree_c = cKDTree(C[:, :3])
    d, k = tree_c.query(P, k=1)
    use = d < sc["coarse_match_radius_m"]
    if use.sum() >= 3:
        s1, R1, t1 = umeyama(np.array([located[m] for m in ids])[use], C[k[use], :3])
        if abs(s1 / s - 1) <= sc["max_scale_change"]:
            s, R, t = s1, R1, t1
    s_i, R_i, t_i = icp_similarity(X, scan_tree, scan_sub, s, R, t)
    if abs(s_i / s - 1) <= sc["max_scale_change"]:
        s, R, t = s_i, R_i, t_i
    else:
        LOG.warning("Scan markers: ICP wanted to change the scale by %+.0f %% - rejected, keeping %.4f",
                    100 * (s_i / s - 1), s)
    agree_final = surface_agreement(X, scan_tree, s, R, t, sc["surface_tol_m"])
    reliable = agree_final >= sc["min_surface_agreement"]
    if not reliable:
        LOG.warning("Scan markers: only %.0f %% of reconstructed points lie on the scan surface - the automatic "
                    "alignment is NOT reliable for this model. Check visually or use manual picks.",
                    100 * agree_final)

    # reference positions
    P = apply(s, R, t, np.array([located[m] for m in ids]))
    rad = sc["search_radius_m"]
    rows, report_rows = [], []
    for m, p in zip(ids, P):
        dd = np.linalg.norm(C[:, :3] - p, axis=1)
        order = np.argsort(dd)
        near = [o for o in order[:3] if dd[o] < rad]
        if not near:
            status = "not_found"
        elif len(near) > 1 and dd[near[1]] - dd[near[0]] < sc["ambiguity_margin_m"]:
            status = "ambiguous"
        else:
            status = "found"
        rec = dict(marker=m, status=status, predicted=p.round(3).tolist(),
                   distance_to_candidate_m=round(float(dd[near[0]]), 3) if near else None)
        if near:
            cnd = C[near[0]]
            rec["scan_position"] = cnd[:3].round(4).tolist()
            rec["candidate_size_m"] = cnd[3:].round(3).tolist()
            if status == "found" and reliable:
                rows.append([m, *cnd[:3].round(4)])
        report_rows.append(rec)

    ann_dir = scene.data_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    out_csv = ann_dir / "scan_markers_auto.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["marker", "x", "y", "z"])
        w.writerows(rows)
    out_dir = scene.out_dir / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_ply_scalar(out_dir / "scan_marker_candidates.ply", C[:, :3], C[:, 5], "height")
    report = dict(variant=variant, id_source=source, n_candidates=len(C), candidate_source=cand_src,
                  coarse_inliers=n_in,
                  coarse_scale=s_coarse, surface_agreement=round(agree_final, 3), alignment_reliable=reliable,
                  transform=dict(scale=s, R=R.tolist(), t=t.tolist()), search_radius_m=rad,
                  markers=report_rows,
                  note=("Reference positions come from scan points (marker-shaped blobs). The reconstruction "
                        "only defines where to search; errors larger than search_radius_m cannot be measured."))
    save_json(report, out_dir / "scan_markers_auto.json")

    LOG.info("Scan markers: final alignment scale %.4f m/unit", s)
    for r_ in report_rows:
        LOG.info("  marker %2d: %-10s %s", r_["marker"], r_["status"],
                 f"{100 * r_['distance_to_candidate_m']:.1f} cm from prediction" if r_["distance_to_candidate_m"]
                 is not None else "")
    LOG.info("Scan markers: %d found -> %s (candidates for viewing: %s)",
             len(rows), out_csv, out_dir / "scan_marker_candidates.ply")
    return report
