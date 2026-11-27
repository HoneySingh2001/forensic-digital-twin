"""Module C, part 1: learned feature extraction and matching for COLMAP.

Classic SIFT fails on our close-ups: a small patch of plain surface, seen at a very
different scale and angle from the overview photos. Learned features are trained on
exactly such hard pairs:

  SuperPoint / ALIKED / DISK  - neural networks that detect keypoints and describe them
  LightGlue                   - a neural matcher that decides which keypoints in two photos
                                correspond, using the context of all keypoints together

How the result reaches COLMAP (no COLMAP database internals involved):
  1. keypoints of every photo are written as COLMAP text feature files
     (COLMAP needs 128 descriptor values per keypoint; we write zeros, because
     COLMAP will not do any matching itself - it receives our matches)
  2. matches of every photo pair are written to one text file
  3. 'feature_importer' and 'matches_importer' load them; COLMAP then checks every
     pair geometrically (RANSAC) exactly as it does for its own SIFT matches,
     so wrong learned matches are still rejected
  4. the normal COLMAP mapper reconstructs the scene

Requires:  pip install torch  and  pip install git+https://github.com/cvg/LightGlue.git
Note: SuperPoint's weights are licensed for non-commercial research use (fine for a
thesis). ALIKED and DISK can be chosen instead in the config.
"""
from __future__ import annotations

import time
from itertools import combinations
from pathlib import Path

import numpy as np

from ..utils import LOG


def _load_models(extractor: str, max_keypoints: int, device: str):
    try:
        import torch  # noqa: F401
        from lightglue import ALIKED, DISK, LightGlue, SuperPoint
    except ImportError as exc:
        raise ImportError("Learned matching needs PyTorch and LightGlue:\n"
                          "  pip install torch\n"
                          "  pip install git+https://github.com/cvg/LightGlue.git") from exc
    cls = {"superpoint": SuperPoint, "aliked": ALIKED, "disk": DISK}[extractor]
    ext = cls(max_num_keypoints=max_keypoints).eval().to(device)
    matcher = LightGlue(features=extractor).eval().to(device)
    return ext, matcher


def _drop_keypoints(f: dict, keep) -> dict:
    """Keep only the selected keypoints in a LightGlue feature dict (batch size 1)."""
    import torch
    n = f["keypoints"].shape[1]
    idx = torch.as_tensor(np.nonzero(keep)[0], device=f["keypoints"].device)
    return {k: (v.index_select(1, idx) if torch.is_tensor(v) and v.dim() >= 2 and v.shape[1] == n
                and k != "image_size" else v) for k, v in f.items()}


def extract_and_match(names: list[str], img_dir: Path, work: Path, lm: dict,
                      markers: dict | None = None, dilate_frac: float = 0.15,
                      cache_dir: Path | None = None) -> dict:
    """Run learned extraction and matching. Writes COLMAP text files into work/.

    names:   COLMAP image names relative to img_dir, e.g. 'cam0/IMG_x.jpg'
    markers: optional {photo file name: [marker dicts in full-resolution pixels]}.
             Keypoints on (and just around) a marker are dropped, so photos can only be
             linked through real scene content - all markers look alike and otherwise
             create false matches between photos of different places.
    Returns timing and match statistics.
    """
    from ..analysis.markers import marker_mask
    import json
    import shutil

    # Learned features and matches are deterministic for the same photos and settings, so
    # repeated runs (different COLMAP seeds) reuse them instead of spending ~10 minutes again.
    if cache_dir is not None and (cache_dir / "stats.json").is_file():
        LOG.info("Learned matching: reusing cached features and matches from %s", cache_dir.name)
        stats = json.loads((cache_dir / "stats.json").read_text(encoding="utf-8"))
        return dict(stats, feature_dir=cache_dir / "learned_features",
                    match_file=cache_dir / "learned_matches.txt", from_cache=True)
    if cache_dir is not None:
        work = cache_dir
        work.mkdir(parents=True, exist_ok=True)
    import torch
    from lightglue.utils import load_image, rbd

    torch.set_num_threads(lm.get("num_threads", 4))
    device = "cuda" if lm.get("device", "auto") == "auto" and torch.cuda.is_available() else \
        (lm["device"] if lm.get("device", "auto") != "auto" else "cpu")
    ext, matcher = _load_models(lm["extractor"], lm["max_keypoints"], device)
    LOG.info("Learned matching: %s + LightGlue on %s, photos resized to %d px",
             lm["extractor"], device, lm["resize"])

    feat_dir = work / "learned_features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    feats, removed = {}, []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for k, name in enumerate(names, 1):
            img = load_image(img_dir / name)                  # 3 x H x W, values 0..1
            h, w = img.shape[-2:]
            s = lm["resize"] / max(h, w)
            small = torch.nn.functional.interpolate(img[None], scale_factor=s, mode="area")[0] \
                if s < 1 else img
            f = ext.extract(small.to(device))
            kp = rbd(f)["keypoints"].cpu().numpy()
            scale = (w / small.shape[-1], h / small.shape[-2])
            n_before = len(kp)
            mk = (markers or {}).get(Path(name).name)
            if mk:
                sm = [dict(m, hull=[[x / scale[0], y / scale[1]] for x, y in m["hull"]],
                           bbox=[m["bbox"][0] / scale[0], m["bbox"][1] / scale[1],
                                 m["bbox"][2] / scale[0], m["bbox"][3] / scale[1]]) for m in mk]
                mask = marker_mask((small.shape[-2], small.shape[-1]), sm, dilate_frac)
                xi = np.clip(kp[:, 0].round().astype(int), 0, mask.shape[1] - 1)
                yi = np.clip(kp[:, 1].round().astype(int), 0, mask.shape[0] - 1)
                keep = mask[yi, xi] == 0
                f = _drop_keypoints(f, keep)
                kp = kp[keep]
            removed.append(n_before - len(kp))
            # resized pixel centres -> original pixels, in COLMAP's convention
            # (centre of the top-left pixel is (0.5, 0.5))
            kp_colmap = (kp + 0.5) * np.array(scale)
            feats[name] = dict(lg=f, kp=kp_colmap)
            out = feat_dir / f"{name}.txt"
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w") as fh:
                fh.write(f"{len(kp_colmap)} 128\n")
                zeros = " ".join(["0"] * 128)
                for x, y in kp_colmap:
                    fh.write(f"{x:.3f} {y:.3f} 1 0 {zeros}\n")
            LOG.info("  features %d/%d: %s (%d keypoints, %d on markers removed)",
                     k, len(names), name, len(kp_colmap), removed[-1])
    t_feat = time.perf_counter() - t0

    pairs = list(combinations(names, 2))
    match_file = work / "learned_matches.txt"
    counts = []
    t0 = time.perf_counter()
    with torch.inference_mode(), open(match_file, "w") as fh:
        for k, (a, b) in enumerate(pairs, 1):
            res = rbd(matcher({"image0": feats[a]["lg"], "image1": feats[b]["lg"]}))
            m = res["matches"].cpu().numpy()
            if "scores" in res:
                m = m[res["scores"].cpu().numpy() >= lm["min_match_score"]]
            counts.append(len(m))
            if len(m) >= lm["min_matches_per_pair"]:
                fh.write(f"{a} {b}\n")
                np.savetxt(fh, m, fmt="%d")
                fh.write("\n")
            if k % 25 == 0 or k == len(pairs):
                LOG.info("  matched %d/%d pairs", k, len(pairs))
    t_match = time.perf_counter() - t0

    c = np.array(counts)
    result = dict(features_s=round(t_feat, 1), matching_s=round(t_match, 1),
                feature_dir=feat_dir, match_file=match_file, n_pairs=len(pairs),
                pairs_written=int((c >= lm["min_matches_per_pair"]).sum()),
                median_matches_per_pair=float(np.median(c)) if len(c) else 0.0,
                keypoints_per_photo=int(np.median([len(v["kp"]) for v in feats.values()])),
                marker_masking=markers is not None,
                keypoints_removed_on_markers=int(sum(removed)))
    if cache_dir is not None:
        (cache_dir / "stats.json").write_text(json.dumps(
            {k: v for k, v in result.items() if k not in ("feature_dir", "match_file")}), encoding="utf-8")
    return result
