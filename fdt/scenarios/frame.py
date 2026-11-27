"""The scene frame shared by the viewer, the scene graph, the room annotation and the paths:
metres, floor at height 0, scale from the evidence markers (no laser scan involved).

scene_frame()   model -> scene frame transform for one reconstruction run
scan_in_frame() the laser scan moved into the same frame (validation alignment). Used only
                as a stand-in for a dense photo reconstruction when building the floor map,
                and always labelled as such.
"""
from __future__ import annotations

import numpy as np

from ..reconstruction.colmap_io import read_text_model
from ..utils import load_json
from ..validation.align import read_ply_struct, scan_clean_file
from ..validation.scan_markers import level_model


def scene_frame(scene, variant: str, ids: str) -> dict:
    ev = load_json(scene.out_dir / "evidence" / f"evidence_{variant}_{ids}.json")
    model = read_text_model(scene.out_dir / "reconstruction" / f"sparse_{variant}" / "models_txt" / "0")
    scale = (ev["summary"].get("scale") or {}).get("metres_per_model_unit")
    if not scale:
        raise ValueError("No metric scale for this run (no located marker)")
    located = {it["marker"]: np.array(it["position_model"]) for it in ev["items"] if "position_model" in it}
    Rl, c0, src = level_model(model, located, scale, scene.cfg["validation"]["scan_markers"])

    def T(X):
        return scale * (Rl @ (np.atleast_2d(X) - c0).T).T

    return dict(T=T, scale=scale, Rl=Rl, c0=c0, levelled_from=src, model=model, evidence=ev,
                variant=variant, ids=ids)


def scan_in_frame(scene, fr: dict, max_height: float = 2.2) -> np.ndarray | None:
    """Laser-scan points (N x 3) in the scene frame, or None if there is no validation alignment."""
    vfile = scene.out_dir / "validation" / f"validation_{fr['variant']}_{fr['ids']}.json"
    if not vfile.is_file():
        return None
    tr = load_json(vfile)["transform_markers"]
    sv, Rv, tv = tr["scale"], np.array(tr["R"]), np.array(tr["t"])
    arr = read_ply_struct(scan_clean_file(scene))
    Y = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
    Xm = (Rv.T @ (Y - tv).T).T / sv                                   # scan -> model
    P = fr["T"](Xm)                                                     # model -> scene frame
    return P[(P[:, 2] > -0.3) & (P[:, 2] < max_height)]
