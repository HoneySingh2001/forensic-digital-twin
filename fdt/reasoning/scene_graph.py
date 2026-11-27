"""Part 1, step 4: the scene graph - facts + 3D positions -> spatial relations.

Nodes   every exhibit (type and attributes from facts.json; position if it was located)
Edges   for every pair of located exhibits: horizontal and 3D distance, height difference,
        and a relation label (near / close / far)
Groups  exhibits that lie together (chains of 'near' pairs), e.g. a cluster of cartridge cases
Body    distance of every located exhibit to the body (if the body was located)
Levels  height above the floor: floor / furniture surface / high
Text    a factual description generated from the graph (no interpretation, only measurements)

Positions are in the same frame as the viewer: metres, floor at height 0, scale from the
markers only (no laser scan) - exactly what an investigator would have.
Exhibits that were not located keep their facts but have no position; every relation to
them is 'unknown' rather than guessed.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np

from ..reconstruction.colmap_io import read_text_model
from ..utils import LOG, load_json, save_json
from ..validation.scan_markers import level_model

TYPE_WORDS = {
    "body": "body", "firearm": "firearm", "ammunition": "ammunition", "sharp_instrument": "sharp instrument",
    "written_message": "written message", "drug_or_medication": "drug/medication", "chemical": "chemical",
    "ligature_restraint": "ligature/restraint", "injury": "injury", "impression": "impression",
    "sexual_context": "sexual-context item", "identity_document": "identity document", "valuables": "valuables",
    "clothing": "clothing", "tool": "tool", "household_item": "household item",
    "biological_trace": "biological trace", "negative_finding": "negative finding", "unknown": "unclassified item",
}


def _ids_for(scene) -> str:
    return "gt" if (scene.scene_cfg.get("annotations") or {}).get("marker_ids") else "ocr"


def _find_run(scene, rc: dict, ids: str) -> str | None:
    for run in rc["evidence_runs"]:
        if (scene.out_dir / "evidence" / f"evidence_{run}_{ids}.json").is_file():
            return run
    return None


def _level(height: float, rc: dict) -> str:
    if height < rc["floor_max_m"]:
        return "floor"
    if height < rc["surface_max_m"]:
        return "furniture_surface"
    return "high"


def _relation(d: float, rc: dict) -> str:
    return "near" if d < rc["near_m"] else ("close" if d < rc["close_m"] else "far")


def _short(f: dict) -> str:
    """'4x ammunition (case, 5.56 mm)' style label for the text."""
    a = f["attributes"]
    bits = [a[k] for k in ("ammo_kind", "calibre", "firearm_class", "substance", "paraphernalia",
                           "message_type", "condition") if k in a]
    if a.get("reddish_trace"):
        bits.append("reddish trace")
    return TYPE_WORDS.get(f["type"], f["type"]) + (f" ({', '.join(map(str, bits))})" if bits else "")


def build_scene_graph(scene) -> dict:
    rc = scene.cfg["reasoning"]
    facts = load_json(scene.out("reasoning", "facts.json"))["facts"]
    ids = _ids_for(scene)
    run = _find_run(scene, rc, ids)

    pos = {}
    status = {f["marker"]: "no_reconstruction" for f in facts}
    frame = None
    if run:
        ev = load_json(scene.out_dir / "evidence" / f"evidence_{run}_{ids}.json")
        scale = (ev["summary"].get("scale") or {}).get("metres_per_model_unit")
        status.update({it["marker"]: it["status"] for it in ev["items"]})
        located = {it["marker"]: np.array(it["position_model"]) for it in ev["items"] if "position_model" in it}
        if scale and located:
            model = read_text_model(scene.out_dir / "reconstruction" / f"sparse_{run}" / "models_txt" / "0")
            Rl, c0, src = level_model(model, located, scale, scene.cfg["validation"]["scan_markers"])
            for mk, X in located.items():
                pos[mk] = (scale * (Rl @ (X - c0))).tolist()
            frame = dict(run=run, ids=ids, levelled_from=src, metres_per_model_unit=scale)

    # ---- nodes -----------------------------------------------------------------------------
    nodes = []
    for f in facts:
        p = pos.get(f["marker"])
        node = dict(marker=f["marker"], type=f["type"], secondary_types=f["secondary_types"],
                    attributes=f["attributes"], inferred=f["inferred"], status=status.get(f["marker"]),
                    position_m=[round(v, 3) for v in p] if p else None)
        if p:
            node["height_m"] = round(p[2], 3)
            node["level"] = _level(p[2], rc)
        nodes.append(node)
    by_marker = {n["marker"]: n for n in nodes}

    # ---- edges between located exhibits ----------------------------------------------------
    edges = []
    for a, b in combinations(sorted(pos), 2):
        pa, pb = np.array(pos[a]), np.array(pos[b])
        dh = float(np.hypot(*(pa[:2] - pb[:2])))
        d3 = float(np.linalg.norm(pa - pb))
        # the label uses the 3D distance: a plate on the table is not 'near' a bowl on the floor below
        edges.append(dict(a=a, b=b, horizontal_m=round(dh, 3), distance_m=round(d3, 3),
                          height_diff_m=round(float(pb[2] - pa[2]), 3), relation=_relation(d3, rc)))

    # ---- groups: chains of 'near' pairs (union-find) ---------------------------------------
    parent = {m: m for m in pos}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in edges:
        if e["relation"] == "near":
            parent[root(e["a"])] = root(e["b"])
    groups = {}
    for m in pos:
        groups.setdefault(root(m), []).append(m)
    groups = [sorted(g) for g in groups.values() if len(g) > 1]
    group_info = []
    for g in sorted(groups, key=lambda g: -len(g)):
        P = np.array([pos[m] for m in g])
        group_info.append(dict(markers=g, types=sorted({by_marker[m]["type"] for m in g}),
                               centre_m=P.mean(0).round(3).tolist(),
                               extent_m=round(float(np.ptp(P[:, :2], axis=0).max()), 3)))

    # ---- relations to the body -----------------------------------------------------------------
    bodies = [n for n in nodes if n["type"] == "body"]
    body = next((b for b in bodies if b["position_m"]), None)
    to_body = []
    if body:
        pb = np.array(body["position_m"])
        for n in nodes:
            if n is body:
                continue
            if n["position_m"]:
                d = float(np.hypot(*(np.array(n["position_m"])[:2] - pb[:2])))
                to_body.append(dict(marker=n["marker"], type=n["type"], horizontal_m=round(d, 3),
                                    relation=_relation(d, rc)))
            else:
                to_body.append(dict(marker=n["marker"], type=n["type"], horizontal_m=None, relation="unknown"))
        to_body.sort(key=lambda r: (r["horizontal_m"] is None, r["horizontal_m"] or 0))

    graph = dict(scene=scene.scene_id, frame=frame, nodes=nodes, edges=edges, groups=group_info,
                 body_marker=body["marker"] if body else (bodies[0]["marker"] if bodies else None),
                 body_located=bool(body), relations_to_body=to_body,
                 thresholds=dict(near_m=rc["near_m"], close_m=rc["close_m"]),
                 description=describe(scene.scene_id, nodes, group_info, body, bodies, to_body, by_marker))
    save_json(graph, scene.out("reasoning", "scene_graph.json"))
    LOG.info("Scene graph: %s - %d exhibits, %d located, %d groups, body %s",
             scene.scene_id, len(nodes), len(pos), len(group_info),
             "located" if body else ("not located" if bodies else "not in inventory"))
    return graph


# ---------- factual description (template-based text generation) ----------------------------------
def describe(sid, nodes, groups, body, bodies, to_body, by_marker) -> list[str]:
    lines = []
    if bodies:
        b = body or bodies[0]
        a = b["attributes"]
        traits = [a.get(k) for k in ("sex_age", "posture", "clothing_state") if a.get(k)]
        if a.get("place"):
            traits.append(f"place: {a['place']}")
        if a.get("injury_location"):
            traits.append(f"injury: {a['injury_location']}")
        if a.get("ligature_on_body"):
            traits.append("ligature on the body")
        if a.get("body_part"):
            traits.append(a["body_part"].replace("_", " "))
        where = "located in 3D" if body else "not located in 3D"
        lines.append(f"Body (marker {b['marker']}): {', '.join(map(str, traits)) or 'no details'}; {where}.")
    else:
        lines.append("No body is listed in the inventory.")
    for g in groups:
        from collections import Counter
        cnt = Counter(_short(by_marker[m]) for m in g["markers"])
        kinds = ", ".join(f"{n}x {k}" if n > 1 else k for k, n in sorted(cnt.items(), key=lambda kv: -kv[1]))
        lines.append(f"Markers {', '.join(map(str, g['markers']))} lie together (within "
                     f"{g['extent_m']:.2f} m): {kinds}.")
    if body:
        near = [r for r in to_body if r["relation"] in ("near", "close")]
        for r in near[:8]:
            lines.append(f"{_short(by_marker[r['marker']]).capitalize()} (marker {r['marker']}) lies "
                         f"{r['horizontal_m']:.2f} m from the body.")
    raised = [n for n in nodes if n.get("level") in ("furniture_surface", "high")]
    for n in raised:
        lines.append(f"{_short(n).capitalize()} (marker {n['marker']}) lies {n['height_m']:.2f} m above the floor "
                     f"({n['level'].replace('_', ' ')}).")
    unloc = [n for n in nodes if not n["position_m"]]
    if unloc:
        lines.append("Not located in 3D: " + "; ".join(f"marker {n['marker']} ({_short(n)})" for n in unloc) + ".")
    return lines
