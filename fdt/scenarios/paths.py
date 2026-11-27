"""Part 2, step 2.2: walkable floor map and paths from each entry to the targets.

FLOOR MAP (top view, 5 cm cells)
  floor     cells where geometry lies at floor height
  obstacle  cells with geometry between knee and head height (walls, furniture, the body);
            grown by a person's half-width so a path keeps clearance
  walkable  floor cells, plus unseen cells close to the floor (e.g. under the scanner tripod),
            minus obstacles
  Geometry source: the laser scan in the scene frame where available - a STAND-IN for a dense
  photo reconstruction, and labelled as such - otherwise the sparse photo reconstruction.

ENTRIES (from data/<scene>/annotations/room.json)
  door / opening        usable if wide enough
  window                usable only if low and large enough to climb through
  state                 'open' needs no assumption; 'unknown' -> "assumed open"; 'closed' -> "was open at
                        the time and closed afterwards" (the photos show the state AFTER the event).
                        With floor_paths.closed_entries: exclude, closed ones are excluded instead.
  every exclusion is kept with its reason; every assumption is carried into the scenarios
TARGETS
  the body (if located) and the evidence groups from the scene graph
PATHS
  shortest walkable route (Dijkstra, 8 neighbours) from the inside of each entry to the point
  within reach of each target that is closest ALONG THE ROUTE (not the geometrically nearest
  cell, which may lie behind shower glass or furniture), with its length and the exhibits it
  passes within 0.5 m
"""
from __future__ import annotations

import heapq
import math

import cv2
import numpy as np
from scipy import ndimage

from ..utils import LOG, load_json, save_json
from .frame import scan_in_frame, scene_frame


# ---------- floor map ------------------------------------------------------------------------------
def floor_map(P: np.ndarray, pc: dict) -> dict:
    cell = pc["cell_m"]
    lo = P[:, :2].min(0) - 0.5
    hi = P[:, :2].max(0) + 0.5
    W, H = (np.ceil((hi - lo) / cell).astype(int) + 1)
    ij = np.floor((P[:, :2] - lo) / cell).astype(int)
    z = P[:, 2]
    floor = np.zeros((W, H), bool)
    obst = np.zeros((W, H), bool)
    f = z < pc["floor_max_m"]
    floor[ij[f, 0], ij[f, 1]] = True
    o = (z > pc["obstacle_min_m"]) & (z < pc["obstacle_max_m"])
    cnt = np.zeros((W, H), int)
    np.add.at(cnt, (ij[o, 0], ij[o, 1]), 1)
    obst = cnt >= pc["obstacle_min_points"]
    near_floor = ndimage.binary_dilation(floor, iterations=int(round(pc["fill_unseen_m"] / cell)))
    clearance = int(round(pc["clearance_m"] / cell))
    obst_grown = ndimage.binary_dilation(obst, iterations=clearance) if clearance else obst
    walk = (floor | (near_floor & ~obst)) & ~obst_grown
    # keep the largest walkable region (the room); small islands are noise
    lab, n = ndimage.label(walk)
    if n > 1:
        sizes = ndimage.sum(walk, lab, range(1, n + 1))
        walk = lab == (1 + int(np.argmax(sizes)))
    return dict(cell=cell, origin=lo, floor=floor, obstacle=obst, walk=walk, shape=(W, H))


def to_cell(fm, xy):
    i, j = np.floor((np.asarray(xy) - fm["origin"]) / fm["cell"]).astype(int)
    return int(np.clip(i, 0, fm["shape"][0] - 1)), int(np.clip(j, 0, fm["shape"][1] - 1))


def to_xy(fm, ij):
    return (np.asarray(ij) + 0.5) * fm["cell"] + fm["origin"]


def nearest_walkable(fm, ij, max_m=1.0):
    W = fm["walk"]
    if W[ij]:
        return ij
    r = int(max_m / fm["cell"])
    i0, j0 = ij
    best = None
    for i in range(max(0, i0 - r), min(W.shape[0], i0 + r + 1)):
        for j in range(max(0, j0 - r), min(W.shape[1], j0 + r + 1)):
            if W[i, j]:
                d = (i - i0) ** 2 + (j - j0) ** 2
                if best is None or d < best[0]:
                    best = (d, (i, j))
    return best[1] if best else None


def astar(walk: np.ndarray, start, goal):
    if start is None or goal is None:
        return None
    moves = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1),
             (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]
    h = lambda a: math.hypot(a[0] - goal[0], a[1] - goal[1])
    openq = [(h(start), 0.0, start)]
    came, g = {start: None}, {start: 0.0}
    while openq:
        _, gc, cur = heapq.heappop(openq)
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur)
                cur = came[cur]
            return path[::-1]
        if gc > g[cur]:
            continue
        for di, dj, c in moves:
            nb = (cur[0] + di, cur[1] + dj)
            if not (0 <= nb[0] < walk.shape[0] and 0 <= nb[1] < walk.shape[1]) or not walk[nb]:
                continue
            ng = gc + c
            if ng < g.get(nb, 1e18):
                g[nb], came[nb] = ng, cur
                heapq.heappush(openq, (ng + h(nb), ng, nb))
    return None


def distance_field(walk: np.ndarray, start):
    """Walking distance (in cells) from start to every walkable cell, with predecessors (Dijkstra)."""
    W, H = walk.shape
    dist = np.full((W, H), np.inf)
    prev = np.full((W, H, 2), -1, np.int32)
    if start is None:
        return dist, prev
    moves = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1),
             (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]
    dist[start] = 0.0
    q = [(0.0, start)]
    while q:
        d, cur = heapq.heappop(q)
        if d > dist[cur]:
            continue
        for di, dj, c in moves:
            nb = (cur[0] + di, cur[1] + dj)
            if 0 <= nb[0] < W and 0 <= nb[1] < H and walk[nb] and d + c < dist[nb]:
                dist[nb] = d + c
                prev[nb] = cur
                heapq.heappush(q, (d + c, nb))
    return dist, prev


def best_approach(fm: dict, dist: np.ndarray, prev: np.ndarray, xy, reach_m: float):
    """Path to the walkable cell within reach_m of xy that is CLOSEST ALONG THE WALKING ROUTE
    (a person walks up to a spot from the nearest side, not to the geometrically nearest cell)."""
    ci, cj = to_cell(fm, xy)
    r = int(math.ceil(reach_m / fm["cell"]))
    i0, i1 = max(0, ci - r), min(dist.shape[0], ci + r + 1)
    j0, j1 = max(0, cj - r), min(dist.shape[1], cj + r + 1)
    ii, jj = np.mgrid[i0:i1, j0:j1]
    inside = (ii - ci) ** 2 + (jj - cj) ** 2 <= r * r
    sub = np.where(inside, dist[i0:i1, j0:j1], np.inf)
    if not np.isfinite(sub).any():
        return None
    k = np.unravel_index(np.argmin(sub), sub.shape)
    cur = (i0 + k[0], j0 + k[1])
    path = []
    while cur[0] >= 0:
        path.append(cur)
        p = tuple(prev[cur])
        cur = p if p[0] >= 0 else (-1, -1)
    return path[::-1]


def simplify(xy: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker on the path polyline (fewer points for the viewer)."""
    if len(xy) < 3:
        return xy
    a, b = xy[0], xy[-1]
    ab = b - a
    n = np.linalg.norm(ab)
    d = np.abs(np.cross(ab, xy - a)) / n if n > 1e-9 else np.linalg.norm(xy - a, axis=1)
    k = int(np.argmax(d))
    if d[k] <= tol:
        return np.array([a, b])
    return np.vstack([simplify(xy[:k + 1], tol)[:-1], simplify(xy[k:], tol)])


# ---------- entries --------------------------------------------------------------------------------
def entries_from_room(room: dict, fm: dict, pc: dict) -> list[dict]:
    out = []
    for el in room.get("elements", []):
        p1, p2 = np.array(el["p1"]), np.array(el["p2"])
        mid = (p1 + p2) / 2
        rec = dict(id=el["id"], kind=el["kind"], state=el["state"], width_m=el["width_m"],
                   sill_m=el["sill_m"], height_m=el["height_m"], usable=True, reasons=[], assumptions=[])
        if el["state"] == "closed":
            # The documentation shows the state AFTER the event. A closed door or window may have been
            # open at the time and closed afterwards, so it stays possible - with an explicit assumption
            # (unless closed_entries: exclude).
            if pc.get("closed_entries", "assume_closed_afterwards") == "exclude":
                rec["usable"] = False
                rec["reasons"].append("closed")
            else:
                rec["assumptions"].append("was open at the time of the event and closed afterwards "
                                          "(seen closed in the documentation)")
        if el["kind"] == "window":
            if el["sill_m"] > pc["window_max_sill_m"]:
                rec["usable"] = False
                rec["reasons"].append(f"bottom {el['sill_m']:.2f} m above floor (> {pc['window_max_sill_m']} m)")
            if el["width_m"] < pc["min_passage_width_m"] or el["height_m"] < pc["window_min_height_m"]:
                rec["usable"] = False
                rec["reasons"].append("too small to climb through")
        elif el["width_m"] < pc["min_passage_width_m"]:
            rec["usable"] = False
            rec["reasons"].append(f"narrower than {pc['min_passage_width_m']} m")
        if el["state"] == "unknown":
            rec["assumptions"].append("state unknown - assumed open")
        # inside point: step off the opening towards the walkable side
        nrm = np.array([-(p2 - p1)[1], (p2 - p1)[0]])
        nrm /= max(np.linalg.norm(nrm), 1e-9)
        best = None
        for sgn in (1, -1):
            for step in np.arange(0.2, 1.21, 0.1):
                q = mid + sgn * step * nrm
                ij = to_cell(fm, q)
                if fm["walk"][ij]:
                    if best is None or step < best[0]:
                        best = (step, ij)
                    break
        rec["inside_cell"] = best[1] if best else None
        rec["inside_xy"] = to_xy(fm, best[1]).round(3).tolist() if best else None
        if best is None:
            rec["usable"] = False
            rec["reasons"].append("no walkable floor next to it")
        out.append(rec)
    return out


# ---------- main --------------------------------------------------------------------------------------
def compute_paths(scene, variant: str, ids: str) -> dict:
    pc = scene.cfg["floor_paths"]
    rfile = scene.data_dir / "annotations" / "room.json"
    if rfile.is_file():
        room = load_json(rfile)
    else:
        LOG.warning("Paths: no room annotation (%s) - no entries known; scenarios will use 'already inside' "
                    "and 'exit not observed' only", rfile)
        room = dict(elements=[])
    fr = scene_frame(scene, variant, ids)
    graph = load_json(scene.out("reasoning", "scene_graph.json"))

    P = scan_in_frame(scene, fr) if pc["use_scan_if_available"] else None
    source = "laser scan (stand-in for a dense photo reconstruction)"
    if P is None:
        P = fr["T"](fr["model"]["points_xyz"])
        source = "sparse photo reconstruction (coarse)"
    fm = floor_map(P, pc)
    LOG.info("Paths: floor map from %s - %d x %d cells, %.1f m2 walkable", source, *fm["shape"],
             fm["walk"].sum() * fm["cell"] ** 2)

    entries = entries_from_room(room, fm, pc)
    nodes = {n["marker"]: n for n in graph["nodes"]}
    targets = []
    if graph.get("body_located"):
        b = nodes[graph["body_marker"]]
        targets.append(dict(id="body", label=f"body (marker {b['marker']})", xy=b["position_m"][:2],
                            markers=[b["marker"]]))
    for k, g in enumerate(graph["groups"], 1):
        targets.append(dict(id=f"group{k}", label="evidence group " + ", ".join(map(str, g["markers"])),
                            xy=g["centre_m"][:2], markers=g["markers"]))
    for n in graph["nodes"]:                                   # single key items not in a group
        if n["position_m"] and n["type"] in pc["key_types"] and not any(n["marker"] in g["markers"] for g in graph["groups"]):
            targets.append(dict(id=f"m{n['marker']}", label=f"{n['type'].replace('_', ' ')} (marker {n['marker']})",
                                xy=n["position_m"][:2], markers=[n["marker"]]))

    located = [(n["marker"], np.array(n["position_m"][:2])) for n in graph["nodes"] if n["position_m"]]
    paths = []
    for e in entries:
        if not e["usable"]:
            continue
        dist, prev = distance_field(fm["walk"], e["inside_cell"])
        for t in targets:
            cells = best_approach(fm, dist, prev, t["xy"], pc["target_reach_m"])
            rec = dict(entry=e["id"], target=t["id"], target_label=t["label"], reachable=cells is not None)
            if cells:
                xy = np.array([to_xy(fm, c) for c in cells])
                walked = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
                reach = float(np.linalg.norm(xy[-1] - np.asarray(t["xy"])))   # last step / arm's length
                xy = np.vstack([xy, np.asarray(t["xy"])[None]])
                length = walked + reach
                passed = []
                for mk, p in located:
                    if mk in t["markers"]:
                        continue
                    if np.min(np.linalg.norm(xy - p, axis=1)) <= pc["passes_within_m"]:
                        passed.append(mk)
                rec.update(length_m=round(length, 2), walked_m=round(walked, 2), final_reach_m=round(reach, 2),
                           polyline=simplify(xy, fm["cell"]).round(3).tolist(),
                           passes_markers=sorted(passed), assumptions=e["assumptions"])
            paths.append(rec)

    result = dict(scene=scene.scene_id, run=variant, ids=ids, geometry_source=source,
                  floor_map=dict(cell_m=fm["cell"], walkable_m2=round(float(fm["walk"].sum() * fm["cell"] ** 2), 2)),
                  entries=[{k: v for k, v in e.items() if k != "inside_cell"} for e in entries],
                  targets=targets, paths=paths)
    save_json(result, scene.out("scenarios", "paths.json"))
    _draw(fm, entries, targets, paths, scene.out("scenarios", "floor_map.png"), room)
    n_ok = sum(1 for p in paths if p["reachable"])
    LOG.info("Paths: %d entries (%d usable), %d targets, %d of %d paths reachable -> %s",
             len(entries), sum(e["usable"] for e in entries), len(targets), n_ok, len(paths),
             scene.out("scenarios", "paths.json"))
    return result


def _draw(fm, entries, targets, paths, out, room):
    """Top-view picture for checking: grey floor, black obstacles, green doors, blue windows, red paths."""
    sc = 6                                                    # pixels per cell
    W, H = fm["shape"]
    img = np.full((H * sc, W * sc, 3), 255, np.uint8)
    walk = np.kron(fm["walk"].T[::-1], np.ones((sc, sc), bool))
    obst = np.kron(fm["obstacle"].T[::-1], np.ones((sc, sc), bool))
    img[walk] = (225, 225, 225)
    img[obst] = (40, 40, 40)

    def px(xy):
        i, j = (np.asarray(xy) - fm["origin"]) / fm["cell"]
        return int(i * sc), int((H - j) * sc)

    for p in paths:
        if p.get("polyline"):
            pts = np.array([px(q) for q in p["polyline"]], np.int32)
            cv2.polylines(img, [pts], False, (40, 40, 220), 2, cv2.LINE_AA)
    for el in room.get("elements", []):
        col = {"door": (60, 150, 40), "window": (200, 110, 40)}.get(el["kind"], (120, 120, 120))
        cv2.line(img, px(el["p1"]), px(el["p2"]), col, 5)
        cv2.putText(img, el["id"], px(el["p1"]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    for t in targets:
        cv2.circle(img, px(t["xy"]), 7, (0, 160, 230), -1)
        cv2.putText(img, t["id"], px(t["xy"]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 90, 160), 1)
    ys, xs = np.nonzero(walk)                                 # crop to the walkable room + margin
    if len(xs):
        m = 20 * sc // 6
        img = img[max(0, ys.min() - m):ys.max() + m, max(0, xs.min() - m):xs.max() + m]
    cv2.imwrite(str(out), img)
