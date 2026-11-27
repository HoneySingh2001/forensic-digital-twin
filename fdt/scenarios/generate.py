"""Part 2, step 2.4: generate, check, rank and narrate scenarios (grammar v1).

Inputs (all produced earlier, nothing new is assumed):
  reasoning/event_types_<kb>.json   which templates apply (manner x mechanism) + the clues
  reasoning/scene_graph.json        exhibits, their facts and positions (scene frame, metres)
  scenarios/paths.json              usable entries (with assumptions) and walking routes
  config/scenarios/grammar_v1.yaml  steps, importance weights, ejection ranges, limits

For every applicable template, every combination of options (arrival x victim x weapon fate x
departure ...) becomes one scenario. Each scenario is checked against EVERY exhibit:
explained (+importance), weakly explained (+half), contradicted (-2 x importance),
unexplained (0, listed). Assumptions cost a fixed penalty. The text of every scenario cites
the marker numbers it relies on. Nothing in here looks at the scene labels.
"""
from __future__ import annotations

import itertools

import numpy as np

from ..utils import LOG, PROJECT_ROOT, load_json, load_yaml, save_json

TEMPLATE_FOR = {("firearm", "homicide"): "firearm_homicide", ("firearm", "suicide"): "firearm_suicide",
                ("sharp_force", "homicide"): "sharp_force_homicide",
                ("blunt_force", "homicide"): "blunt_force_homicide", ("asphyxia", "homicide"): "asphyxia_homicide",
                ("drugs_poisoning", "drug_death"): "drug_death_self",
                # grammar v2 additions (used only if the grammar file defines them)
                ("unspecified", "homicide"): "homicide_unspecified", ("drugs_poisoning", "suicide"): "drug_suicide",
                ("sharp_force", "suicide"): "sharp_force_suicide",
                ("drugs_poisoning", "homicide"): "drug_death_by_other"}
V2_TEMPLATES = {"homicide_unspecified", "drug_suicide", "sharp_force_suicide", "robbery"}
ACTION = {"homicide_unspecified": "unspecified", "drug_suicide": "drug_intake", "sharp_force_suicide": "stabbing_cutting",
          "robbery": "robbery",
          "firearm_homicide": "shooting", "firearm_suicide": "shooting", "sharp_force_homicide": "stabbing_cutting",
          "blunt_force_homicide": "blunt_blow", "asphyxia_homicide": "ligature",
          "drug_death_self": "drug_intake", "drug_death_by_other": "drug_intake", "body_moved": "unspecified"}
OTHER_PERSON = {"homicide_unspecified", "robbery", "firearm_homicide", "sharp_force_homicide", "blunt_force_homicide", "asphyxia_homicide",
                "drug_death_by_other", "body_moved"}
WEAPON_CLUE = {"shooting": "firearm_present", "stabbing_cutting": "sharp_instrument",
               "blunt_blow": "potential_blunt_weapon", "ligature": "ligature_item"}


def _xy(n):
    return np.array(n["position_m"][:2]) if n.get("position_m") else None


def _imp(n, g):
    return g["importance"].get(n["type"], g["importance"]["default"])


def choose_templates(ev: dict, has_body: bool, grammar: dict) -> list[str]:
    defined = set(grammar["templates"])
    mechs = [m["event"] for m in ev["mechanism"] if m["event"] != "unspecified"]
    manners = [m["event"] for m in ev["manner"]]
    if "undetermined" in manners:
        manners += ["homicide", "suicide"]
    out = []
    ok = lambda t: t and t not in out and (t not in V2_TEMPLATES or t in defined)
    for mech in mechs or ["unspecified"]:
        for man in manners:
            t = TEMPLATE_FOR.get((mech, man))
            if ok(t):
                out.append(t)
        if mech == "firearm":                      # alternatives always compete
            for t in ("firearm_homicide", "firearm_suicide"):
                if ok(t):
                    out.append(t)
        if mech == "sharp_force" and ok("sharp_force_suicide"):
            out.append("sharp_force_suicide")
    if "crime_without_death" in manners and ok("robbery"):
        out.append("robbery")
    if has_body and "homicide" in manners and not any(t in OTHER_PERSON for t in out) and ok("homicide_unspecified"):
        out.append("homicide_unspecified")
    if has_body:
        out.append("body_moved")
    return out


def shooter_estimate(cases_xy: np.ndarray, body_xy, rng):
    """Shooter between the case cluster and the victim: cases land beside/behind the shooter."""
    c = cases_xy.mean(0)
    spread = float(np.max(np.linalg.norm(cases_xy - c, axis=1))) if len(cases_xy) > 1 else 0.0
    if body_xy is None:
        return c, spread, None
    # The ejection direction is not known, so the shooter's position is a REGION: anywhere
    # rng[0]-rng[1] m from the cases, facing the victim. For text and animation one representative
    # point is used: moved from the cases towards the victim by the minimum ejection distance,
    # but at least 1 m short of the victim (arm / barrel length).
    v = body_xy - c
    d_cb = float(np.linalg.norm(v))
    d = min(rng[0], max(0.0, d_cb - 1.0))
    pos = c + (v / d_cb) * d if d_cb > 1e-6 else c
    return pos, spread, float(np.linalg.norm(body_xy - pos))


def generate_scenarios(scene, kb_version: str | None = None, grammar: str | None = None) -> dict:
    grammar = grammar or scene.cfg["scenarios"]["grammar"]
    g = load_yaml(PROJECT_ROOT / "config" / "scenarios" / f"{grammar}.yaml")
    kb_version = kb_version or scene.cfg["reasoning"]["knowledge_version"]
    ev = load_json(scene.out("reasoning", f"event_types_{kb_version}.json"))
    graph = load_json(scene.out("reasoning", "scene_graph.json"))
    pj = load_json(scene.out("scenarios", "paths.json"))
    nodes = {n["marker"]: n for n in graph["nodes"]}
    clues = ev["clues"]
    body = nodes.get(graph["body_marker"]) if graph.get("body_marker") is not None else None
    body_xy = _xy(body) if body else None

    usable = [e for e in pj["entries"] if e["usable"]]
    route = {(p["entry"], p["target"]): p for p in pj["paths"] if p.get("reachable")}
    # route used for the approach: to the body, or (no body located) to the first evidence target
    route_to_body = {e["id"]: route.get((e["id"], "body")) or next(
        (p for (eid, _), p in route.items() if eid == e["id"]), None) for e in usable}

    cases = [m for m in clues.get("spent_case", []) if nodes[m].get("position_m")]
    cases_xy = np.array([_xy(nodes[m]) for m in cases]) if cases else None
    wclass = next((nodes[m]["inferred"].get("weapon_class", {}).get("value") for m in cases
                   if nodes[m].get("inferred", {}).get("weapon_class")), None) or "unknown"
    ej = g["steps"]["shooter_position"]["ejection_range_m"][wclass if wclass in ("rifle", "handgun") else "unknown"]

    traces_at_body = [m for m, n in nodes.items() if body_xy is not None and _xy(n) is not None and m != body["marker"]
                      and (n["attributes"].get("reddish_trace") or n["type"] == "biological_trace")
                      and np.linalg.norm(_xy(n) - body_xy) <= 1.0]
    traces_elsewhere = [m for m, n in nodes.items() if _xy(n) is not None and m not in traces_at_body
                        and n["attributes"].get("reddish_trace") and (body is None or m != body["marker"])]

    templates = choose_templates(ev, body is not None, g)
    scenarios = []
    for t in templates:
        action = ACTION[t]
        other = t in OTHER_PERSON
        arrivals = ([dict(kind="via_entry", entry=e) for e in usable] + [dict(kind="already_inside")]) if other \
            else [dict(kind="already_inside")]
        if t == "robbery" and usable:
            arrivals = [dict(kind="via_entry", entry=e) for e in usable]       # a robber comes from outside
        victims = (["fell_in_place", "moved_after"] if t != "body_moved" else ["moved_after"]) if body is not None \
            else ["none"]
        if t == "body_moved":
            victims = ["moved_after"]
        weapon_clue = WEAPON_CLUE.get(action)
        weapon_found = bool(weapon_clue and weapon_clue in clues)
        fates = ["left_at_scene"] if weapon_found else (["taken_away"] if other and weapon_clue else ["n/a"])
        departures = ([dict(kind="via_entry", entry=e) for e in usable] or [dict(kind="unknown_exit")]) if other \
            else [dict(kind="stays")]
        for arr, vic, fate, dep in itertools.product(arrivals, victims, fates, departures):
            if t != "body_moved" and vic == "moved_after" and t not in OTHER_PERSON:
                continue
            if arr["kind"] == "via_entry" and dep["kind"] == "via_entry" and arr["entry"]["id"] != dep["entry"]["id"] \
                    and len(usable) > 2:
                continue                                         # keep combinations readable
            scenarios.append(assess(t, action, arr, vic, fate, dep, nodes, clues, body, body_xy, route_to_body,
                                    cases, cases_xy, wclass, ej, traces_at_body, traces_elsewhere, g))

    scenarios.sort(key=lambda s: -s["score"])
    lim = g["limits"]
    for i, s in enumerate(scenarios, 1):
        s["rank"] = i
        s["shown"] = i <= lim["max_scenarios_shown"] and s["score"] >= lim["min_score_shown"]
    excluded = [dict(entry=e["id"], kind=e["kind"], reasons=e["reasons"]) for e in pj["entries"] if not e["usable"]]
    best = {}
    for x in scenarios:
        best.setdefault(x["template"], dict(title=x["title"].split(" (")[0], score=x["score"], rank=x["rank"]))
    top = max(b["score"] for b in best.values()) if best else 0
    template_best = [dict(template=k, **v, tied_for_first=v["score"] == top) for k, v in
                     sorted(best.items(), key=lambda kv: -kv[1]["score"])]
    out = dict(scene=scene.scene_id, grammar=g["version"], knowledge=kb_version,
               event_types=dict(manner=[m["event"] for m in ev["manner"]],
                                mechanism=[m["event"] for m in ev["mechanism"]]),
               templates=templates, template_best=template_best, excluded_entries=excluded, geometry_source=pj["geometry_source"],
               n_scenarios=len(scenarios), scenarios=scenarios,
               note="Hypotheses generated from the evidence - none is an established fact.")
    save_json(out, scene.out("scenarios", "scenarios.json"))
    save_json(out, scene.out("scenarios", f"scenarios_{g['version']}.json"))
    LOG.info("Scenarios: %s - %d templates, %d scenarios; best: %s (score %.1f)", scene.scene_id, len(templates),
             len(scenarios), scenarios[0]["title"] if scenarios else "-", scenarios[0]["score"] if scenarios else 0)
    return out


def assess(t, action, arr, vic, fate, dep, nodes, clues, body, body_xy, route_to_body, cases, cases_xy, wclass, ej,
           traces_at_body, traces_elsewhere, g) -> dict:
    ev_rows, assumptions, steps, track = [], [], [], []
    roles = {}                                                  # marker -> (status, why)
    droppable = set(g.get("route_credit_types") or [])          # v2: only these can be 'dropped on the way'

    def role(m, status, why):
        if "route" in why and droppable and nodes[m]["type"] not in droppable:
            return
        if m not in roles or (status == "contradicted") or (roles[m][0] == "weak" and status == "explained"):
            roles[m] = (status, why)

    # ---- arrival / approach ---------------------------------------------------------------------------
    path_in = None
    if arr["kind"] == "via_entry":
        e = arr["entry"]
        assumptions += [f"{e['id']}: {a}" for a in e["assumptions"]]
        path_in = route_to_body.get(e["id"])
        steps.append(f"A person enters through {e['kind']} {e['id']}")
        if e.get("inside_xy"):
            track.append(dict(actor="person", action="enter", xy=e["inside_xy"]))
        if path_in:
            for m in path_in["passes_markers"]:
                role(m, "weak", f"lies on the route from {e['id']} (dropped or left on the way)")
    elif t in OTHER_PERSON:
        steps.append("A person is already inside the room (no entry needed)")
    else:
        steps.append("The victim is alone in the room")

    # ---- action ---------------------------------------------------------------------------------------------
    if action == "shooting":
        # a fired case and a bullet can come from the same shot: count the larger of the two
        n = max(len(clues.get("spent_case", [])), len(clues.get("projectile", [])), 1)
        if t == "firearm_suicide":
            where = "The victim shoots themself"
            if cases_xy is not None and body_xy is not None:
                dc = float(np.min(np.linalg.norm(cases_xy - body_xy, axis=1)))
                where += (f"; the fired case lies {dc:.1f} m from the body, "
                          f"{'within' if ej[0] <= dc <= ej[1] + 0.5 else 'outside'} the usual ejection distance "
                          f"for a {wclass} ({ej[0]:.1f}-{ej[1]:.1f} m)")
            steps.append(where + f" ({n} shot{'s' if n > 1 else ''})")
            if body_xy is not None:
                track.append(dict(actor="victim", action="shoot", xy=body_xy.round(3).tolist(),
                                  target=body_xy.round(3).tolist()))
        elif cases_xy is not None:
            pos, spread, dist = shooter_estimate(cases_xy, body_xy, ej)
            where = (f"stands roughly {dist:.1f} m from the victim, facing it; any position {ej[0]:.1f}-{ej[1]:.1f} m "
                     f"from the fired cases fits (ejection distance for a {wclass})") if dist is not None \
                else "stands near the fired cases"
            if spread > 1.5:
                where += f"; the cases are spread {spread:.1f} m, so the shooter probably moved between shots"
            track.append(dict(actor="person", action="shoot",
                              xy=pos.round(3).tolist(), target=body_xy.round(3).tolist() if body_xy is not None else None))
            steps.append(f"The shooter {where} and fires at least {n} shot{'s' if n > 1 else ''}")
        else:
            steps.append(f"Shots are fired (at least {n})")
        for m in clues.get("spent_case", []) + clues.get("projectile", []):
            role(m, "explained", "fired during the shooting")
        if cases_xy is not None:
            c = cases_xy.mean(0)
            for m, nd in nodes.items():
                if _xy(nd) is not None and m not in cases and np.linalg.norm(_xy(nd) - c) <= 1.0 and nd["type"] != "body":
                    if t in OTHER_PERSON:
                        role(m, "weak", "lies where the shooter stood")
    elif action in ("stabbing_cutting", "blunt_blow", "ligature"):
        wc = WEAPON_CLUE[action]
        if path_in and len(path_in.get("polyline", [])) >= 2:
            track.append(dict(actor="person", action="attack", xy=path_in["polyline"][-2],
                              target=path_in["polyline"][-1]))
        elif body_xy is not None:
            track.append(dict(actor="person", action="attack", xy=(body_xy + np.array([0.7, 0.0])).round(3).tolist(),
                              target=body_xy.round(3).tolist()))
        wm = clues.get(wc, [])
        if action == "blunt_blow":            # the clue lists the tool AND the trace next to it - separate them
            traces = [m for m in wm if nodes[m]["type"] != "tool"]
            wm = [m for m in wm if m not in traces]
            for m in traces:
                role(m, "explained", "trace next to the object used (from the blow)")
        for m in wm:
            role(m, "explained", f"the weapon / instrument ({action.replace('_', ' ')})")
        for m in clues.get("cut_injury", []):
            role(m, "explained", "the injury caused")
        for m in clues.get("disorder", []):
            role(m, "explained", "signs of a struggle")
        what = {"stabbing_cutting": "a sharp instrument", "blunt_blow": "an object",
                "ligature": "a ligature"}[action] + (f" (marker {', '.join(map(str, wm))})" if wm else "")
        inj = clues.get("cut_injury", [])
        verb = {"stabbing_cutting": "Attacks the victim with", "blunt_blow": "Strikes the victim with",
                "ligature": "Uses on the victim"}[action]
        steps.append(f"{verb} {what}" + (f", causing the {nodes[inj[0]]['attributes'].get('injury_location', '')} injury"
                                          f" described at marker {inj[0]}" if inj else ""))
    elif action == "robbery":
        steps.append("A person searches for and takes valuables")
        vals = clues.get("valuables_present", [])
        for m in clues.get("spent_case", []) + clues.get("projectile", []) + clues.get("ammunition_any", []):
            role(m, "explained", "ammunition used or lost during the robbery")
        for m in vals:
            if any(a >= 100 for a in nodes[m]["attributes"].get("amount_eur", [])):
                role(m, "contradicted", "a large amount of money was left behind - unusual for a robbery")
            else:
                role(m, "weak", "left behind or discarded during the robbery")
        for m in clues.get("disorder", []):
            role(m, "explained", "search / struggle")
        if path_in is None and route_to_body:
            pass
    elif action == "unspecified":
        steps.append("The victim is attacked in an unknown way (the evidence shows no mechanism)")
        for m in clues.get("disorder", []):
            role(m, "explained", "signs of a struggle")
        for m in traces_at_body:
            role(m, "explained", "injury at the body")
    elif action == "drug_intake":
        for c in ("drug_item", "syringe", "emptied_medication", "chemical_incapacitant"):
            for m in clues.get(c, []):
                role(m, "explained", "drugs / substances involved")
        steps.append("Drugs are taken" + (" (given by another person)" if t in OTHER_PERSON else
                                          (" deliberately by the victim" if t == "drug_suicide" else " by the victim")))
        if t == "drug_suicide":
            for m in clues.get("despair_message", []):
                role(m, "explained", "a farewell / despair message")
            for m in clues.get("threat_message", []):
                role(m, "contradicted", "a threat points to another person")
        if t in ("drug_death_self", "drug_suicide"):
            for m in clues.get("chemical_incapacitant", []):
                role(m, "contradicted", "a chemical incapacitant points to another person")
    else:
        steps.append("An event happens elsewhere in the room")

    # ---- weapon fate --------------------------------------------------------------------------------------
    if fate == "taken_away":
        steps.append("The weapon is taken away (none was found)")
        ev_rows.append(dict(marker=None, label="weapon not found", status="explained", why="taken away by the person",
                            points=3))
    elif fate == "left_at_scene":
        wm = clues.get(WEAPON_CLUE.get(action, ""), [])
        if action == "blunt_blow":
            wm = [m for m in wm if nodes[m]["type"] == "tool"]
        for m in wm:
            role(m, "explained", "the weapon, left at the scene")
        if wm:
            steps.append(f"The weapon is left at the scene (marker {', '.join(map(str, wm))})")

    # ---- victim -----------------------------------------------------------------------------------------------
    if body is not None:
        role(body["marker"], "explained", "the victim")
        if vic == "fell_in_place":
            steps.append(f"The victim falls where the body was found (marker {body['marker']})")
            for m in traces_at_body:
                role(m, "explained", "injury at the place where the victim fell")
        else:
            steps.append("The victim is moved to where the body was found afterwards")
            assumptions.append("the body was moved (not observed)")
            if traces_at_body and not traces_elsewhere:
                for m in traces_at_body:
                    role(m, "contradicted", "traces are concentrated at the body, with no trail from elsewhere")
        if body_xy is not None:
            track.append(dict(actor="victim", action="fall", xy=body_xy.round(3).tolist()))

    # ---- suicide-specific contradictions ------------------------------------------------------------------------
    if t == "firearm_suicide":
        if "weapon_absent_but_shots" in clues:
            ev_rows.append(dict(marker=None, label="weapon not found", status="contradicted",
                                why="after a suicide the weapon stays at the scene", points=-6))
        if "several_spent_cases" in clues:
            for m in clues["several_spent_cases"]:
                role(m, "contradicted", "several shots are unusual in a suicide")
        for m in clues.get("despair_message", []):
            role(m, "explained", "a farewell / despair message")
        for m in clues.get("firearm_near_body", []):
            role(m, "explained", "weapon stayed next to the victim")
    if t == "sharp_force_suicide":
        if "sharp_instrument" not in clues:
            ev_rows.append(dict(marker=None, label="no sharp instrument found", status="contradicted",
                                why="after a self-inflicted wound the instrument stays at the scene", points=-6))
        for m in clues.get("despair_message", []):
            role(m, "explained", "a farewell / despair message")
        for m in clues.get("disorder", []):
            role(m, "contradicted", "signs of a struggle point to another person")
    if t in OTHER_PERSON:
        for m in clues.get("threat_message", []):
            role(m, "explained", "a threat by another person")
        for m in clues.get("other_person_trace", []):
            role(m, "weak", "trace of a person present")

    # ---- departure -------------------------------------------------------------------------------------------
    if dep["kind"] == "via_entry":
        e = dep["entry"]
        steps.append(f"The person leaves through {e['kind']} {e['id']}")
        p = route_to_body.get(e["id"])
        if p:
            for m in p["passes_markers"]:
                role(m, "weak", f"lies on the route to {e['id']} (dropped on the way out)")
            if p.get("polyline"):
                track.append(dict(actor="person", action="leave", polyline=p["polyline"][::-1]))
        if e["id"] not in [a.split(":")[0] for a in assumptions]:
            assumptions += [f"{e['id']}: {a}" for a in e["assumptions"]]
    elif dep["kind"] == "unknown_exit":
        steps.append("The person leaves (the exit is not known)")
        assumptions.append("exit not known (no usable door or window annotated)")
    if path_in and path_in.get("polyline") and track:
        walk = path_in["polyline"][:-1] if len(path_in["polyline"]) > 2 else path_in["polyline"]
        track.insert(1 if track[0]["action"] == "enter" else 0, dict(actor="person", action="walk", polyline=walk))

    # ---- score ----------------------------------------------------------------------------------------------------
    score = 0.0
    for m, n in nodes.items():
        imp = _imp(n, g)
        st, why = roles.get(m, ("unexplained", ""))
        pts = {"explained": imp, "weak": imp / 2, "contradicted": -2 * imp, "unexplained": 0}[st]
        ev_rows.append(dict(marker=m, label=n["type"].replace("_", " "), status=st, why=why, points=pts))
        score += pts
    score += sum(r["points"] for r in ev_rows if r["marker"] is None)
    assumptions = list(dict.fromkeys(assumptions))
    score -= g["assumption_penalty"] * len(assumptions)

    title = {"firearm_homicide": "Shot by another person", "firearm_suicide": "Self-inflicted shooting",
             "sharp_force_homicide": "Killed with a sharp instrument", "blunt_force_homicide": "Killed with a blow",
             "asphyxia_homicide": "Strangled / hanged by another person", "drug_death_self": "Drug death, self-administered",
             "drug_death_by_other": "Drugs given by another person", "body_moved": "Body moved after the event",
             "homicide_unspecified": "Killed by another person (mechanism unknown)",
             "drug_suicide": "Suicide with drugs / medication", "sharp_force_suicide": "Self-inflicted sharp-force injury",
             "robbery": "Robbery (no death)"}[t]
    variant = []
    if arr["kind"] == "via_entry":
        variant.append(f"entry {arr['entry']['id']}")
    elif t in OTHER_PERSON:
        variant.append("already inside")
    if vic == "moved_after" and t != "body_moved":
        variant.append("body moved")
    if dep["kind"] == "via_entry" and (arr["kind"] != "via_entry" or arr["entry"]["id"] != dep["entry"]["id"]):
        variant.append(f"exit {dep['entry']['id']}")
    if fate == "taken_away":
        variant.append("weapon taken")
    counts = {k: sum(1 for r in ev_rows if r["status"] == k) for k in ("explained", "weak", "contradicted", "unexplained")}
    return dict(template=t, title=title + (f" ({', '.join(variant)})" if variant else ""),
                score=round(score, 1), steps=steps, narrative=" ".join(s.rstrip(".") + "." for s in steps),
                assumptions=assumptions, evidence=ev_rows, counts=counts, track=track,
                options=dict(arrival=arr["kind"] if arr["kind"] != "via_entry" else arr["entry"]["id"],
                             victim=vic, weapon=fate, departure=dep["kind"] if dep["kind"] != "via_entry" else dep["entry"]["id"]))
