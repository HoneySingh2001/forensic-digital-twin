"""Part 1, step 5: ranked event types with reasons.

1. CLUES   - observations computed from facts.json and scene_graph.json (each clue keeps the
             marker numbers it is based on, so every conclusion can be traced to exhibits)
2. SCORES  - the frozen knowledge base (config/knowledge.yaml) adds points per clue to each
             mechanism and manner
3. RANKING - mechanisms and manners sorted by score, each with its reasons:
             "+3 spent_case (markers 18, 20, 31, 90)"
             Manner: if suicide and homicide are both supported and close, "undetermined"
             is placed first (both stay in the list).
Nothing here looks at the scene labels; the evaluation is a separate script.
"""
from __future__ import annotations

from ..utils import LOG, PROJECT_ROOT, load_json, load_yaml, save_json

HAIR_TERMS = ("cheveu", "cheveux", "hair", "poil")


def _has_type(f: dict, t: str) -> bool:
    return f["type"] == t or t in f["secondary_types"]


def _reddish(f: dict) -> bool:
    return bool(f["attributes"].get("reddish_trace"))


def compute_clues(facts: list[dict], graph: dict | None, near_m: float, close_m: float) -> dict:
    """{clue name: [marker numbers]} for every clue that is present."""
    A = lambda f: f["attributes"]
    clues: dict[str, list] = {}

    def add(name, markers):
        markers = sorted(set(markers))
        if markers:
            clues[name] = markers

    firearms = [f["marker"] for f in facts if _has_type(f, "firearm")]
    cases = [f["marker"] for f in facts if f["type"] == "ammunition" and A(f).get("ammo_kind") == "case"]
    proj = [f["marker"] for f in facts if f["type"] == "ammunition" and A(f).get("ammo_kind") == "projectile"]
    ammo = [f["marker"] for f in facts if f["type"] == "ammunition"]
    add("firearm_present", firearms)
    add("spent_case", cases)
    if len(cases) >= 2:
        add("several_spent_cases", cases)
    add("projectile", proj)
    add("ammunition_any", ammo)
    if (cases or proj) and not firearms:
        add("weapon_absent_but_shots", cases + proj)

    sharp = [f for f in facts if _has_type(f, "sharp_instrument")]
    add("sharp_instrument", [f["marker"] for f in sharp])
    add("sharp_with_trace", [f["marker"] for f in sharp if _reddish(f) or "biological_trace" in f["secondary_types"]])

    # tools only (decision 1 + clarification): with a trace, or within near_m of a reddish trace
    tools = [f for f in facts if _has_type(f, "tool")]
    blunt = [f["marker"] for f in tools if _reddish(f)]
    if graph:
        traces = {f["marker"] for f in facts if _reddish(f) or f["type"] == "biological_trace"}
        tool_ids = {f["marker"] for f in tools}
        for e in graph["edges"]:
            pair = {e["a"], e["b"]}
            if e["distance_m"] <= near_m and pair & tool_ids and pair & traces and len(pair) == 2:
                blunt += list(pair & tool_ids)
                blunt += list(pair & traces)
    add("potential_blunt_weapon", blunt)

    add("cut_injury", [f["marker"] for f in facts if A(f).get("injury_location") in ("throat", "neck")])
    add("chest_injury", [f["marker"] for f in facts if A(f).get("injury_location") == "chest"])
    add("head_only", [f["marker"] for f in facts if A(f).get("body_part") == "head_only"])
    add("ligature_on_body", [f["marker"] for f in facts if A(f).get("ligature_on_body")])
    add("ligature_item", [f["marker"] for f in facts if _has_type(f, "ligature_restraint")])
    add("hanging", [f["marker"] for f in facts if A(f).get("posture") == "hanging"])

    drugs = [f for f in facts if _has_type(f, "drug_or_medication")]
    add("drug_item", [f["marker"] for f in drugs])
    if len(drugs) >= 2:
        add("several_drug_items", [f["marker"] for f in drugs])
    add("emptied_medication", [f["marker"] for f in drugs if A(f).get("condition") in ("empty", "partially_used")])
    add("syringe", [f["marker"] for f in facts if A(f).get("paraphernalia") == "syringe"])
    add("chemical_incapacitant", [f["marker"] for f in facts
                                  if _has_type(f, "chemical") or A(f).get("substance") == "chloroform"])
    add("despair_message", [f["marker"] for f in facts if A(f).get("message_type") == "despair_farewell"])
    add("threat_message", [f["marker"] for f in facts if A(f).get("message_type") == "threat_intimidation"])
    add("disorder", [f["marker"] for f in facts if A(f).get("condition") in ("broken", "overturned")])
    red = [f["marker"] for f in facts if _reddish(f)]
    if len(red) >= 2:
        add("reddish_traces", red)
    add("sexual_context", [f["marker"] for f in facts if _has_type(f, "sexual_context")])
    hair = [f["marker"] for f in facts if f["type"] == "biological_trace"
            and any(t in (f["text_fr"] + " " + f["text_en"]).lower() for t in HAIR_TERMS)]
    add("other_person_trace", hair + [f["marker"] for f in facts
                                      if _has_type(f, "impression") or _has_type(f, "identity_document")])
    add("valuables_present", [f["marker"] for f in facts if _has_type(f, "valuables")])
    add("large_cash", [f["marker"] for f in facts if any(a >= 100 for a in A(f).get("amount_eur", []))])
    bodies = [f for f in facts if f["type"] == "body"]
    if not bodies:
        clues["no_body"] = []
    else:
        add("body_present", [f["marker"] for f in bodies])
    add("infant_victim", [f["marker"] for f in bodies if A(f).get("sex_age") == "infant"])
    add("nude_body", [f["marker"] for f in bodies if A(f).get("clothing_state") == "nude"])

    if graph and graph.get("body_located") and firearms:
        near = [r["marker"] for r in graph["relations_to_body"]
                if r["marker"] in firearms and r["horizontal_m"] is not None and r["horizontal_m"] <= close_m]
        add("firearm_near_body", near)
    return clues


def score(clues: dict, rules: dict) -> list[dict]:
    out = []
    for cls, weights in rules.items():
        if not isinstance(weights, dict):
            continue
        reasons = [dict(clue=c, weight=w, markers=clues[c]) for c, w in weights.items() if c in clues]
        out.append(dict(event=cls, score=sum(r["weight"] for r in reasons),
                        reasons=sorted(reasons, key=lambda r: -abs(r["weight"]))))
    order = list(rules)
    return sorted(out, key=lambda r: (-r["score"], order.index(r["event"])))


def rank_event_types(scene, version: str | None = None) -> dict:
    """version: knowledge-base version (file config/knowledge/<version>.yaml); default from config."""
    version = version or scene.cfg["reasoning"]["knowledge_version"]
    kb = load_yaml(PROJECT_ROOT / "config" / "knowledge" / f"{version}.yaml")
    rc = scene.cfg["reasoning"]
    facts = load_json(scene.out("reasoning", "facts.json"))["facts"]
    gpath = scene.out_dir / "reasoning" / "scene_graph.json"
    graph = load_json(gpath) if gpath.is_file() else None
    clues = compute_clues(facts, graph, rc["near_m"], rc["close_m"])

    mech = score(clues, kb["mechanism"])
    min_s = kb["mechanism"].get("minimum_score", 2)
    mech_rank = [m for m in mech if m["score"] >= min_s]
    mech_rank.append(dict(event="unspecified", score=None,
                          reasons=[dict(clue=f"no mechanism reaches {min_s} points", weight=0, markers=[])]
                          if not mech_rank else []))

    man = score(clues, kb["manner"])
    s = {m["event"]: m["score"] for m in man}
    manner_rank = [m for m in man if m["score"] > 0]
    undetermined = (s.get("homicide", 0) > 0 and s.get("suicide", 0) > 0 and
                    abs(s["homicide"] - s["suicide"]) < kb["manner"]["undetermined_margin"])
    if undetermined or not manner_rank:
        why = ("homicide and suicide are both supported with similar scores" if undetermined
               else "no manner is supported by the evidence")
        manner_rank.insert(0, dict(event="undetermined", score=None,
                                   reasons=[dict(clue=why, weight=0, markers=[])]))

    result = dict(scene=scene.scene_id, knowledge_version=kb.get("version"),
                  scene_graph_used=graph is not None, body_located=bool(graph and graph.get("body_located")),
                  clues=clues, mechanism=mech_rank, manner=manner_rank,
                  all_mechanism_scores={m["event"]: m["score"] for m in mech},
                  all_manner_scores=s,
                  summary=dict(manner=manner_rank[0]["event"], mechanism=mech_rank[0]["event"]))
    save_json(result, scene.out("reasoning", f"event_types_{version}.json"))
    LOG.info("Event types (%s): %s - manner %s, mechanism %s (%d clues)", version, scene.scene_id,
             result["summary"]["manner"], result["summary"]["mechanism"], len(clues))
    return result
