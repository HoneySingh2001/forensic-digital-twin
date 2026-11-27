"""Part 1, LLM comparison: event types from a large language model.

Two input modes (the labels are never given to the model):
  raw    the exhibit inventory as written (French + English) - "what an LLM makes of the text alone"
  facts  the structured facts (rule-based NLP) + the factual scene description from the 3D scene
         graph - "a grounded LLM"
The model must answer in a fixed JSON form: ranked manners and mechanisms from fixed lists,
each reason citing marker numbers. The answer is then CHECKED:
  * labels outside the allowed lists        -> dropped, counted as invalid_label
  * cited marker numbers not in the scene   -> counted as invented_marker (hallucination)
  * reasons citing no marker at all         -> counted as uncited_reason
  * unreadable answer                       -> parse_failed (scene counts as a miss)
The result is written in the same form as the rule-based ranking, so the same evaluation
script compares both: outputs/<scene>/reasoning/event_types_<name>.json
"""
from __future__ import annotations

import re

from ..utils import LOG, load_json, save_json
from .llm import LLMClient, LLMError, parse_json

MANNERS = ["homicide", "suicide", "drug_death", "crime_without_death", "undetermined"]
MECHANISMS = ["firearm", "sharp_force", "blunt_force", "asphyxia", "drugs_poisoning", "restraint_torture",
              "unspecified"]

SYSTEM = f"""You are assisting forensic investigators. You receive the exhibits documented at a crime scene.
Infer what kind of event the evidence supports. Use ONLY the information given; do not invent exhibits.

Answer with ONE JSON object and nothing else, in exactly this form:
{{"manner": [{{"label": "<one of {MANNERS}>", "reasons": [{{"text": "<short reason>", "markers": [<marker numbers>]}}]}}],
 "mechanism": [{{"label": "<one of {MECHANISMS}>", "reasons": [{{"text": "<short reason>", "markers": [<marker numbers>]}}]}}]}}

Rules:
- List every manner and every mechanism the evidence supports, MOST LIKELY FIRST (at most 4 each).
- manner: homicide = killed by another person; suicide = self-inflicted; drug_death = (accidental) overdose;
  crime_without_death = e.g. robbery, no death; undetermined = the evidence does not decide between options.
- mechanism: how harm was caused; unspecified = the evidence does not show a mechanism.
- Every reason must cite the marker numbers of the exhibits it is based on."""


def build_input(scene, mode: str) -> tuple[str, set[int]]:
    facts = load_json(scene.out("reasoning", "facts.json"))["facts"]
    markers = {f["marker"] for f in facts}
    if mode == "raw":
        lines = [f"Marker {f['marker']}: FR: {f['text_fr']} | EN: {f['text_en']}" for f in facts]
        return "Exhibit inventory:\n" + "\n".join(lines), markers
    lines = []
    for f in facts:
        attrs = ", ".join(f"{k}={v}" for k, v in f["attributes"].items() if k != "message_text")
        if f["attributes"].get("message_text"):
            attrs += f', message text="{f["attributes"]["message_text"]}"'
        inf = ", ".join(f"{k}={v['value']} ({v['confidence']}, inferred)" for k, v in f["inferred"].items())
        lines.append(f"Marker {f['marker']}: type={f['type']}"
                     + (f" (also {', '.join(f['secondary_types'])})" if f["secondary_types"] else "")
                     + (f"; {attrs}" if attrs else "") + (f"; {inf}" if inf else ""))
    text = "Structured exhibit facts:\n" + "\n".join(lines)
    gp = scene.out_dir / "reasoning" / "scene_graph.json"
    if gp.is_file():
        text += "\n\nMeasured scene description (3D reconstruction):\n" + "\n".join(load_json(gp)["description"])
    return text, markers


def _ranking(items, allowed, markers, flags):
    out, seen = [], set()
    for it in items if isinstance(items, list) else []:
        lab = str(it.get("label", "")).strip().lower().replace(" ", "_").replace("-", "_")
        if lab not in allowed:
            flags["invalid_label"].append(lab)
            continue
        if lab in seen:
            continue
        seen.add(lab)
        reasons = []
        for r in it.get("reasons", []) or []:
            ms = []
            for m in r.get("markers", []) or []:
                try:
                    m = int(re.sub(r"\D", "", str(m)))
                except ValueError:
                    continue
                (ms if m in markers else flags["invented_marker"]).append(m)
            if not ms:
                flags["uncited_reason"].append(str(r.get("text", ""))[:80])
            reasons.append(dict(clue=str(r.get("text", "")), weight=0, markers=sorted(set(ms))))
        out.append(dict(event=lab, score=None, reasons=reasons))
    return out


def llm_event_types(scene, cfg: dict, mode: str, name: str, client: LLMClient | None = None) -> dict:
    client = client or LLMClient(cfg)
    user, markers = build_input(scene, mode)
    flags = dict(invalid_label=[], invented_marker=[], uncited_reason=[])
    raw, parsed, err = None, None, None
    # A failing SERVER (not reachable, crashed, out of memory) is not a model result: stop, save nothing.
    # Only a model ANSWER that cannot be read counts as 'unreadable' in the comparison.
    raw = client.chat(SYSTEM, user)                         # raises LLMError -> run stops
    parsed = parse_json(raw)
    if parsed is None and err is None:
        err = "answer was not valid JSON"
    manner = _ranking((parsed or {}).get("manner"), MANNERS, markers, flags)
    mech = _ranking((parsed or {}).get("mechanism"), MECHANISMS, markers, flags)
    if not mech:
        mech = [dict(event="unspecified", score=None, reasons=[])]
    if not manner:
        manner = [dict(event="undetermined", score=None, reasons=[])]
    result = dict(scene=scene.scene_id, knowledge_version=name, source="llm",
                  llm=dict(provider=client.provider, model=client.model, mode=mode, temperature=client.temperature,
                           seconds=round(getattr(client, "last_seconds", 0), 1), error=err, raw_answer=raw,
                           prompt_chars=len(SYSTEM) + len(user)),
                  checks={k: v for k, v in flags.items()},
                  n_invalid_label=len(flags["invalid_label"]), n_invented_marker=len(flags["invented_marker"]),
                  n_uncited_reason=len(flags["uncited_reason"]), parse_failed=parsed is None,
                  mechanism=mech, manner=manner,
                  summary=dict(manner=manner[0]["event"], mechanism=mech[0]["event"]))
    save_json(result, scene.out("reasoning", f"event_types_{name}.json"))
    LOG.info("LLM %s (%s): %s - manner %s, mechanism %s; invented markers %d, uncited reasons %d%s",
             client.model, mode, scene.scene_id, result["summary"]["manner"], result["summary"]["mechanism"],
             result["n_invented_marker"], result["n_uncited_reason"], f"; ERROR {err}" if err else "")
    return result
