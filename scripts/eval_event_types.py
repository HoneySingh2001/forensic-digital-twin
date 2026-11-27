#!/usr/bin/env python
"""Part 3 (objective part): compare the ranked event types with the scene labels.

    python scripts/eval_event_types.py

Reads data/labels/scene_types.csv (the answers - used ONLY here, never as input) and
outputs/<scene>/reasoning/event_types.json. Reports, for manner and for mechanism:
  top-1   share of scenes where the label is ranked first
  top-3   share where it is among the first three (mechanism)
  MRR     mean reciprocal rank (1 = always first, 0 = never listed)
for the method and two baselines:
  majority  always the most common label (manner: homicide, mechanism: firearm)
  keyword   first matching keyword type (firearm/ammunition > sharp > ligature > drugs), manner homicide
Main analysis: all labelled scenes. Secondary (pre-specified): without the scenes marked
prelisted_mismatch=yes. Writes outputs/reasoning/event_type_evaluation.csv (one row per scene).
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fdt.utils import load_json  # noqa: E402

LABELS = ROOT / "data" / "labels" / "scene_types.csv"


def rank_of(label, ranking):
    return ranking.index(label) + 1 if label in ranking else None


def keyword_baseline(facts):
    types = {t for f in facts for t in [f["type"], *f["secondary_types"]]}
    if types & {"firearm", "ammunition"}:
        mech = "firearm"
    elif "sharp_instrument" in types:
        mech = "sharp_force"
    elif "ligature_restraint" in types:
        mech = "asphyxia"
    elif types & {"drug_or_medication", "chemical"}:
        mech = "drugs_poisoning"
    else:
        mech = "unspecified"
    return ["homicide"], [mech]


def metrics(rows, key, k=3):
    rs = [r[key] for r in rows]
    n = len(rs)
    if not n:
        return dict(n=0)
    return dict(n=n, top1=sum(1 for r in rs if r == 1), topk=sum(1 for r in rs if r and r <= k),
                mrr=round(sum(1 / r for r in rs if r) / n, 3))


def fmt(m, k=True):
    if not m.get("n"):
        return "-"
    s = f"top-1 {m['top1']}/{m['n']} ({100 * m['top1'] / m['n']:.0f} %)"
    if k:
        s += f"  top-3 {m['topk']}/{m['n']}"
    return s + f"  MRR {m['mrr']:.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", nargs="*")
    ap.add_argument("--knowledge", default="v2", help="knowledge-base version to evaluate (v1 = frozen original)")
    a = ap.parse_args()
    labels = {r["scene"]: r for r in csv.DictReader(open(LABELS, encoding="utf-8"))}
    scenes = a.scenes or sorted(labels)
    rows = []
    for sid in scenes:
        p = ROOT / "outputs" / sid / "reasoning" / f"event_types_{a.knowledge}.json"
        if not p.is_file():
            print(f"{sid}: no event_types.json - run scripts/run_reasoning.py first")
            continue
        ev, lab = load_json(p), labels[sid]
        facts = load_json(ROOT / "outputs" / sid / "reasoning" / "facts.json")["facts"]
        man = [m["event"] for m in ev["manner"]]
        mech = [m["event"] for m in ev["mechanism"]]
        kb_man, kb_mech = keyword_baseline(facts)
        has_mech = lab["mechanism"] != "unspecified"
        rows.append(dict(
            scene=sid, prelisted_mismatch=lab["prelisted_mismatch"] == "yes",
            label_manner=lab["manner"], label_mechanism=lab["mechanism"],
            pred_manner=" > ".join(man), pred_mechanism=" > ".join(mech),
            rank_manner=rank_of(lab["manner"], man),
            rank_mechanism=rank_of(lab["mechanism"], mech) if has_mech else "n/a",
            maj_manner=1 if lab["manner"] == "homicide" else None,
            maj_mechanism=(1 if lab["mechanism"] == "firearm" else None) if has_mech else "n/a",
            kw_manner=rank_of(lab["manner"], kb_man),
            kw_mechanism=rank_of(lab["mechanism"], kb_mech) if has_mech else "n/a",
            top_reasons_manner="; ".join(f"{r['weight']:+} {r['clue']}" for r in ev["manner"][0]["reasons"][:4]),
            top_reasons_mechanism="; ".join(f"{r['weight']:+} {r['clue']}" for r in ev["mechanism"][0]["reasons"][:4])))

    out = ROOT / "outputs" / "reasoning" / f"event_type_evaluation_{a.knowledge}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nKnowledge base {a.knowledge}" + ("  (POST-HOC correction - report separately from v1)"
                                               if a.knowledge != "v1" else "  (frozen original)"))
    print(f"\n{'scene':<9}{'label manner':<20}{'predicted manner (ranked)':<44}{'rank':>5}   "
          f"{'label mechanism':<18}{'predicted mechanism':<40}{'rank':>5}")
    for r in rows:
        print(f"{r['scene']:<9}{r['label_manner']:<20}{r['pred_manner'][:43]:<44}{str(r['rank_manner'] or '-'):>5}   "
              f"{r['label_mechanism']:<18}{r['pred_mechanism'][:39]:<40}{str(r['rank_mechanism'] or '-'):>5}"
              f"{'  *' if r['prelisted_mismatch'] else ''}")
    print("  * = pre-listed label/evidence mismatch (excluded in the secondary analysis)")

    for title, subset in (("MAIN: all scenes", rows),
                          ("SECONDARY (pre-specified): without pre-listed mismatches",
                           [r for r in rows if not r["prelisted_mismatch"]])):
        mrows = [r for r in subset if r["rank_mechanism"] != "n/a"]
        print(f"\n{title}")
        print(f"  manner     method   {fmt(metrics(subset, 'rank_manner'), k=False)}")
        print(f"             majority {fmt(metrics(subset, 'maj_manner'), k=False)}")
        print(f"             keyword  {fmt(metrics(subset, 'kw_manner'), k=False)}")
        print(f"  mechanism  method   {fmt(metrics(mrows, 'rank_mechanism'))}")
        print(f"             majority {fmt(metrics(mrows, 'maj_mechanism'))}")
        print(f"             keyword  {fmt(metrics(mrows, 'kw_mechanism'))}")
    print(f"\nPer-scene table: {out}")


if __name__ == "__main__":
    main()
