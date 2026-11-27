#!/usr/bin/env python
"""Print the ranked scenarios of a scene.   python scripts/show_scenarios.py th_0086"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
scene = sys.argv[1] if len(sys.argv) > 1 else "th_0086"
r = json.load(open(ROOT / "outputs" / scene / "scenarios" / "scenarios.json", encoding="utf-8"))
print("templates:", ", ".join(r["templates"]))
if r["excluded_entries"]:
    print("excluded entries:", "; ".join(f"{e['entry']} ({', '.join(e['reasons'])})" for e in r["excluded_entries"]))
if r.get("template_best"):
    print("\nBest score per explanation:")
    for b in r["template_best"]:
        print(f"   {b['score']:>6}  {b['title']}{'   <- tied for first' if b['tied_for_first'] and sum(x['tied_for_first'] for x in r['template_best']) > 1 else ''}")
print()
for s in r["scenarios"]:
    c = s["counts"]
    print(f"#{s['rank']:<3}{s['score']:>6}  {s['title']}")
    print(f"       explained {c['explained']}, weak {c['weak']}, contradicted {c['contradicted']}, "
          f"unexplained {c['unexplained']}")
    for a in s["assumptions"]:
        print(f"       assumption: {a}")
print("\nTop scenario:\n" + r["scenarios"][0]["narrative"])
