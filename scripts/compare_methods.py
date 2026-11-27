#!/usr/bin/env python
"""Compare all event-type methods on the labelled scenes in one table.

    python scripts/compare_methods.py

Methods found automatically: rule-based knowledge bases (v1 frozen, v2 post-hoc), every LLM run
(llm_<mode>_<model>_r<k>), and the two baselines (majority, keyword). For LLM runs with several
repeats, the mean and the range over repeats are shown. Main analysis = all labelled scenes;
secondary = without the pre-listed label/evidence mismatches. Also reports the LLM checks
(invented marker numbers, uncited reasons) as hallucination measures.
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fdt.utils import load_json  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from eval_event_types import keyword_baseline, rank_of  # noqa: E402


def evaluate(name, labels, scenes):
    rows = []
    for sid in scenes:
        p = ROOT / "outputs" / sid / "reasoning" / f"event_types_{name}.json"
        if not p.is_file():
            return None
        ev, lab = load_json(p), labels[sid]
        man = [m["event"] for m in ev["manner"]]
        mech = [m["event"] for m in ev["mechanism"]]
        rows.append(dict(mismatch=lab["prelisted_mismatch"] == "yes", rm=rank_of(lab["manner"], man),
                         rk=rank_of(lab["mechanism"], mech) if lab["mechanism"] != "unspecified" else "n/a",
                         inv=ev.get("n_invented_marker", 0), unc=ev.get("n_uncited_reason", 0),
                         fail=ev.get("parse_failed", False)))
    return rows


def baseline_rows(kind, labels, scenes):
    rows = []
    for sid in scenes:
        lab = labels[sid]
        facts = load_json(ROOT / "outputs" / sid / "reasoning" / "facts.json")["facts"]
        man, mech = (["homicide"], ["firearm"]) if kind == "majority" else keyword_baseline(facts)
        rows.append(dict(mismatch=lab["prelisted_mismatch"] == "yes", rm=rank_of(lab["manner"], man),
                         rk=rank_of(lab["mechanism"], mech) if lab["mechanism"] != "unspecified" else "n/a",
                         inv=0, unc=0, fail=False))
    return rows


def scores(rows):
    def part(sub):
        man = [r["rm"] for r in sub]
        mech = [r["rk"] for r in sub if r["rk"] != "n/a"]
        return (sum(1 for x in man if x == 1), len(man), sum(1 for x in mech if x == 1),
                sum(1 for x in mech if x and x <= 3), len(mech))
    return part(rows), part([r for r in rows if not r["mismatch"]])


def main():
    labels = {r["scene"]: r for r in csv.DictReader(open(ROOT / "data" / "labels" / "scene_types.csv", encoding="utf-8"))}
    scenes = sorted(s for s in labels if (ROOT / "outputs" / s / "reasoning" / "facts.json").is_file())
    if len(scenes) < len(labels):
        print(f"Note: {len(labels) - len(scenes)} labelled scene(s) without facts are skipped - run scripts/run_reasoning.py")
    names = sorted({p.stem[len("event_types_"):] for p in (ROOT / "outputs").glob("th_*/reasoning/event_types_*.json")})
    groups = defaultdict(list)                                   # repeats of one LLM setting together
    for n in names:
        groups[re.sub(r"_r\d+$", "", n)].append(n)
    table = []
    for kind in ("majority", "keyword"):
        table.append((f"baseline: {kind}", [baseline_rows(kind, labels, scenes)]))
    for g, members in sorted(groups.items()):
        runs = [r for r in (evaluate(m, labels, scenes) for m in members) if r is not None]
        if runs:
            table.append((g if not g.startswith("llm") else f"{g} (x{len(runs)})", runs))

    def fmt(vals):
        lo, hi, mean = min(vals), max(vals), sum(vals) / len(vals)
        return f"{mean:4.1f}" if lo == hi else f"{mean:4.1f} [{lo}-{hi}]"

    print(f"\n{'method':<44}{'MAIN manner':>15}{'mech top-1':>15}{'mech top-3':>15}   "
          f"{'SECONDARY manner':>17}{'mech top-1':>15}   invented/uncited/unreadable")
    for label, runs in table:
        S = [scores(r) for r in runs]
        n_m, n_k, n_m2, n_k2 = S[0][0][1], S[0][0][4], S[0][1][1], S[0][1][4]
        hall = (sum(sum(x["inv"] for x in r) for r in runs), sum(sum(x["unc"] for x in r) for r in runs),
                sum(sum(x["fail"] for x in r) for r in runs))
        print(f"{label:<44}{fmt([s[0][0] for s in S]) + f'/{n_m}':>15}{fmt([s[0][2] for s in S]) + f'/{n_k}':>15}"
              f"{fmt([s[0][3] for s in S]) + f'/{n_k}':>15}   {fmt([s[1][0] for s in S]) + f'/{n_m2}':>17}"
              f"{fmt([s[1][2] for s in S]) + f'/{n_k2}':>15}   "
              + ("-" if label.startswith(("baseline", "v1", "v2")) else f"{hall[0]}/{hall[1]}/{hall[2]}"))
    print("\nValues: correct scenes (mean over repeats [min-max]). 'invented' = cited marker numbers that do not exist,"
          "\n'uncited' = reasons without any marker, 'unreadable' = answers that were not valid JSON.")


if __name__ == "__main__":
    main()
