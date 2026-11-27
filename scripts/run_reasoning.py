#!/usr/bin/env python
"""Part 1: facts and scene graph for one or more scenes.

    python scripts/run_reasoning.py                         # all scenes, all steps
    python scripts/run_reasoning.py --steps graph --scenes th_0086

Steps
  facts  inventory text -> outputs/<scene>/reasoning/facts.json
  graph  facts + 3D positions -> outputs/<scene>/reasoning/scene_graph.json
  events clues + knowledge base -> outputs/<scene>/reasoning/event_types_<version>.json
         (python scripts/run_reasoning.py --steps events --knowledge v1 v2  -> both versions)
Overview tables: outputs/reasoning/facts_overview.csv and scene_graph_overview.csv
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fdt.reasoning.facts import extract_scene_facts, write_overview  # noqa: E402
from fdt.reasoning.scene_graph import build_scene_graph              # noqa: E402
from fdt.reasoning.event_types import rank_event_types              # noqa: E402
from fdt.utils import load_scene, load_yaml, setup_logging           # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", nargs="*")
    ap.add_argument("--knowledge", nargs="+", default=None,
                    help="knowledge-base version(s) for the events step, e.g. v1 v2 (default: config)")
    ap.add_argument("--steps", nargs="+", default=["facts", "graph", "events"],
                    choices=["facts", "graph", "events"])
    a = ap.parse_args()
    setup_logging()
    scenes = a.scenes or list(load_yaml(ROOT / "config" / "scenes.yaml").keys())
    facts, graphs = [], []
    for sid in scenes:
        try:
            scene = load_scene(sid)
            if "facts" in a.steps:
                facts.append(extract_scene_facts(scene))
            if "graph" in a.steps:
                graphs.append(build_scene_graph(scene))
            if "events" in a.steps:
                for v in (a.knowledge or [None]):
                    rank_event_types(scene, v)
        except FileNotFoundError as exc:
            print(f"{sid}: skipped ({exc})")
    out = ROOT / "outputs" / "reasoning"
    if facts:
        write_overview(facts, out / "facts_overview.csv")
    if graphs:
        with open(out / "scene_graph_overview.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["scene", "exhibits", "located", "body_located", "groups", "description"])
            for g in graphs:
                w.writerow([g["scene"], len(g["nodes"]), sum(1 for n in g["nodes"] if n["position_m"]),
                            g["body_located"], len(g["groups"]), " | ".join(g["description"])])
        print(f"\n{'scene':<9}{'exhibits':>9}{'located':>8}  body       groups")
        for g in graphs:
            n_loc = sum(1 for n in g["nodes"] if n["position_m"])
            body = "located" if g["body_located"] else ("not loc." if g["body_marker"] else "none")
            print(f"{g['scene']:<9}{len(g['nodes']):>9}{n_loc:>8}  {body:<10} {len(g['groups'])}")
        print(f"\nOverview: {out / 'scene_graph_overview.csv'}")


if __name__ == "__main__":
    main()
