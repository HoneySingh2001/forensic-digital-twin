#!/usr/bin/env python
"""Part 1, step 3: extract structured facts from the exhibit inventories.

    python scripts/extract_facts.py                      # every scene in config/scenes.yaml
    python scripts/extract_facts.py --scenes th_0086 th_0093

Writes outputs/<scene>/reasoning/facts.json and one overview table of all scenes:
outputs/reasoning/facts_overview.csv (open it in Excel to check every fact by eye).
Needs only the ingest step (the inventory is read from outputs/<scene>/ingest/scene.json).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fdt.reasoning.facts import extract_scene_facts, write_overview  # noqa: E402
from fdt.utils import load_scene, load_yaml, setup_logging           # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", nargs="*")
    a = ap.parse_args()
    setup_logging()
    scenes = a.scenes or list(load_yaml(ROOT / "config" / "scenes.yaml").keys())
    results = []
    for sid in scenes:
        try:
            results.append(extract_scene_facts(load_scene(sid)))
        except FileNotFoundError as exc:
            print(f"{sid}: skipped ({exc})")
    out = ROOT / "outputs" / "reasoning" / "facts_overview.csv"
    write_overview(results, out)
    n = sum(r["n_items"] for r in results)
    print(f"\n{len(results)} scenes, {n} exhibits, {sum(r['n_flags'] for r in results)} EN/FR flags")
    print(f"Overview: {out}")


if __name__ == "__main__":
    main()
