#!/usr/bin/env python
"""Part 1, LLM comparison: run a language model on the event-type task.

    python scripts/run_llm.py                                  # both modes, 3 repeats, all labelled scenes
    python scripts/run_llm.py --modes facts --repeats 1 --scenes th_0086
    python scripts/run_llm.py --provider anthropic --model <model-name>   # a cloud model (needs a key)

Modes: raw (inventory text only) and facts (structured facts + measured scene description).
Results: outputs/<scene>/reasoning/event_types_llm_<mode>_<model>_r<k>.json, then compare all
methods with:   python scripts/compare_methods.py
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fdt.reasoning.llm import LLMClient, LLMError            # noqa: E402
from fdt.reasoning.llm_event_types import llm_event_types   # noqa: E402
from fdt.utils import load_scene, load_yaml, setup_logging  # noqa: E402


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", model.lower()).strip("-")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", nargs="*")
    ap.add_argument("--modes", nargs="+", default=["raw", "facts"], choices=["raw", "facts"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--provider")
    ap.add_argument("--model")
    a = ap.parse_args()
    setup_logging()
    cfg = dict(load_yaml(ROOT / "config" / "default.yaml")["llm"])
    if a.provider:
        cfg["provider"] = a.provider
    if a.model:
        cfg["model"] = a.model
    labels = ROOT / "data" / "labels" / "scene_types.csv"
    scenes = a.scenes or [r["scene"] for r in csv.DictReader(open(labels, encoding="utf-8"))]
    client = LLMClient(cfg)
    stats = defaultdict(lambda: defaultdict(list))
    tops = defaultdict(dict)
    for mode in a.modes:
        for k in range(1, a.repeats + 1):
            client.seed = (cfg.get("seed") or 0) + k - 1           # different seed per repeat
            name = f"llm_{mode}_{slug(cfg['model'])}_r{k}"
            for sid in scenes:
                try:
                    r = llm_event_types(load_scene(sid), cfg, mode, name, client)
                except LLMError as exc:
                    sys.exit(f"\nStopped at {sid} ({mode}, repeat {k}): {exc}\n"
                             "Nothing was saved for this scene. Fix the model server and run the same command again.")
                st = stats[mode]
                st["parse_failed"].append(r["parse_failed"])
                st["invented_marker"].append(r["n_invented_marker"])
                st["uncited_reason"].append(r["n_uncited_reason"])
                st["invalid_label"].append(r["n_invalid_label"])
                st["seconds"].append(r["llm"]["seconds"])
                tops[(mode, sid)][k] = (r["summary"]["manner"], r["summary"]["mechanism"])
    print(f"\nModel {cfg['provider']}:{cfg['model']}  ({len(scenes)} scenes x {a.repeats} repeats)")
    for mode, st in stats.items():
        n = len(st["parse_failed"])
        same = [len(set(v.values())) == 1 for (m, _), v in tops.items() if m == mode]
        print(f"  {mode:<6} unreadable answers {sum(st['parse_failed'])}/{n}  invented markers {sum(st['invented_marker'])}"
              f"  uncited reasons {sum(st['uncited_reason'])}  invalid labels {sum(st['invalid_label'])}"
              f"  same top answer in all repeats {sum(same)}/{len(same)}  mean {sum(st['seconds']) / n:.0f} s/scene")
    print("\nNow compare all methods:  python scripts/compare_methods.py")


if __name__ == "__main__":
    main()
