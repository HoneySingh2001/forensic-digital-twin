#!/usr/bin/env python
"""Accuracy of automatic marker-number reading against hand labels.

    python scripts/eval_marker_numbers.py --scene th_0082

For every hand-labelled marker, the nearest automatic detection is looked up and
its reading compared:  correct | wrong number | unread (no number given).
Only photos that have hand labels are evaluated.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fdt.utils import load_json, load_scene  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    a = ap.parse_args()
    scene = load_scene(a.scene)
    gt = load_json(scene.data(scene.scene_cfg["annotations"]["marker_ids"]))["photos"]
    ocr = load_json(scene.out_dir / "analysis" / "marker_numbers.json")["photos"]

    outcome, wrong = Counter(), []
    for photo, labels in gt.items():
        dets = ocr.get(photo, {}).get("markers", [])
        for lab in labels:
            if not dets:
                outcome["not_detected"] += 1
                continue
            d = min(dets, key=lambda m: np.hypot(m["center"][0] - lab["center"][0], m["center"][1] - lab["center"][1]))
            if d.get("number") is None:
                outcome["unread"] += 1
            elif d["number"] == lab["number"]:
                outcome["correct"] += 1
            else:
                outcome["wrong"] += 1
                wrong.append(f"{photo}: label {lab['number']}, read {d['number']} ({d.get('confidence')})")
    n = sum(outcome.values())
    print(f"Hand-labelled markers: {n}")
    for k in ("correct", "wrong", "unread", "not_detected"):
        print(f"  {k:<13}{outcome[k]:>4}  ({100 * outcome[k] / max(1, n):.0f} %)")
    read = outcome["correct"] + outcome["wrong"]
    if read:
        print(f"Precision of the readings that were made: {100 * outcome['correct'] / read:.0f} %")
    for w in wrong:
        print("  wrong:", w)


if __name__ == "__main__":
    main()
