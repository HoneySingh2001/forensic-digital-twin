#!/usr/bin/env python
"""Compare all sparse-reconstruction variants of one scene in a table.

    python scripts/compare_sparse.py --scene th_0082
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    a = ap.parse_args()
    base = ROOT / "outputs" / a.scene / "reconstruction"
    reports = sorted(base.glob("sparse_*/sparse_report.json"))
    if not reports:
        sys.exit(f"No sparse reports in {base}")
    print(f"{'variant':<22}{'registered':>12}{'models':>8}{'points':>9}{'reproj px':>11}{'track':>7}{'time s':>8}")
    for p in reports:
        r = json.loads(p.read_text(encoding="utf-8"))
        s, t = r["best_summary"], r["times"]
        print(f"{r['run']:<22}{r['registered_in_best']:>6} / {r['n_photos']:<3}{r['n_models']:>8}"
              f"{s['n_points']:>9}{(s['mean_reproj_error_px'] or 0):>11.2f}{(s['mean_track_length'] or 0):>7.1f}"
              f"{sum(t.values()):>8.0f}")
    print("\nRegistered photos per variant:")
    for p in reports:
        r = json.loads(p.read_text(encoding="utf-8"))
        print(f"  {r['run']:<22}" + ", ".join(ph["name"][-10:-4] for ph in r["photos"] if ph["registered"]))


if __name__ == "__main__":
    main()
