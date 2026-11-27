"""
Figure: leave-one-out evidence position error of every marker, per validated scene.

Reads the validation reports outputs/<scene>/validation/validation_superpoint_masked_r*_*.json,
keeps only reliable runs, and takes for each marker the median error over those runs.
Markers rejected as outliers by the robust alignment are shown as open symbols.

Usage (project root, .venv active):
    python make_error_figure.py
Outputs: figures/marker_errors.pdf and figures/marker_errors.png
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("outputs")
TRAIN = "th_0082"
TEST = ["th_0084", "th_0085", "th_0086", "th_0090", "th_0094", "th_0100"]   # in the summary
VARIANT = "superpoint_masked"


def load_scene(scene):
    """marker -> (median error in cm, is_outlier) over the reliable runs of one scene."""
    files = sorted((OUT / scene / "validation").glob(f"validation_{VARIANT}_r*_*.json"))
    if scene == TRAIN:                       # training scene: hand-labelled numbers if available
        gt = [f for f in files if f.stem.endswith("_gt")]
        files = gt or files
    else:
        ocr = [f for f in files if f.stem.endswith("_ocr")]
        files = ocr or files
    errs, outl = defaultdict(list), set()
    n_runs = 0
    for f in files:
        v = json.loads(f.read_text())
        if not v.get("reliable", True):
            continue
        n_runs += 1
        for m, e in (v.get("marker_loo_error_m") or {}).items():
            if e is not None:
                errs[int(m)].append(100 * float(e))
        for m, e in (v.get("marker_outlier_error_m") or {}).items():
            errs[int(m)].append(100 * float(e))
            outl.add(int(m))
    return {m: (float(np.median(e)), m in outl) for m, e in errs.items()}, n_runs


def main():
    scenes = [TRAIN] + TEST
    data = {s: load_scene(s) for s in scenes}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    rng = np.random.default_rng(0)
    all_test = []
    for i, s in enumerate(scenes):
        per_marker, n_runs = data[s]
        if not per_marker:
            print(f"{s}: no reliable validation found - skipped")
            continue
        vals = np.array([e for e, _ in per_marker.values()])
        if s != TRAIN:
            all_test.append(np.median(vals))
        x = i + rng.uniform(-0.15, 0.15, len(vals))
        for xi, (m, (e, is_out)) in zip(x, per_marker.items()):
            colour = "#7f7f7f" if s == TRAIN else "#1f77b4"
            ax.scatter(xi, e, s=28, zorder=3, edgecolor=colour,
                       facecolor="white" if is_out else colour)
        ax.hlines(np.median(vals), i - 0.3, i + 0.3, color="k", lw=1.5, zorder=4)
        print(f"{s}: {len(vals)} markers, median {np.median(vals):.1f} cm, "
              f"max {vals.max():.1f} cm, reliable runs {n_runs}")
    if all_test:
        med = float(np.median(all_test))
        ax.axhline(med, color="#d62728", ls="--", lw=1)
        ax.text(len(scenes) - 0.45, med, f" median of test scenes {med:.1f} cm",
                color="#d62728", va="bottom", ha="right", fontsize=8)
    ax.axvline(0.5, color="0.8", lw=0.8)
    ax.set_xticks(range(len(scenes)))
    ax.set_xticklabels([s.replace("th_", "") + ("\n(training)" if s == TRAIN else "")
                        for s in scenes], fontsize=8)
    ax.set_xlabel("Scene (th_)")
    ax.set_ylabel("Evidence position error (cm)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="0.92")
    handles = [plt.Line2D([], [], marker="o", ls="", color="#1f77b4", label="marker (test scene)"),
               plt.Line2D([], [], marker="o", ls="", markerfacecolor="white",
                          markeredgecolor="#1f77b4", label="outlier of robust alignment"),
               plt.Line2D([], [], color="k", lw=1.5, label="scene median")]
    ax.legend(handles=handles, fontsize=8, loc="upper left", frameon=False)
    fig.tight_layout()
    out = Path("figures"); out.mkdir(exist_ok=True)
    fig.savefig(out / "marker_errors.pdf")
    fig.savefig(out / "marker_errors.png", dpi=300)
    print("Saved figures/marker_errors.pdf and .png")


if __name__ == "__main__":
    main()