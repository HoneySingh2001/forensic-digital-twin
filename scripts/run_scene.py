#!/usr/bin/env python
"""Run the pipeline for one scene.

    python scripts/run_scene.py --scene th_0082 --steps ingest
    python scripts/run_scene.py --scene th_0082 --steps ingest --no-scan
    python scripts/run_scene.py --scene th_0082 --steps markers
    python scripts/run_scene.py --scene th_0082 --steps sparse
    python scripts/run_scene.py --scene th_0082 --steps evidence --ids gt
    python scripts/run_scene.py --scene th_0082 --steps scanmarkers validate --ids gt
    python scripts/run_scene.py --scene th_0082 --steps viewer --variant superpoint_masked --ids gt
    python scripts/run_scene.py --scene th_0082 --steps sparse --variant focal

More steps (analysis, selection, reconstruction, ...) are added as we build them.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # make 'fdt' importable

from fdt.ingest.run import ingest_scene          # noqa: E402
from fdt.analysis.markers import run_markers      # noqa: E402
from fdt.analysis.marker_numbers import run_marker_numbers  # noqa: E402
from fdt.reconstruction.sparse import run_sparse  # noqa: E402
from fdt.evidence.localize import localize_evidence  # noqa: E402
from fdt.validation.align import validate         # noqa: E402
from fdt.validation.scan_markers import find_scan_markers  # noqa: E402
from fdt.package.viewer import write_viewer      # noqa: E402
from fdt.scenarios.paths import compute_paths     # noqa: E402
from fdt.scenarios.generate import generate_scenarios  # noqa: E402
from fdt.utils import load_scene, setup_logging  # noqa: E402

STEPS = ["ingest", "markers", "numbers", "sparse", "evidence", "scanmarkers", "validate", "paths", "scenarios", "viewer"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="scene id from config/scenes.yaml, e.g. th_0082")
    ap.add_argument("--steps", nargs="+", default=["ingest"], choices=STEPS)
    ap.add_argument("--variant", default="baseline",
                    help="reconstruction variant from config/default.yaml (baseline, focal, ...)")
    ap.add_argument("--ids", choices=["gt", "ocr"], default=None,
                    help="evidence step: marker numbers from hand labels (gt) or automatic reading (ocr)")
    ap.add_argument("--grammar", default=None, help="scenario grammar version (default from config), e.g. grammar_v2")
    ap.add_argument("--no-scan", action="store_true",
                    help="ingest: skip the laser scan; viewer: leave out the laser-scan validation layer")
    a = ap.parse_args()

    scene = load_scene(a.scene)
    setup_logging(scene.out_dir / "pipeline.log")
    if "ingest" in a.steps:
        ingest_scene(scene, with_scan=not a.no_scan)
    if "markers" in a.steps:
        run_markers(scene)
    if "numbers" in a.steps:
        run_marker_numbers(scene)
    if "sparse" in a.steps:
        run_sparse(scene, a.variant)
    if "evidence" in a.steps:
        localize_evidence(scene, None if a.variant == "baseline" else a.variant, a.ids)
    if "scanmarkers" in a.steps:
        find_scan_markers(scene, None if a.variant == "baseline" else a.variant, a.ids)
    if "validate" in a.steps:
        validate(scene, None if a.variant == "baseline" else a.variant, a.ids)
    if "paths" in a.steps:
        v = None if a.variant == "baseline" else a.variant
        compute_paths(scene, v or scene.cfg["evidence"]["model_variant"],
                      a.ids or ("gt" if (scene.scene_cfg.get("annotations") or {}).get("marker_ids") else "ocr"))
    if "scenarios" in a.steps:
        generate_scenarios(scene, grammar=a.grammar)
    if "viewer" in a.steps:
        write_viewer(scene, None if a.variant == "baseline" else a.variant, a.ids, with_scan=not a.no_scan)


if __name__ == "__main__":
    main()
