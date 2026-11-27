#!/usr/bin/env python
"""Run the whole evaluation on many scenes, with repeated reconstructions.

    python scripts/run_batch.py --repeats 3                    # every scene in scenes.yaml
    python scripts/run_batch.py --scenes th_0083 th_0084 --repeats 3
    python scripts/run_batch.py --summary-only                 # just rebuild the tables
    python scripts/run_batch.py --revalidate                   # keep reconstructions, redo validation

Per scene (once):  ingest -> marker detection -> marker numbers
Per repeat r:      sparse reconstruction (COLMAP seed r) -> evidence -> scan markers -> validation
                   The learned features/matches are computed once and reused by the repeats,
                   so repeats only cost the COLMAP part.
Finished runs are skipped (resume after a crash or a reboot); --force recomputes them.
A failure in one scene is recorded and the batch continues with the next scene.

Outputs (outputs/batch/):
  runs.csv     one row per scene and repeat
  summary.csv  one row per scene: mean and standard deviation over the repeats
               (coverage from every run; accuracy only from runs with a reliable validation -
               runs with fewer than 3 usable markers cannot be validated and are counted as such)
  plus a printed overview of the test scenes
"""
import argparse
import csv
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fdt.analysis.marker_numbers import run_marker_numbers  # noqa: E402
from fdt.analysis.markers import run_markers                # noqa: E402
from fdt.evidence.localize import localize_evidence         # noqa: E402
from fdt.ingest.run import ingest_scene                     # noqa: E402
from fdt.reconstruction.sparse import run_sparse            # noqa: E402
from fdt.utils import LOG, load_json, load_scene, load_yaml, setup_logging  # noqa: E402
from fdt.validation.align import validate                   # noqa: E402
from fdt.validation.scan_markers import find_scan_markers   # noqa: E402

OUT = ROOT / "outputs" / "batch"
FIELDS = ["scene", "split", "repeat", "status", "reliable", "photos", "registered", "points", "reproj_px",
          "items", "located", "markers_validated", "marker_err_median_cm", "marker_err_mean_cm",
          "marker_err_max_cm", "scale_err_pct", "distance_err_median_pct", "surface_median_cm",
          "surface_within_2cm_pct", "minutes", "error"]


def ids_for(scene) -> str:
    return "gt" if (scene.scene_cfg.get("annotations") or {}).get("marker_ids") else "ocr"


def collect(scene, run: str, ids: str) -> dict:
    rec = {}
    sp = scene.out_dir / "reconstruction" / f"sparse_{run}" / "sparse_report.json"
    if sp.is_file():
        r = load_json(sp)
        rec.update(photos=r["n_photos"], registered=r["registered_in_best"],
                   points=r["best_summary"]["n_points"], reproj_px=r["best_summary"]["mean_reproj_error_px"])
    ev = scene.out_dir / "evidence" / f"evidence_{run}_{ids}.json"
    if ev.is_file():
        s = load_json(ev)["summary"]
        rec.update(items=s["n_inventory"], located=s["n_located"] + s["n_located_weak"])
    va = scene.out_dir / "validation" / f"validation_{run}_{ids}.json"
    if va.is_file():
        v = load_json(va)
        loo = v.get("marker_loo_stats_m") or {}
        rec["reliable"] = v.get("reliable", True)
        rec.update(markers_validated=len(v["markers_common"]),
                   marker_err_median_cm=round(100 * loo["median"], 2) if loo else None,
                   marker_err_mean_cm=round(100 * loo["mean"], 2) if loo else None,
                   marker_err_max_cm=round(100 * loo["max"], 2) if loo else None,
                   scale_err_pct=(v.get("scale") or {}).get("estimate_error_pct"),
                   distance_err_median_pct=(v.get("pairwise_abs_error_pct") or {}).get("median"),
                   surface_median_cm=round(100 * v["sparse_points_to_scan_m"]["median"], 2),
                   surface_within_2cm_pct=v["sparse_points_to_scan_m"].get("within_2cm_pct"))
    return rec


def reference_ready(scene) -> bool:
    mode = scene.scene_cfg.get("reference_markers", scene.cfg["validation"].get("reference_markers", "auto"))
    if mode != "auto":
        return True
    f = scene.data_dir / "annotations" / "scan_markers_auto.csv"
    return f.is_file() and sum(1 for _ in open(f, encoding="utf-8")) >= 4      # header + >= 3 markers


def run_scene(sid: str, repeats: int, variant: str, force: bool, revalidate: bool = False) -> list[dict]:
    scene = load_scene(sid)
    setup_logging(scene.out_dir / "pipeline.log")
    split = scene.scene_cfg.get("split", "")
    ids = ids_for(scene)
    rows = []
    try:                                                                  # ---- once per scene
        if force or not (scene.out_dir / "ingest" / "scene.json").is_file():
            ingest_scene(scene)
        if force or not (scene.out_dir / "analysis" / "markers.json").is_file():
            run_markers(scene)
        if ids == "ocr" and (force or not (scene.out_dir / "analysis" / "marker_numbers.json").is_file()):
            run_marker_numbers(scene)
    except Exception as exc:
        LOG.error("%s: preparation failed: %s", sid, exc)
        return [dict(scene=sid, split=split, repeat=0, status="failed_preparation", error=str(exc)[:200])]

    for r in range(1, repeats + 1):                                       # ---- per repeat
        run = f"{variant}_r{r}"
        done = (scene.out_dir / "validation" / f"validation_{run}_{ids}.json").is_file()
        has_model = (scene.out_dir / "reconstruction" / f"sparse_{run}" / "models_txt" / "0").is_dir()
        row = dict(scene=sid, split=split, repeat=r)
        t0 = time.perf_counter()
        if done and not force and not revalidate:
            c = collect(scene, run, ids)
            row.update(status="ok (cached)" if c.get("reliable", True) else "unreliable (cached)", **c)
            rows.append(row)
            continue
        stage = "sparse"
        try:
            if not (revalidate and has_model):
                run_sparse(scene, variant, run_name=run, seed=r)
            stage = "evidence"
            localize_evidence(scene, run, ids)
            stage = "scan markers"
            if not reference_ready(scene):
                find_scan_markers(scene, run, ids)
            stage = "validation"
            rep = validate(scene, run, ids)
            if r > 1:                         # repeats: the database is not needed afterwards
                db = scene.out_dir / "reconstruction" / f"sparse_{run}" / "database.db"
                if db.is_file():
                    db.unlink()
            row["status"] = "ok" if rep.get("reliable", True) else "unreliable: " + "; ".join(rep["unreliable_reasons"])
        except Exception as exc:
            LOG.error("%s repeat %d failed at %s: %s", sid, r, stage, exc)
            LOG.debug(traceback.format_exc())
            row.update(status=f"failed at {stage}", error=str(exc)[:200])
        row["minutes"] = round((time.perf_counter() - t0) / 60, 1)
        row.update(collect(scene, run, ids))
        rows.append(row)
    return rows


def write_tables(rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "runs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    metrics = ["registered", "located", "markers_validated", "marker_err_median_cm", "marker_err_max_cm",
               "scale_err_pct", "distance_err_median_pct", "surface_median_cm"]
    summary = []
    for sid in sorted({r["scene"] for r in rows}):
        rs = [r for r in rows if r["scene"] == sid and str(r.get("status", "")).startswith("ok")]
        all_rs = [r for r in rows if r["scene"] == sid]
        rec = dict(scene=sid, split=all_rs[0].get("split", ""), runs_ok=len(rs), runs=len(all_rs),
                   photos=all_rs[0].get("photos"), items=all_rs[0].get("items"))
        for m in metrics:
            # coverage (photos registered, items located) counts every run that got that far;
            # accuracy only counts runs whose validation is reliable
            src = all_rs if m in ("registered", "located") else rs
            vals = [float(r[m]) for r in src if r.get(m) not in (None, "")]
            rec[f"{m}_mean"] = round(float(np.mean(vals)), 2) if vals else None
            rec[f"{m}_sd"] = round(float(np.std(vals, ddof=1)), 2) if len(vals) > 1 else None
        summary.append(rec)
    if summary:
        with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)

    def ms(rec, m, nd=1):
        mu, sd = rec.get(f"{m}_mean"), rec.get(f"{m}_sd")
        return "-" if mu is None else (f"{mu:.{nd}f}" + (f"±{sd:.{nd}f}" if sd is not None else ""))

    print(f"\n{'scene':<9}{'split':<6}{'runs':>5} {'reg/photos':>11} {'located/items':>14} "
          f"{'marker err cm':>14} {'scale %':>11} {'dist %':>9} {'surf cm':>9}")
    for rec in summary:
        print(f"{rec['scene']:<9}{rec['split']:<6}{rec['runs_ok']:>2}/{rec['runs']:<2} "
              f"{ms(rec, 'registered', 0):>6}/{rec['photos'] or '-':<4} {ms(rec, 'located', 0):>7}/{rec['items'] or '-':<6} "
              f"{ms(rec, 'marker_err_median_cm'):>14} {ms(rec, 'scale_err_pct'):>11} "
              f"{ms(rec, 'distance_err_median_pct'):>9} {ms(rec, 'surface_median_cm'):>9}")
    test = [r for r in summary if r["split"] == "test" and r["marker_err_median_cm_mean"] is not None]
    if test:
        med = lambda m: float(np.median([r[f"{m}_mean"] for r in test if r[f"{m}_mean"] is not None]))
        print(f"\nTest scenes with results: {len(test)}. Medians over scenes: marker error "
              f"{med('marker_err_median_cm'):.1f} cm, scale error {med('scale_err_pct'):+.1f} %, "
              f"distance error {med('distance_err_median_pct'):.1f} %, surface {med('surface_median_cm'):.1f} cm")
    print(f"\nTables: {OUT / 'runs.csv'} and {OUT / 'summary.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", nargs="*", help="scene ids (default: all in config/scenes.yaml)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--variant", default="superpoint_masked")
    ap.add_argument("--force", action="store_true", help="recompute finished runs")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--revalidate", action="store_true",
                    help="keep the existing reconstructions; redo evidence, scan markers and validation")
    a = ap.parse_args()
    scenes = a.scenes or list(load_yaml(ROOT / "config" / "scenes.yaml").keys())

    all_rows = []
    for i, sid in enumerate(scenes, 1):
        print(f"\n######## scene {sid} ({i}/{len(scenes)}) ########")
        if a.summary_only:
            scene = load_scene(sid)
            ids = ids_for(scene)
            for r in range(1, a.repeats + 1):
                run = f"{a.variant}_r{r}"
                rec = collect(scene, run, ids)
                if rec:
                    st = ("ok" if rec.get("reliable", True) else "unreliable") if "marker_err_median_cm" in rec \
                        else "incomplete"
                    all_rows.append(dict(scene=sid, split=scene.scene_cfg.get("split", ""), repeat=r,
                                         status=st, **rec))
            continue
        try:
            all_rows += run_scene(sid, a.repeats, a.variant, a.force, a.revalidate)
        except Exception as exc:                                           # e.g. missing data folder
            print(f"{sid}: skipped - {exc}")
            all_rows.append(dict(scene=sid, repeat=0, status="skipped", error=str(exc)[:200]))
        write_tables(all_rows)                                             # tables after every scene
    write_tables(all_rows)


if __name__ == "__main__":
    main()
