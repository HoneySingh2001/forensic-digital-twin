#!/usr/bin/env python
"""Prepare many scenes at once from the downloaded dataset.

    python scripts/setup_scenes.py --source "D:/FFS" --dry-run      # only report what is there
    python scripts/setup_scenes.py --source "D:/FFS"                # copy and register

If the dataset keeps photos, scans and inventories in separate folders (each with its own
th_XXXX sub-folders), give all of them; files are merged per scene:
    python scripts/setup_scenes.py --source "D:/.../img" "D:/.../scan" "D:/.../ipc" --dry-run

For every folder th_XXXX in --source (searched recursively, any sub-folder layout):
  * documentation photos (*.jpg, not pano_*)  -> copied to data/th_XXXX/photos/
  * inventory spreadsheets (*.xlsx)           -> copied to data/th_XXXX/inventory/
                                                 (English / French recognised by their words)
  * panoramas (pano_*.jpg)                    -> copied to data/th_XXXX/panoramas/
  * laser scans (*.las)                       -> NOT copied (about 1 GB each): referenced by
                                                 their full path, after checking they are valid
Only usable scenes (photos + inventory + a valid scan) are added. Scenes already in
config/scenes.yaml are never changed. New scenes are appended with
split: test, because all methods and settings were fixed on th_0082 (training scene).
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fdt.ingest.inventory import read_inventory_xlsx  # noqa: E402
from fdt.ingest.scan import check_las                  # noqa: E402
from fdt.utils import load_yaml                        # noqa: E402

FRENCH = {"de", "du", "des", "la", "le", "les", "au", "sol", "sur", "avec", "rougeatre", "rougeâtre", "casse",
          "cassé", "petite", "cuillere", "cuillère", "assiette", "corps", "pelle", "douille", "cheveu", "pull"}


def language(path: Path) -> str:
    words = " ".join(read_inventory_xlsx(path).values()).lower()
    toks = re.findall(r"[a-zàâçéèêëîïôûùüÿ]+", words)
    return "fr" if sum(t in FRENCH for t in toks) >= max(1, len(toks) // 10) else "en"


def copy_new(src: Path, dst_dir: Path, name: str | None = None) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / (name or src.name)
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copy2(src, dst)
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, nargs="+",
                    help="one or more folders containing th_XXXX scene folders (searched recursively)")
    ap.add_argument("--scenes", nargs="*", help="only these scene ids (default: all found)")
    ap.add_argument("--dry-run", action="store_true", help="report only, copy nothing, change nothing")
    a = ap.parse_args()

    # Collect files per scene from any layout:
    #  - files inside a th_XXXX folder belong to that scene (e.g. img/th_0083/IMG_....jpg)
    #  - files whose NAME contains the scene id belong to it (e.g. IPC_ENG/IPC_Th_0083.xlsx,
    #    pano/pano_th_0083_coul.jpg, scan/th_0083_nb.las)
    by_scene: dict[str, set[Path]] = {}
    for src in a.source:
        for p in Path(src).rglob("*"):
            if not p.is_file():
                continue
            m = re.search(r"th_?(\d{4})", p.name, re.I)
            if m:
                by_scene.setdefault(f"th_{m.group(1)}", set()).add(p)
                continue
            for parent in p.parents:
                if re.fullmatch(r"th_\d{4}", parent.name, re.I):
                    by_scene.setdefault(parent.name.lower(), set()).add(p)
                    break
    if a.scenes:
        wanted = {s.lower() for s in a.scenes}
        by_scene = {k: v for k, v in by_scene.items() if k in wanted}
    if not by_scene:
        sys.exit("No scene files (th_XXXX) found below: " + ", ".join(a.source))
    scenes_yaml = ROOT / "config" / "scenes.yaml"
    known = load_yaml(scenes_yaml)
    data_root = ROOT / "data"

    rows, new_blocks = [], []
    for sid in sorted(by_scene):
        files = sorted(by_scene[sid])
        photos = [p for p in files if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                  and not p.name.lower().startswith("pano")]
        panos = [p for p in files if p.name.lower().startswith("pano")
                 or any(q.name.lower() == "pano" for q in p.parents)]
        photos = [p for p in photos if p not in panos]
        xlsx = [p for p in files if p.suffix.lower() == ".xlsx" and not p.name.startswith("~$")]
        las = [p for p in files if p.suffix.lower() == ".las"]
        inv = {}
        for x in xlsx:
            try:
                folders = " ".join(q.name.lower() for q in x.parents[:2])
                hint = "en" if re.search(r"eng|_en\b|english", folders) else \
                       "fr" if re.search(r"_fr\b|fra|french", folders) else None
                inv.setdefault(hint or language(x), x)
            except Exception as exc:                                  # unreadable spreadsheet
                print(f"  {sid}: cannot read {x.name}: {exc}")
        scans = {}
        for l in las:
            kind = "coul" if "coul" in l.name.lower() else ("nb" if "nb" in l.name.lower() else "other")
            problem = check_las(l)
            scans[kind] = (l, problem)
        valid_scan = any(p is None for _, p in scans.values())
        usable = bool(photos) and bool(inv) and valid_scan
        rows.append((sid, len(photos), "+".join(sorted(inv)) or "-",
                     ", ".join(f"{k}:{'ok' if p is None else 'BAD'}" for k, (_, p) in sorted(scans.items())) or "-",
                     "yes" if usable else "no", "registered" if sid in known else "new"))

        if a.dry_run or sid in known or not usable:
            continue
        d = data_root / sid
        for p in photos:
            copy_new(p, d / "photos")
        for p in panos:
            copy_new(p, d / "panoramas")
        inv_names = {}
        for lang, p in inv.items():
            # English and French files may have the same name: keep both by adding the language
            inv_names[lang] = copy_new(p, d / "inventory", f"{p.stem}_{lang}{p.suffix}").name
        lines = [f"{sid}:", "  description: (add)", "  split: test", "  photos: photos"]
        lines += ["  inventory:"] + [f"    {lang}: inventory/{inv_names[lang]}" for lang in sorted(inv)] \
            if inv else ["  inventory: {}"]
        good = {k: l for k, (l, p) in scans.items() if p is None and k in ("coul", "nb")}
        lines += ["  scan:"] + [f"    {k}: {l.resolve().as_posix()}" for k, l in sorted(good.items())] \
            if good else ["  scan: {}"]
        lines += ["  panoramas: panoramas" if panos else "  panoramas: null",
                  "  annotations: {}", "  marker_overrides: {}", "  reference_markers: auto", ""]
        new_blocks.append("\n".join(lines))

    print(f"\n{'scene':<10}{'photos':>7}  {'inventory':<10}{'scan':<22}{'usable':<8}status")
    for r in rows:
        print(f"{r[0]:<10}{r[1]:>7}  {r[2]:<10}{r[3]:<22}{r[4]:<8}{r[5]}")
    print(f"\n{sum(r[4] == 'yes' for r in rows)} of {len(rows)} scenes have photos, an inventory and a valid scan.")
    if new_blocks:
        with open(scenes_yaml, "a", encoding="utf-8") as fh:
            fh.write("\n# ---- added by scripts/setup_scenes.py ----\n" + "\n".join(new_blocks))
        print(f"Added {len(new_blocks)} scene(s) to {scenes_yaml}")
    elif not a.dry_run:
        print("No new scenes to add.")


if __name__ == "__main__":
    main()
