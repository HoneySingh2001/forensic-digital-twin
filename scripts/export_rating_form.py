#!/usr/bin/env python
"""Part 3 (expert part): build the rating package for the scenario evaluation.

    python scripts/export_rating_form.py --scenes th_0086 th_0100 th_0094

Creates outputs/rating_package/ with
  rating_form.xlsx      one workbook per rater (copy it for each rater): instructions, rater sheet,
                        one sheet per scene (scenarios + rating scales with drop-down lists)
  viewers/              the scene viewers the raters open in a browser
  README.txt            what to send to raters and how to collect the forms
Scene labels from the dataset are NEVER shown to raters. The order of scenes is randomised
per package (--seed) so that learning effects do not favour one scene.
"""
import argparse
import random
import shutil
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fdt.utils import load_json  # noqa: E402

WRAP = Alignment(wrap_text=True, vertical="top")
BOLD = Font(bold=True)
HEAD = PatternFill("solid", fgColor="F5C400")
INPUT = PatternFill("solid", fgColor="FFF7D6")

INSTRUCTIONS = [
    ("Purpose", "You are asked to judge crime-scene scenarios generated automatically from routine documentation "
                "photos and the exhibit inventory of staged (fictitious) crime scenes. We evaluate the tool, not you."),
    ("Time", "About 10 minutes per scene."),
    ("Important", "Every scenario is a HYPOTHESIS generated from the evidence, not an established fact. Judge whether "
                  "it is plausible and consistent with the evidence shown - not whether it is 'the truth'."),
    ("Procedure per scene", "1) Open the viewer file of the scene (double-click; works offline). "
                            "2) BEFORE clicking 'Scenarios', look at the 3D scene, the evidence list and the photos, and "
                            "write down your own most likely explanation in the scene sheet (question A). "
                            "3) Click 'Scenarios'. Play the listed scenarios and read their evidence tables. "
                            "4) Rate every listed scenario (columns F-H) and answer the scene questions B-G."),
    ("Scale 1-5", "1 = very poor, 2 = poor, 3 = acceptable, 4 = good, 5 = very good."),
    ("Plausibility", "Could the events have happened like this, given forensic experience?"),
    ("Consistency", "Is the scenario consistent with the exhibits and their positions? Are the reasons given "
                    "for each exhibit correct?"),
    ("Usefulness", "Would this scenario be useful to an investigator (e.g. to plan further checks)?"),
    ("Data protection", "Your answers are analysed anonymously (rater code only). Participation is voluntary; "
                        "you can stop at any time."),
]


def scene_sheet(wb, sid, sj, viewer_name):
    ws = wb.create_sheet(sid)
    ws.column_dimensions["A"].width = 6
    ws.column_dimensions["B"].width = 42
    ws.column_dimensions["C"].width = 70
    ws.column_dimensions["D"].width = 34
    ws.column_dimensions["E"].width = 16
    for c in "FGH":
        ws.column_dimensions[c].width = 13
    ws.column_dimensions["I"].width = 40
    ws["A1"] = f"Scene {sid}"
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = f"Viewer file: viewers/{viewer_name}   (open it, then click 'Scenarios' only after question A)"

    ws["A4"] = "A"
    ws["B4"] = "Before opening 'Scenarios': your own most likely explanation of what happened (free text)"
    ws.merge_cells("C4:I4")
    ws["C4"].fill = INPUT
    ws.row_dimensions[4].height = 60

    hdr = ["#", "Scenario", "What happens (as shown in the viewer)", "Assumptions", "Exhibits explained / contradicted",
           "Plausibility 1-5", "Consistency 1-5", "Usefulness 1-5", "Comment"]
    r0 = 6
    for j, h in enumerate(hdr):
        c = ws.cell(r0, j + 1, h)
        c.font, c.fill, c.alignment = BOLD, HEAD, WRAP
    dv = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True)
    ws.add_data_validation(dv)
    shown = [s for s in sj["scenarios"] if s.get("shown")]
    for i, s in enumerate(shown):
        r = r0 + 1 + i
        c = s["counts"]
        vals = [s["rank"], s["title"], s["narrative"], "; ".join(s["assumptions"]) or "-",
                f"{c['explained']} explained, {c['weak']} weakly, {c['contradicted']} contradicted, "
                f"{c['unexplained']} unexplained"]
        for j, v in enumerate(vals):
            ws.cell(r, j + 1, v).alignment = WRAP
        for col in "FGHI":
            ws[f"{col}{r}"].fill = INPUT
            ws[f"{col}{r}"].alignment = WRAP
        dv.add(f"F{r}:H{r}")
        ws.row_dimensions[r].height = 90
    r = r0 + len(shown) + 2

    yn = DataValidation(type="list", formula1='"yes,partly,no"', allow_blank=True)
    ws.add_data_validation(yn)
    ranks = ",".join(str(s["rank"]) for s in shown) + ",none of these"
    rk = DataValidation(type="list", formula1=f'"{ranks}"', allow_blank=True)
    ws.add_data_validation(rk)
    one5 = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True)
    ws.add_data_validation(one5)
    questions = [
        ("B", "Is the explanation you consider most likely among the listed scenarios?", yn),
        ("C", "Which listed scenario do you consider most likely? (number)", rk),
        ("D", "Important scenarios that are MISSING (free text)", None),
        ("E", "Statements in the scenarios NOT supported by the evidence (scenario number + statement)", None),
        ("F", "Overall usefulness of the tool for this scene (1-5)", one5),
        ("G", "Time spent on this scene (minutes)", None),
    ]
    for q, text, val in questions:
        ws[f"A{r}"] = q
        ws[f"B{r}"] = text
        ws[f"B{r}"].alignment = WRAP
        ws.merge_cells(f"C{r}:I{r}")
        ws[f"C{r}"].fill = INPUT
        ws.row_dimensions[r].height = 45 if val is None else 22
        if val is not None:
            val.add(f"C{r}")
        r += 1
    considered = [s for s in sj["scenarios"] if not s.get("shown")]
    if considered:
        ws[f"B{r + 1}"] = (f"Also generated but ranked lower (not shown in detail): {len(considered)} scenarios, e.g. "
                           + "; ".join(sorted({s['title'].split(' (')[0] for s in considered})))
        ws[f"B{r + 1}"].alignment = WRAP
        ws.merge_cells(f"B{r + 1}:I{r + 1}")
    ws.freeze_panes = "A7"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=1, help="randomises the scene order in the form")
    a = ap.parse_args()
    out = ROOT / "outputs" / "rating_package"
    (out / "viewers").mkdir(parents=True, exist_ok=True)
    scenes = a.scenes[:]
    random.Random(a.seed).shuffle(scenes)

    wb = Workbook()
    ws = wb.active
    ws.title = "Instructions"
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 110
    ws["A1"] = "Expert rating of automatically generated crime-scene scenarios"
    ws["A1"].font = Font(bold=True, size=14)
    for i, (k, v) in enumerate(INSTRUCTIONS, start=3):
        ws.cell(i, 1, k).font = BOLD
        ws.cell(i, 2, v).alignment = WRAP
        ws.row_dimensions[i].height = 48
    ws.cell(len(INSTRUCTIONS) + 4, 1, "Scene order").font = BOLD
    ws.cell(len(INSTRUCTIONS) + 4, 2, " -> ".join(scenes))

    rs = wb.create_sheet("Rater")
    rs.column_dimensions["A"].width = 45
    rs.column_dimensions["B"].width = 40
    for i, q in enumerate(["Rater code (given by the researcher, no name)", "Role (student / practitioner / other)",
                           "Years of crime-scene or forensic experience", "Date"], start=1):
        rs.cell(i, 1, q).font = BOLD
        rs.cell(i, 2).fill = INPUT

    for sid in scenes:
        sj = load_json(ROOT / "outputs" / sid / "scenarios" / "scenarios.json")
        v = ROOT / "outputs" / sid / "viewer" / f"{sid}_viewer.html"
        if not v.is_file():
            sys.exit(f"{v} missing - build the viewer first")
        shutil.copy2(v, out / "viewers" / v.name)
        scene_sheet(wb, sid, sj, v.name)
    wb.save(out / "rating_form.xlsx")

    (out / "README.txt").write_text(
        "Expert rating package\n=====================\n\n"
        "For each rater:\n"
        "  1. Copy rating_form.xlsx to rating_form_<RATERCODE>.xlsx and enter the code in the 'Rater' sheet.\n"
        "  2. Send the copy together with the folder 'viewers' (the viewers open offline in any browser).\n"
        "  3. Collect the filled forms in outputs/rating_package/returned/.\n"
        "  4. Run: python scripts/analyse_ratings.py\n\n"
        "Before sending: make sure the scene descriptions in config/scenes.yaml do NOT reveal the scene type\n"
        "(they appear in the viewer title), and that faces / ID documents in photos are acceptable to share.\n"
        f"Scenes in this package (order shown to raters): {', '.join(scenes)}\n", encoding="utf-8")
    print(f"Rating package: {out}\n  rating_form.xlsx, viewers/ ({len(scenes)} files), README.txt")


if __name__ == "__main__":
    main()
