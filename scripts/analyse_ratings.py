#!/usr/bin/env python
"""Part 3 (expert part): analyse the returned rating forms.

    python scripts/analyse_ratings.py        # reads outputs/rating_package/returned/*.xlsx

Per scene and scenario: mean, SD and n of plausibility, consistency and usefulness.
Per scene: completeness (is the rater's own most likely explanation among the scenarios:
yes / partly / no), agreement of the rater's choice with the system's best explanation(s),
overall usefulness, time, and inter-rater agreement on plausibility (Kendall's W).
Free-text answers (own explanation, missing scenarios, unsupported statements, comments) are
collected in comments.csv for qualitative analysis.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fdt.utils import load_json  # noqa: E402

PKG = ROOT / "outputs" / "rating_package"


def kendalls_w(matrix: np.ndarray) -> float | None:
    """Kendall's W for m raters (rows) x n items (columns); ties get average ranks."""
    from scipy.stats import rankdata
    m, n = matrix.shape
    if m < 2 or n < 2:
        return None
    R = np.array([rankdata(row) for row in matrix])
    S = float(((R.sum(0) - R.sum(0).mean()) ** 2).sum())
    return 12 * S / (m ** 2 * (n ** 3 - n))


def read_form(path: Path):
    wb = load_workbook(path, data_only=True)
    rater = wb["Rater"]["B1"].value or path.stem
    out = {}
    for ws in wb.worksheets:
        if not ws.title.startswith("th_"):
            continue
        rows, answers = [], {}
        r = 7
        while isinstance(ws[f"A{r}"].value, (int, float)):
            rows.append(dict(rank=int(ws[f"A{r}"].value), title=ws[f"B{r}"].value,
                             plaus=ws[f"F{r}"].value, cons=ws[f"G{r}"].value, use=ws[f"H{r}"].value,
                             comment=ws[f"I{r}"].value))
            r += 1
        for rr in range(r, r + 12):
            k = ws[f"A{rr}"].value
            if k in ("B", "C", "D", "E", "F", "G"):
                answers[k] = ws[f"C{rr}"].value
        answers["A"] = ws["C4"].value
        out[ws.title] = dict(rows=rows, answers=answers)
    return rater, out


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    forms = sorted((PKG / "returned").glob("*.xlsx"))
    if not forms:
        sys.exit(f"No returned forms in {PKG / 'returned'}")
    data = [read_form(f) for f in forms]
    print(f"{len(data)} rater(s): {', '.join(r for r, _ in data)}")
    result_rows, comment_rows = [], []
    for sid in sorted({s for _, d in data for s in d}):
        sj = load_json(ROOT / "outputs" / sid / "scenarios" / "scenarios.json")
        best_titles = {b["title"] for b in sj.get("template_best", []) if b["tied_for_first"]}
        best_ranks = {s["rank"] for s in sj["scenarios"] if s["title"].split(" (")[0] in best_titles
                      and s["score"] == max(x["score"] for x in sj["scenarios"])}
        per = defaultdict(lambda: defaultdict(list))
        comp, agree, use, mins, plaus_matrix = [], [], [], [], []
        for rater, d in data:
            if sid not in d:
                continue
            f = d[sid]
            row_p = []
            for row in f["rows"]:
                for k in ("plaus", "cons", "use"):
                    if num(row[k]) is not None:
                        per[(row["rank"], row["title"])][k].append(num(row[k]))
                row_p.append(num(row["plaus"]))
                if row["comment"]:
                    comment_rows.append(dict(scene=sid, rater=rater, item=f"scenario {row['rank']}", text=row["comment"]))
            if row_p and all(v is not None for v in row_p):
                plaus_matrix.append(row_p)
            a = f["answers"]
            if a.get("B"):
                comp.append(str(a["B"]).strip().lower())
            if a.get("C") not in (None, ""):
                agree.append(str(a["C"]).strip() in {str(r) for r in best_ranks})
            if num(a.get("F")) is not None:
                use.append(num(a["F"]))
            if num(a.get("G")) is not None:
                mins.append(num(a["G"]))
            for k, label in (("A", "own explanation"), ("D", "missing scenarios"), ("E", "unsupported statements")):
                if a.get(k):
                    comment_rows.append(dict(scene=sid, rater=rater, item=label, text=a[k]))
        W = kendalls_w(np.array(plaus_matrix)) if len(plaus_matrix) >= 2 else None
        print(f"\nScene {sid}  (raters: {len(comp) or len(plaus_matrix)})")
        for (rank, title), v in sorted(per.items()):
            ms = lambda k: (f"{np.mean(v[k]):.1f}±{np.std(v[k], ddof=1):.1f}" if len(v[k]) > 1
                            else (f"{v[k][0]:.1f}" if v[k] else "-"))
            print(f"  #{rank:<3} {title[:60]:<60} plaus {ms('plaus'):>8}  cons {ms('cons'):>8}  use {ms('use'):>8}")
            result_rows.append(dict(scene=sid, rank=rank, title=title, n=len(v["plaus"]),
                                    plausibility_mean=round(np.mean(v["plaus"]), 2) if v["plaus"] else None,
                                    consistency_mean=round(np.mean(v["cons"]), 2) if v["cons"] else None,
                                    usefulness_mean=round(np.mean(v["use"]), 2) if v["use"] else None))
        if comp:
            print(f"  own explanation among the scenarios: yes {comp.count('yes')}, partly {comp.count('partly')}, "
                  f"no {comp.count('no')}")
        if agree:
            print(f"  rater's most likely = system's best (incl. ties): {sum(agree)}/{len(agree)}")
        if use:
            print(f"  overall usefulness: {np.mean(use):.1f} (n={len(use)})   time: "
                  f"{np.mean(mins):.0f} min" if mins else f"  overall usefulness: {np.mean(use):.1f} (n={len(use)})")
        if W is not None:
            print(f"  agreement between raters on plausibility (Kendall's W): {W:.2f}")
    with open(PKG / "results.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(result_rows[0].keys()))
        w.writeheader()
        w.writerows(result_rows)
    with open(PKG / "comments.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["scene", "rater", "item", "text"])
        w.writeheader()
        w.writerows(comment_rows)
    print(f"\nTables: {PKG / 'results.csv'}, {PKG / 'comments.csv'}")


if __name__ == "__main__":
    main()
