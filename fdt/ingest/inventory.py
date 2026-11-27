"""Exhibit inventory ingestion (IPC spreadsheets).

Each spreadsheet row pairs a marker number with a description. The English and
French files are merged on the marker number. Every item gets a category from
keyword rules in default.yaml, so detections and pins can be grouped later.

Layout of the dataset files:
    row 1: "IPC" | "Th_0082"      (header)
    row 2: 1     | (empty)        (ignored: no description)
    row 3+: marker number | description
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from openpyxl import load_workbook

from ..utils import LOG


def _plain(text: str) -> str:
    """Lower case without accents, so 'Récipient cassé' matches 'casse'."""
    t = unicodedata.normalize("NFKD", text)
    return "".join(c for c in t if not unicodedata.combining(c)).lower()


def read_inventory_xlsx(path: Path) -> dict[int, str]:
    ws = load_workbook(path, read_only=True, data_only=True).active
    items: dict[int, str] = {}
    for row in ws.iter_rows(values_only=True):
        if not row or row[0] is None or len(row) < 2 or row[1] is None:
            continue
        try:
            marker = int(str(row[0]).strip())
        except ValueError:
            continue                      # header row ("IPC")
        desc = str(row[1]).strip()
        if marker in items and items[marker] != desc:
            LOG.warning("%s: marker %d listed twice, keeping the first entry", path.name, marker)
            continue
        items[marker] = desc
    return items


def categorize(texts: list[str], rules: dict[str, list[str]]) -> str:
    words = " ".join(_plain(t) for t in texts if t)
    for category, keywords in rules.items():
        for kw in keywords:
            if re.search(rf"\b{re.escape(_plain(kw))}", words):
                return category
    return "other"


def ingest_inventory(scene) -> dict:
    files = scene.scene_cfg.get("inventory") or {}
    if not files:
        LOG.warning("No inventory configured for %s", scene.scene_id)
        return dict(items=[], warnings=["No inventory configured"])

    by_lang = {}
    for lang, rel in files.items():
        p = scene.data(rel)
        if not p.is_file():
            raise FileNotFoundError(f"Inventory file not found: {p}")
        by_lang[lang] = read_inventory_xlsx(p)

    markers = sorted(set().union(*[set(d) for d in by_lang.values()]))
    warnings = []
    for lang, d in by_lang.items():
        missing = [m for m in markers if m not in d]
        if missing:
            warnings.append(f"Markers {missing} missing from the {lang} inventory")

    rules = scene.cfg["ingest"]["categories"]
    overrides = scene.scene_cfg.get("marker_overrides") or {}
    items = []
    for m in markers:
        desc = {lang: d.get(m) for lang, d in by_lang.items()}
        item = dict(marker=m, description=desc,
                    category=categorize(list(desc.values()), rules),
                    physical_marker=True)
        item.update(overrides.get(m, {}))
        items.append(item)
        if item["category"] == "other":
            warnings.append(f"Marker {m} ('{desc}') matched no category keyword")

    LOG.info("Inventory: %d items, categories: %s", len(items),
             ", ".join(sorted({i['category'] for i in items})))
    return dict(items=items, warnings=warnings)
