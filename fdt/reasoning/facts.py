"""Part 1, step 3: inventory text -> structured facts (NLP, rule-based baseline).

For every exhibit the French and the English description are analysed separately with
the vocabulary in config/reasoning_vocab.yaml:
  * TYPE      first matching type (+ secondary types): body, firearm, ammunition, ...
  * ATTRIBUTES  posture, clothing state, calibre, condition, substance, message text, ...
  * INFERRED  weapon class from the calibre (marked inferred, with confidence)
Then the two languages are merged: French is the primary source (decision 4); English
only fills attributes French does not mention. Every disagreement is FLAGGED, never
silently resolved.

Matching is deliberately simple and transparent (lexicon + patterns + small spelling
tolerance), so it serves as the baseline for the later LLM extraction.
"""
from __future__ import annotations

import csv
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

from ..utils import LOG, PROJECT_ROOT, load_json, load_yaml, save_json

NUM_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "deux": 2, "trois": 3,
             "quatre": 4, "cinq": 5, "six ": 6}


# ---------- text normalisation and matching ------------------------------------------------------
def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKD", text or "")
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    t = re.sub(r"(\d)\s*,\s*(\d)", r"\1.\2", t)                # 5,56 -> 5.56
    t = re.sub(r"[^a-z0-9.]+", " ", t)                          # punctuation -> space
    t = re.sub(r"(?<![0-9])\.|\.(?![0-9])", " ", t)            # keep dots only inside numbers
    return re.sub(r"\s+", " ", t).strip()


class Matcher:
    def __init__(self, fuzzy: dict):
        self.min_len, self.min_ratio = fuzzy["min_word_length"], fuzzy["min_ratio"]

    def has(self, text: str, term: str) -> bool:
        """Whole-word/phrase match on normalised text; long single words also match with typos."""
        term = normalise(term)
        if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text):
            return True
        if " " not in term and len(term) >= self.min_len:
            return any(abs(len(w) - len(term)) <= 3 and
                       SequenceMatcher(None, w, term).ratio() >= self.min_ratio
                       for w in text.split() if len(w) >= self.min_len - 1)
        return False

    def position(self, text: str, term: str) -> int:
        """Word position of a matched term (for choosing the main type)."""
        term_n = normalise(term.split(" + ")[0])
        mt = re.search(rf"(?<![a-z0-9]){re.escape(term_n)}(?![a-z0-9])", text)
        if mt:
            return len(text[:mt.start()].split())
        for i, w in enumerate(text.split()):
            if SequenceMatcher(None, w, term_n).ratio() >= self.min_ratio:
                return i
        return 999

    def any(self, text: str, terms: list[str]) -> str | None:
        for t in terms:
            if self.has(text, t):
                return t
        return None


# ---------- one description ---------------------------------------------------------------------------
def analyse(raw: str, vocab: dict, m: Matcher) -> dict:
    text = normalise(raw)
    words = text.split()
    found = []                                                   # (position, type, term)
    for spec in vocab["types"]:
        scope = " ".join(words[:spec["first_words"]]) if spec.get("first_words") else text
        if "any" in spec:
            hits = [h for h in [m.any(scope, spec["any"])] if h]
        else:
            hits = [m.any(scope, group) for group in spec["all"]]
            hits = hits if all(hits) else []
        if hits:
            pos = min(m.position(text, h) for h in hits)
            found.append((pos, spec["name"], " + ".join(hits)))
    carriers = set(vocab.get("carrier_types", []))
    specific = sorted((f for f in found if f[1] not in carriers), key=lambda f: f[0])
    carrier = sorted((f for f in found if f[1] in carriers), key=lambda f: f[0])
    types = [f[1] for f in specific + carrier]
    evidence = {f[1]: f[2] for f in found}

    attrs = {}
    for attr, values in vocab["attributes"].items():
        if "requires" in values and not m.any(text, values["requires"]):
            continue
        for value, terms in values.items():
            if value == "requires":
                continue
            if m.any(text, terms):
                attrs[attr] = value
                break

    # calibre: "5.56 mm", "9mm", "calibre 45"
    cal = re.search(r"(\d{1,2}\.\d{1,2})\s*mm", text) or re.search(r"(?<![\d.])(\d{1,2})\s*mm", text)
    if cal:
        attrs["calibre"] = f"{cal.group(1)} mm"
    else:
        cal = re.search(r"cal(?:ibre|iber)\s*(\d{2})(?!\s*mm)\b", text)
        if cal:
            attrs["calibre"] = f".{cal.group(1)}"

    # money amount and quantity
    amounts = sorted({int(n) for grp in re.findall(r"((?:\d+\s*(?:et|and)\s*)*\d+)\s*euros?", text)
                      for n in re.findall(r"\d+", grp)})
    if amounts:
        attrs["amount_eur"] = amounts
    q = re.match(r"(\d+)\s", text) or re.search(r"\b(" + "|".join(NUM_WORDS) + r")\b", text)
    if q and not re.match(r"\d+\s*(?:mm|euros?|liter|litre|calibre|caliber)", text[q.start():]):
        attrs["quantity"] = int(q.group(1)) if q.group(1).isdigit() else NUM_WORDS[q.group(1)]

    # written message: text between quotes in the ORIGINAL description
    # a quote starts after a space/colon (not an apostrophe inside a word like "d'un")
    quote = re.search(r"(?:^|[\s:(])[\"'‘’“”]\s*(.+?)\s*[\"'‘’“”](?=\s|$|[.!?,;)])", raw or "")
    if quote and ("written_message" in types or len(quote.group(1)) > 2):
        msg = quote.group(1).strip()
        attrs["message_text"] = msg
        nmsg = normalise(msg)
        mtype = "unclear" if len(nmsg) < 3 else "other"
        for t, terms in vocab["message_types"].items():
            if m.any(nmsg, terms):
                mtype = t
                break
        attrs["message_type"] = mtype
        if "written_message" not in types:
            types.append("written_message")

    return dict(text=raw, types=types, matched=evidence, attributes=attrs)


def infer(fact: dict, vocab: dict) -> dict:
    """Facts that follow from other facts - always marked as inferred."""
    out = {}
    if fact["attributes"].get("firearm_class"):
        return out                                              # stated in the text: nothing to infer
    cal = fact["attributes"].get("calibre")
    if cal and fact["type"] in ("ammunition", "firearm"):
        rule = vocab["calibre_weapon_class"].get(cal)
        if rule:
            out["weapon_class"] = dict(value=rule["class"], confidence=rule["confidence"],
                                       note=rule.get("note"), inferred_from=f"calibre {cal}")
    return out


# ---------- one exhibit: French + English ------------------------------------------------------------
def exhibit_facts(item: dict, vocab: dict, m: Matcher) -> dict:
    fr = analyse(item["description"].get("fr") or "", vocab, m)
    en = analyse(item["description"].get("en") or "", vocab, m)
    flags = []
    type_fr = fr["types"][0] if fr["types"] else None
    type_en = en["types"][0] if en["types"] else None
    main_type = type_fr or type_en or "unknown"
    if type_fr and type_en and type_fr != type_en:
        flags.append(dict(kind="type", fr=type_fr, en=type_en))
    elif not type_fr and type_en:
        flags.append(dict(kind="type_only_in_en", en=type_en))

    attrs, source = dict(fr["attributes"]), {k: "fr" for k in fr["attributes"]}
    for k, v in en["attributes"].items():
        if k in ("message_text",):
            continue
        if k not in attrs:
            attrs[k], source[k] = v, "en"
        elif attrs[k] != v:
            flags.append(dict(kind="attribute", attribute=k, fr=attrs[k], en=v))

    secondary = [t for t in dict.fromkeys(fr["types"][1:] + en["types"]) if t != main_type]
    fact = dict(marker=item["marker"], category_inventory=item.get("category"),
                physical_marker=item.get("physical_marker", True),
                text_fr=fr["text"], text_en=en["text"],
                type=main_type, secondary_types=secondary,
                attributes=attrs, attribute_source=source, flags=flags,
                matched_terms=dict(fr=fr["matched"], en=en["matched"]))
    fact["inferred"] = infer(fact, vocab)
    return fact


def extract_scene_facts(scene) -> dict:
    vocab = load_yaml(PROJECT_ROOT / "config" / "reasoning_vocab.yaml")
    m = Matcher(vocab["fuzzy"])
    ingest = load_json(scene.out("ingest", "scene.json"))
    facts = [exhibit_facts(it, vocab, m) for it in ingest["inventory"]]
    out = dict(scene=scene.scene_id, n_items=len(facts),
               n_flags=sum(len(f["flags"]) for f in facts), facts=facts,
               note="Rule-based extraction (lexicon + patterns). French primary, English fills gaps; "
                    "disagreements are flagged. Inferred facts are marked as such.")
    save_json(out, scene.out("reasoning", "facts.json"))
    LOG.info("Facts: %s - %d items, types %s, %d EN/FR flags", scene.scene_id, len(facts),
             sorted({f['type'] for f in facts}), out["n_flags"])
    return out


def write_overview(results: list[dict], path: Path) -> None:
    """One row per exhibit over all scenes - for checking every extracted fact by eye."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["scene", "marker", "type", "secondary_types", "attributes", "inferred",
                    "flags", "text_fr", "text_en"])
        for r in results:
            for f in r["facts"]:
                attrs = "; ".join(f"{k}={v}" for k, v in f["attributes"].items())
                inf = "; ".join(f"{k}={v['value']} ({v['confidence']})" for k, v in f["inferred"].items())
                flags = "; ".join(
                    f"{x['kind']}" + (f":{x.get('attribute')}" if x.get("attribute") else "") +
                    f" fr={x.get('fr')} en={x.get('en')}" for x in f["flags"])
                w.writerow([r["scene"], f["marker"], f["type"], ", ".join(f["secondary_types"]),
                            attrs, inf, flags, f["text_fr"], f["text_en"]])
