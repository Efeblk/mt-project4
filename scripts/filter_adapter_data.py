"""Script-filter the OPUS tr<->ka adapter data (audit finding: KDE4 'Georgian' sides that are not Georgian).

Keeps a pair only if its Georgian side is at least 65% Georgian letters and its Turkish side is at least 65% Latin
letters with no Georgian or Cyrillic letters. 0.65 is `output_language_audit.min_target_script_ratio` in
configs/scoring.yaml, fixed before this filter existed. Both directions of a pair carry the same two texts, so the
filter keeps or drops a pair as a whole. Train and dev are filtered with the same rule; FLORES is not touched.

uv run python scripts/filter_adapter_data.py
-> data/processed/adapter_scriptfilter/{adapter_train,adapter_dev}.jsonl (gitignored)
-> data/manifests/adapter_scriptfilter_audit.json (committed counts + examples)
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "processed" / "adapter"
OUT = ROOT / "data" / "processed" / "adapter_scriptfilter"
AUDIT = ROOT / "data" / "manifests" / "adapter_scriptfilter_audit.json"
MIN_SHARE = 0.65


def shares(text: str) -> dict[str, float]:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return {"geo": 0.0, "cyr": 0.0, "lat": 0.0}
    n = len(letters)
    return {
        "geo": sum("Ⴀ" <= c <= "ჿ" or "Ა" <= c <= "Ჿ" for c in letters) / n,
        "cyr": sum("Ѐ" <= c <= "ӿ" for c in letters) / n,
        "lat": sum(c.isascii() or c in "çğıöşüÇĞİÖŞÜâîûÂÎÛ" for c in letters) / n,
    }


def keep(tr_text: str, ka_text: str) -> tuple[bool, str]:
    k, t = shares(ka_text), shares(tr_text)
    if k["geo"] < MIN_SHARE:
        return False, "georgian_side_not_georgian"
    if t["geo"] > 0 or t["cyr"] > 0:
        return False, "turkish_side_has_georgian_or_cyrillic"
    if t["lat"] < MIN_SHARE:
        return False, "turkish_side_not_latin"
    return True, "kept"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    audit: dict = {"rule": f"Georgian side >= {MIN_SHARE} Georgian letters; Turkish side >= {MIN_SHARE} Latin letters, "
                           "no Georgian/Cyrillic letters", "splits": {}}
    for split in ("adapter_train", "adapter_dev"):
        rows = [json.loads(line) for line in (SRC / f"{split}.jsonl").open(encoding="utf-8")]
        kept, reasons, by_corpus, by_corpus_kept, examples = [], Counter(), Counter(), Counter(), {}
        for r in rows:
            tr_text, ka_text = (r["source"], r["reference"]) if r["source_lang"].startswith("tr") else (r["reference"], r["source"])
            ok, why = keep(tr_text, ka_text)
            if r["source_lang"].startswith("tr"):  # count each pair once (the tr->ka example)
                reasons[why] += 1
                by_corpus[r["domain"]] += 1
                by_corpus_kept[r["domain"]] += ok
                if not ok and len(examples.setdefault(why, [])) < 5:
                    examples[why].append({"tr": tr_text[:80], "ka": ka_text[:80], "corpus": r["domain"]})
            if ok:
                kept.append(r)
        with (OUT / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        audit["splits"][split] = {
            "pairs_in": sum(by_corpus.values()), "pairs_kept": reasons["kept"], "examples_kept": len(kept),
            "reasons": dict(reasons), "pairs_by_corpus": dict(by_corpus), "kept_by_corpus": dict(by_corpus_kept),
            "dropped_examples": examples,
        }
        print(split, audit["splits"][split]["pairs_in"], "->", reasons["kept"], dict(reasons))
    AUDIT.write_text(json.dumps(audit, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
