"""Slide-18 style output-language audit that a Unicode-script check misses.

NLLB's eng_Latn -> kat_Geor step sometimes emits Cyrillic (Bulgarian/Russian-like) text
rendered in Georgian letters, e.g. "მჲლწ ეა ჟვ" ~ "моля да се". Every character is in the
Georgian Unicode block, so a script-ratio audit passes it. The tell is the archaic letters
ჱ ჲ ჳ ჴ ჵ ჶ (U+10F1-U+10F6), which modern Georgian (and every FLORES reference) never uses.
Note: ჰ (U+10F0) is a modern letter and is NOT flagged.

Decoding: the text is Cyrillic with each letter replaced by the Georgian letter at the same position
in the traditional Georgian alphabet order (which, like Cyrillic, follows the Greek order and keeps
the archaic letters in place): а->ა, б->ბ, ... з->ჱ, и->თ, ... о->ჲ, п->ო, р->პ, с->ჟ, т->რ ...
Reading it back gives Bulgarian, e.g. "კაჱა, ფვ ნაოპაგთ" -> "каза, че направи" ("said that he made").
`decode_pseudo_georgian` inverts that table (letters of genuine Georgian words mixed in decode to noise).

Usage: uv run python scripts/audit_pseudo_georgian.py [--out runs/audit_pseudo_georgian_<date>.json]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

ARCHAIC = set("ჱჲჳჴჵჶ")
CYRILLIC_ORDER = "абвгдежзийклмнопрстуфхцчшщъыьэюя"
GEORGIAN_TRADITIONAL_ORDER = "აბგდევზჱთიკლმნჲოპჟრსტჳუფქღყშჩცძწ"
_DECODE = dict(zip(GEORGIAN_TRADITIONAL_ORDER, CYRILLIC_ORDER))


def decode_pseudo_georgian(text: str) -> str:
    return "".join(_DECODE.get(c, c) for c in text)


# Second detector that does not rely on archaic letters: decode by alphabet position and count
# Bulgarian function words. Real Georgian decodes to noise (max 0.056 on all 1012 FLORES references).
# Georgian letters with no Cyrillic counterpart (ხ, ჯ, ...) stay inside the word: splitting on them
# created spurious one-letter words such as "и" (fixed 2026-12-13; removed 1-2 false positives per system).
BULGARIAN_FUNCTION_WORDS = set(
    "и на да се че за не той е от в с по са ще това как кой която които който беше бъде може много".split()
)


def is_decoded_bulgarian(text: str, min_share: float = 0.2) -> bool:
    import re

    words = re.findall(r"[а-яა-ჿ]+", decode_pseudo_georgian(text).lower())
    return len(words) >= 2 and sum(w in BULGARIAN_FUNCTION_WORDS for w in words) / len(words) >= min_share


def is_pseudo_georgian(text: str) -> bool:
    return any(c in ARCHAIC for c in text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="runs/*tr-ka*/predictions.jsonl")
    ap.add_argument("--out", default="runs/audit_pseudo_georgian_20261211.json")
    args = ap.parse_args()

    report: dict[str, dict] = {}
    for f in sorted(glob.glob(args.glob)):
        if Path(f).parent.name.startswith("_"):
            continue
        rows = [json.loads(line) for line in open(f, encoding="utf-8")]
        bad = [r for r in rows if is_pseudo_georgian(r["hypothesis"])]
        report[Path(f).parent.name] = {
            "n": len(rows),
            "pseudo_georgian_count": len(bad),
            "rate": len(bad) / len(rows) if rows else 0.0,
            "references_flagged": sum(is_pseudo_georgian(r.get("reference") or "") for r in rows),
            "decoded_bulgarian_count": sum(is_decoded_bulgarian(r["hypothesis"]) for r in rows),
            "references_decoded_bulgarian": sum(is_decoded_bulgarian(r.get("reference") or "") for r in rows),
            "examples": [
                {
                    "item_id": r["item_id"],
                    "source": r["source"],
                    "pivot_english": r.get("pivot_english"),
                    "hypothesis": r["hypothesis"],
                    "decoded_cyrillic": decode_pseudo_georgian(r["hypothesis"]),
                }
                for r in bad
            ],
        }
        print(f"{Path(f).parent.name:50s} {len(bad):4d}/{len(rows)}  bulgarian={report[Path(f).parent.name]['decoded_bulgarian_count']}")
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
