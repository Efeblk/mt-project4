"""Literal Turkish back-translations of the blind tr->ka calibration candidates.

No Georgian reader is available, so the tr->ka calibration is done by a Turkish native speaker who
reads the Turkish source, a literal machine back-translation of each Georgian candidate, and an
objective script flag (letters not used in modern Georgian). The back-translator is a different
model from the main judge (gemini-3.5-flash vs gemini-3.8-flash) and is told not to repair errors.
The output is keyed by blind position (A/B) only, so it reveals nothing about the route.

uv run python scripts/backtranslate_calibration.py
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT / "runs" / "calibration_nllb600m_20261211"
OUT = CAL / "backtranslations_tr-ka.json"
MODEL = "gemini-3.5-flash"
ARCHAIC = re.compile("[ჱ-ჶ]")  # ჱ ჲ ჳ ჴ ჵ ჶ: not used in modern Georgian (pseudo-Georgian Cyrillic)

PROMPT = """Back-translate the Georgian text below into Turkish as LITERALLY as possible, for a translation-quality reviewer who cannot read Georgian.
Rules:
- Do NOT fix, improve or smooth anything. Keep wrong words, wrong names, wrong numbers, odd word order and missing parts exactly as they are.
- If a word is not Georgian, is garbled, or you cannot understand it, copy it unchanged inside [brackets].
- If the text is not written in Georgian at all, say so in brackets.
Return STRICT JSON only: {{"back_translation": "<Turkish>"}}

Georgian text:
{text}"""


def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def main() -> None:
    load_env()
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    rows = json.loads((CAL / "blind_sheet_tr-ka.json").read_text(encoding="utf-8"))
    done = json.loads(OUT.read_text(encoding="utf-8"))["items"] if OUT.exists() else {}

    def bt(text: str) -> str:
        for attempt in range(5):
            try:
                resp = client.models.generate_content(
                    model=MODEL,
                    contents=PROMPT.format(text=text),
                    config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"),
                )
                return str(json.loads(resp.text)["back_translation"])
            except Exception as exc:  # rate limits / transient errors
                wait = 5 * (attempt + 1)
                print(f"retry in {wait}s: {str(exc)[:120]}")
                time.sleep(wait)
        raise RuntimeError("back-translation failed")

    for r in rows:
        iid = r["item_id"]
        if iid in done:
            continue
        done[iid] = {
            "A": bt(r["candidate_A"]),
            "B": bt(r["candidate_B"]),
            "A_nonmodern_letters": len(ARCHAIC.findall(r["candidate_A"])),
            "B_nonmodern_letters": len(ARCHAIC.findall(r["candidate_B"])),
        }
        print(iid, "ok")
        OUT.write_text(
            json.dumps({"model": MODEL, "date": time.strftime("%Y-%m-%d"), "temperature": 0.0,
                        "prompt": PROMPT, "items": done}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
    print("wrote", OUT, len(done))


if __name__ == "__main__":
    main()
