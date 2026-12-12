"""Fact-to-preserve check on the 16-scene Turkish->Georgian subtitle slice (Bonus #6 + Slide 19).

Each scene in data/manifests/subtitle_challenge_tr.jsonl names one fact that must survive translation
(late reveal, siz/sen formality, -mış evidentiality, gender-neutral pronoun, roles, lexical sense).
There is no Georgian reference, so two independent checkers read every system's Georgian output:
  - gemini-3.8-flash (LLM, returns yes/no + evidence)
  - jev-1.14.0 (TypeSafe System One, Noul probability that the fact is preserved)
A third question flags output that is not Georgian. Agreement between the checkers is reported
with Cohen's kappa. System identities are hidden from both checkers.

uv run python scripts/subtitle_phenomena_check.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
TS = "20261211"
SYSTEMS = ["nllb600m-direct", "nllb600m-pivot", "nllb600m-farabi-lora", "nllb3.3b-direct", "nllb3.3b-pivot",
           "madlad3b-direct", "madlad3b-pivot"]
OUT = RUNS / f"subtitle_phenomena_check_{TS}.json"
GEMINI_MODEL = "gemini-3.8-flash"
JEV_MODEL = "jev-1.14.0"

PROMPT = """You are a bilingual Turkish-Georgian translation reviewer.
Turkish subtitle: {source}
Georgian translation (system hidden): {hyp}

The fact this subtitle must preserve: {fact}

Answer two questions about the Georgian translation:
1. "fact_preserved": does the Georgian translation preserve that specific fact? Answer false if the fact is lost, changed, reversed, made explicit where the source leaves it open, or if the text is not understandable Georgian.
2. "is_georgian": is the translation real, readable modern Georgian (not another language written in Georgian letters, not garbled)?
Return STRICT JSON only: {{"fact_preserved": true|false, "is_georgian": true|false, "evidence": "<one sentence citing the Georgian words>"}}"""


def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def gemini_check(client, types, source: str, hyp: str, fact: str) -> dict:
    delay = 10.0
    for attempt in range(8):
        try:
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=PROMPT.format(source=source, hyp=hyp, fact=fact),
                config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"),
            )
            out = json.loads(resp.text)
            return {"fact_preserved": bool(out["fact_preserved"]), "is_georgian": bool(out["is_georgian"]),
                    "evidence": str(out.get("evidence", ""))}
        except Exception as exc:
            if attempt == 7:
                return {"error": str(exc)[:300]}
            time.sleep(delay)
            delay = min(delay * 2, 300)
    return {"error": "unreachable"}


def jev_check(client, Noul, source: str, hyp: str, fact: str) -> dict:
    resp = client.system_one(
        state={"turkish_subtitle": source, "georgian_translation": hyp, "fact_to_preserve": fact},
        questions={
            "fact_preserved": Noul(instructions=
                "Does `georgian_translation` preserve `fact_to_preserve` from `turkish_subtitle`? No if the fact "
                "is lost, changed, reversed, made explicit where the source leaves it open, or the text is not "
                "understandable Georgian."
            ),
            "is_georgian": Noul(instructions=
                "Is `georgian_translation` real, readable modern Georgian, rather than another language written "
                "in Georgian letters or garbled text?"
            ),
        },
        model=JEV_MODEL,
    )
    a = resp.answers
    return {"p_fact_preserved": float(a["fact_preserved"].noul), "p_is_georgian": float(a["is_georgian"].noul)}


def kappa(x: list[bool], y: list[bool]) -> float | None:
    n = len(x)
    if n == 0:
        return None
    po = sum(a == b for a, b in zip(x, y)) / n
    px, py = sum(x) / n, sum(y) / n
    pe = px * py + (1 - px) * (1 - py)
    return None if pe == 1 else (po - pe) / (1 - pe)


def main() -> None:
    load_env()
    from google import genai
    from google.genai import types
    from typesafe_sdk import Noul, TypeSafeClient

    gclient = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    scenes = [json.loads(l) for l in (ROOT / "data/manifests/subtitle_challenge_tr.jsonl").open(encoding="utf-8")]
    results = json.loads(OUT.read_text(encoding="utf-8"))["results"] if OUT.exists() else {}
    with TypeSafeClient() as jclient:
        for sysid in SYSTEMS:
            preds = {json.loads(l)["item_id"]: json.loads(l)
                     for l in (RUNS / f"subtitle_{sysid}_tr-ka_{TS}" / "predictions.jsonl").open(encoding="utf-8")}
            for sc in scenes:
                key = f"{sysid}::{sc['item_id']}"
                if key in results and "error" not in results[key].get("gemini", {}):
                    continue
                hyp = preds[sc["item_id"]]["hypothesis"]
                fact = sc["metadata"]["fact_to_preserve"]
                results[key] = {
                    "system": sysid, "item_id": sc["item_id"], "phenomenon": sc["metadata"]["phenomenon"],
                    "hypothesis": hyp, "pivot_english": preds[sc["item_id"]].get("pivot_english"),
                    "gemini": gemini_check(gclient, types, sc["source"], hyp, fact),
                    "jev": jev_check(jclient, Noul, sc["source"], hyp, fact),
                }
                print(key, results[key]["gemini"].get("fact_preserved"), round(results[key]["jev"]["p_fact_preserved"], 2))
                OUT.write_text(json.dumps({"results": results}, ensure_ascii=False, indent=1), encoding="utf-8")

    summary = {}
    for sysid in SYSTEMS:
        rows = [r for r in results.values() if r["system"] == sysid and "error" not in r["gemini"]]
        summary[sysid] = {
            "n": len(rows),
            "gemini_fact_preserved": sum(r["gemini"]["fact_preserved"] for r in rows),
            "gemini_is_georgian": sum(r["gemini"]["is_georgian"] for r in rows),
            "jev_fact_preserved_p_gt_0.5": sum(r["jev"]["p_fact_preserved"] > 0.5 for r in rows),
            "jev_is_georgian_p_gt_0.5": sum(r["jev"]["p_is_georgian"] > 0.5 for r in rows),
        }
    allr = [r for r in results.values() if "error" not in r["gemini"]]
    agreement = {
        "fact_preserved_kappa": kappa([r["gemini"]["fact_preserved"] for r in allr],
                                      [r["jev"]["p_fact_preserved"] > 0.5 for r in allr]),
        "is_georgian_kappa": kappa([r["gemini"]["is_georgian"] for r in allr],
                                   [r["jev"]["p_is_georgian"] > 0.5 for r in allr]),
        "n": len(allr),
    }
    OUT.write_text(json.dumps({"checkers": {"gemini": GEMINI_MODEL, "jev": JEV_MODEL, "jev_threshold": 0.5},
                               "date": time.strftime("%Y-%m-%d"), "prompt": PROMPT, "summary": summary,
                               "checker_agreement": agreement, "results": results}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(json.dumps(summary, indent=1), agreement)


if __name__ == "__main__":
    main()
