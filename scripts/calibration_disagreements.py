"""Inspect reviewer-vs-main-judge disagreements on the calibration subset (Slide 15: inspect before trusting).

Writes runs/calibration_nllb600m_20261211/calibration_disagreements_<direction>_20261213.json with the reviewer x judge
confusion matrix and every direct-vs-pivot flip (with source, back-translations, and the judge's evidence).
Run only after the hidden key has been opened by scripts/import_calibration_labels.py.

uv run python scripts/calibration_disagreements.py [direction]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT / "runs" / "calibration_nllb600m_20261211"
JUDGE = "gemini-3.8-flash"
LABELS = ["direct", "pivot", "tie", "review"]


def main(direction: str = "tr-ka") -> None:
    human = {json.loads(l)["item_id"]: json.loads(l) for l in (CAL / f"human_labels_{direction}.jsonl").open(encoding="utf-8")}
    jdir = ROOT / "runs" / f"judge_council_{direction}_test_20261211"
    cons = {}
    for l in (jdir / "judge_consolidated.jsonl").open(encoding="utf-8"):
        r = json.loads(l)
        if r["judge_id"] == JUDGE:
            cons[r["item_id"]] = r
    evid = {}
    for l in (jdir / "judge_rounds.jsonl").open(encoding="utf-8"):
        r = json.loads(l)
        if r["judge_id"] == JUDGE and r["round_name"] == "reference":
            evid[r["item_id"]] = r.get("evidence") or ""
    key = json.loads((CAL / f"ab_mapping_{direction}_HIDDEN.json").read_text(encoding="utf-8"))
    sheet = {r["item_id"]: r for r in json.loads((CAL / f"blind_sheet_{direction}.json").read_text(encoding="utf-8"))}
    bt_path = CAL / f"backtranslations_{direction}.json"
    bt = json.loads(bt_path.read_text(encoding="utf-8"))["items"] if bt_path.exists() else {}

    conf = {r: {c: 0 for c in LABELS} for r in LABELS}
    flips = []
    for iid, h in sorted(human.items()):
        hv = h["source_decision"] or "review"
        jv = (cons.get(iid) or {}).get("final_vote") or "review"
        conf[hv][jv] += 1
        if {hv, jv} == {"direct", "pivot"}:
            inv = {v: k for k, v in key[iid].items()}  # canonical -> display label
            s = sheet[iid]
            flips.append({
                "item_id": iid, "reviewer": hv, "judge": jv,
                "source": s["source"],
                "direct_output": s[f"candidate_{inv['direct']}"], "pivot_output": s[f"candidate_{inv['pivot']}"],
                "direct_backtranslation": (bt.get(iid) or {}).get(inv["direct"]),
                "pivot_backtranslation": (bt.get(iid) or {}).get(inv["pivot"]),
                "reference": s.get("reference_REVEAL_AFTER_SOURCE_DECISION"),
                "judge_reference_round_evidence": evid.get(iid, "")[:600],
            })
    out = {"direction": direction, "judge": JUDGE, "labels": LABELS, "confusion": conf,
           "reviewer_counts": dict(Counter((h["source_decision"] or "review") for h in human.values())),
           "judge_counts": dict(Counter(((cons.get(i) or {}).get("final_vote") or "review") for i in human)),
           "flips": flips}
    path = CAL / f"calibration_disagreements_{direction}_20261213.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("confusion", "reviewer_counts", "judge_counts")}, indent=1), len(flips), "flips")


if __name__ == "__main__":
    main(*sys.argv[1:])
