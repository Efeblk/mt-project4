"""Build the blind calibration page (no A/B key inside) from the frozen blind sheets.

uv run python recipes/calibration_page/build.py  ->  recipes/calibration_page/index.html
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAL = ROOT / "runs" / "calibration_nllb600m_20261211"
HERE = Path(__file__).resolve().parent

bt_path = CAL / "backtranslations_tr-ka.json"
bt = json.loads(bt_path.read_text(encoding="utf-8"))["items"] if bt_path.exists() else {}

data = {}
for d in ["tr-ka", "ka-tr"]:
    rows = json.loads((CAL / f"blind_sheet_{d}.json").read_text(encoding="utf-8"))
    data[d] = []
    for r in rows:
        item = {"id": r["item_id"], "src": r["source"], "a": r["candidate_A"], "b": r["candidate_B"],
                "ref": r["reference_REVEAL_AFTER_SOURCE_DECISION"]}
        b = bt.get(r["item_id"]) if d == "tr-ka" else None
        if b:  # keyed by blind position only: reveals nothing about the route
            item.update(btA=b["A"], btB=b["B"], fA=b["A_nonmodern_letters"], fB=b["B_nonmodern_letters"])
        data[d].append(item)
missing = [r["id"] for r in data["tr-ka"] if "btA" not in r]
if missing:
    print("WARNING: no back-translation for", len(missing), "tr-ka items")
blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
html = (HERE / "template.html").read_text(encoding="utf-8").replace("/*DATA*/null", blob)
(HERE / "index.html").write_text(html, encoding="utf-8")
print("wrote", HERE / "index.html", len(html) // 1024, "KB", {k: len(v) for k, v in data.items()})
