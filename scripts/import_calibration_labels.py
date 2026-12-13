"""Un-blind human calibration labels and write HumanCalibrationRecord JSONL per direction.

Input: a JSON list of label objects, as stored by the calibration page db (`labels` collection) or
copied with its "Copy my labels as JSON" button. Each needs direction, item_id, reviewer, decision
(A/B/tie/review) and optionally reference_decision, evidence, mode.

Run this only after every judge round is recorded: it opens the hidden A/B key.

uv run python scripts/import_calibration_labels.py labels.json
then, per direction:
uv run mtbench judge --aggregate-only --human-labels runs/calibration_nllb600m_20261211/human_labels_<dir>.jsonl ...
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mtbench.schemas import HumanCalibrationRecord, write_jsonl  # noqa: E402

CAL = ROOT / "runs" / "calibration_nllb600m_20261211"


def verify_keys() -> None:
    expected = {}
    for line in (CAL / "ab_mapping_SHA256.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        expected[name.lstrip("*")] = digest
    for name, digest in expected.items():
        actual = hashlib.sha256((CAL / name).read_bytes()).hexdigest()
        if actual != digest:
            raise SystemExit(f"hidden key {name} does not match its committed SHA-256")


def to_canonical(label: str, dmap: dict[str, str]) -> str | None:
    if not label:
        return None
    if label in ("A", "B"):
        return dmap[label]
    if label in ("tie", "review"):
        return label
    raise ValueError(f"unknown label {label!r}")


def main(path: str) -> None:
    verify_keys()
    labels = json.loads(Path(path).read_text(encoding="utf-8"))
    for direction in ("tr-ka", "ka-tr"):
        key = json.loads((CAL / f"ab_mapping_{direction}_HIDDEN.json").read_text(encoding="utf-8"))
        sheet = {r["item_id"]: r for r in json.loads((CAL / f"blind_sheet_{direction}.json").read_text(encoding="utf-8"))}
        recs = []
        for lab in labels:
            if lab.get("direction") != direction or not lab.get("decision"):
                continue
            iid = lab["item_id"]
            src = to_canonical(lab["decision"], key[iid])
            ref = to_canonical(lab.get("reference_decision", ""), key[iid])
            recs.append(HumanCalibrationRecord(
                item_id=iid,
                cluster_id=sheet[iid]["cluster_id"],
                direction=direction,
                reviewer_id=lab.get("reviewer") or "anon",
                source_decision=src,
                reference_decision=ref,
                reference_conflict=bool(ref and ref != src),
                evidence=lab.get("evidence", ""),
                notes=f"mode={lab.get('mode', 'reference-only (Georgian source hidden)' if direction == 'ka-tr' else 'backtranslation-assisted')}",
            ))
        if not recs:
            print(direction, "no labels yet")
            continue
        recs.sort(key=lambda r: r.item_id)
        out = CAL / f"human_labels_{direction}.jsonl"
        write_jsonl(out, recs)
        print(direction, len(recs), "labels ->", out)


if __name__ == "__main__":
    main(sys.argv[1])
