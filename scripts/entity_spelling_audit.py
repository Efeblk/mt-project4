"""Named-entity spelling audit for Georgian -> Turkish (Bonus #7: Georgian script as the hard part).

Georgian has its own script, so a Latin-script name in the original (e.g. "Gordon Johndroe") reaches
Turkish only after a round trip through Georgian letters (გორდონ ჯონდრო). The direct route has to
re-invent the Latin spelling; the pivot route passes through English, where the original spelling
may come back. Metric: share of reference name tokens (capitalised, not sentence-initial, apostrophe
suffix stripped) that appear verbatim in the hypothesis. 95% article-clustered bootstrap CI on the
paired difference (direct - pivot).

uv run python scripts/entity_spelling_audit.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
TS = "20261211"
NAME = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-ZÇĞİÖŞÜ][\w\-]*[a-zçğıöşü][\w\-]*)")
STOP = {"Bu", "Bir", "Ve", "Ancak", "Ama", "Daha", "Bunun", "Pazar", "Pazartesi", "Salı", "Çarşamba", "Perşembe",
        "Cuma", "Cumartesi", "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül",
        "Ekim", "Kasım", "Aralık"}


def names(text: str) -> list[str]:
    out = []
    for m in NAME.finditer(text):
        tok = re.split(r"['’]", m.group(1))[0]
        if len(tok) >= 3 and tok not in STOP:
            out.append(tok)
    return out


def load(p: Path) -> dict:
    return {json.loads(l)["item_id"]: json.loads(l) for l in p.open(encoding="utf-8")}


def main() -> None:
    report = {}
    for model in ["nllb600m", "nllb3.3b", "madlad3b"]:
        d = load(RUNS / f"{model}-direct_ka-tr_test_{TS}" / "predictions.jsonl")
        p = load(RUNS / f"{model}-pivot_ka-tr_test_{TS}" / "predictions.jsonl")
        rows = []
        for iid, rd in d.items():
            ref_names = names(rd["reference"])
            if not ref_names:
                continue
            hd = sum(n in rd["hypothesis"] for n in ref_names)
            hp = sum(n in p[iid]["hypothesis"] for n in ref_names)
            eng = p[iid].get("pivot_english") or ""
            he = sum(n in eng for n in ref_names)
            rows.append((rd["cluster_id"], len(ref_names), hd, hp, he))
        clusters = sorted({r[0] for r in rows})
        cidx = {c: i for i, c in enumerate(clusters)}
        agg = np.zeros((len(clusters), 4))
        for c, n, hd, hp, he in rows:
            agg[cidx[c]] += (n, hd, hp, he)
        tot = agg.sum(0)
        rng = np.random.default_rng(20261209)
        draws = rng.integers(0, len(clusters), size=(10000, len(clusters)))
        s = agg[draws].sum(1)
        diff = s[:, 1] / s[:, 0] - s[:, 2] / s[:, 0]
        report[model] = {
            "n_items_with_names": len(rows),
            "n_name_tokens": int(tot[0]),
            "direct_exact_rate": float(tot[1] / tot[0]),
            "pivot_exact_rate": float(tot[2] / tot[0]),
            "direct_minus_pivot": {"point": float(tot[1] / tot[0] - tot[2] / tot[0]),
                                   "ci_low": float(np.percentile(diff, 2.5)), "ci_high": float(np.percentile(diff, 97.5))},
        }
        r = report[model]
        print(f"{model:9s} names={r['n_name_tokens']} direct={r['direct_exact_rate']:.3f} pivot={r['pivot_exact_rate']:.3f} "
              f"diff={r['direct_minus_pivot']}")
    out = RUNS / f"audit_entity_spelling_ka-tr_{TS}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
