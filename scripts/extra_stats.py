"""Two statistics the audit asked for, computed offline from committed files (CPU only).

1. Route x model size: does the direct-minus-pivot BLEU gap change between NLLB-600M and NLLB-3.3B?
   Interaction = (direct - pivot)_3.3B - (direct - pivot)_600M, with one article-cluster draw shared by all four
   systems (paired), 10,000 resamples, seed 20261209.
2. Judge first-position preference: share of A/B choices (blind + swap rounds) that picked the first-shown
   candidate, with an article-clustered bootstrap CI.

uv run python scripts/extra_stats.py  ->  runs/extra_stats_20261213.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sacrebleu.metrics import BLEU

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mtbench.config import load_scoring_config  # noqa: E402
from mtbench.metrics import _cluster_indices, normalize_text  # noqa: E402

RUNS = ROOT / "runs"
N_BOOT, SEED = 10000, 20261209


def load(p: Path) -> dict[str, dict]:
    return {r["item_id"]: r for r in (json.loads(l) for l in p.open(encoding="utf-8"))}


def route_by_scale(direction: str, scoring) -> dict:
    systems = {
        "600m_direct": f"nllb600m-direct_{direction}_test_20261211",
        "600m_pivot": f"nllb600m-pivot_{direction}_test_20261211",
        "33b_direct": f"nllb3.3b-direct_{direction}_test_20261211",
        "33b_pivot": f"nllb3.3b-pivot_{direction}_test_20261211",
    }
    preds = {k: load(RUNS / v / "predictions.jsonl") for k, v in systems.items()}
    ids = sorted(preds["600m_direct"])
    for k, v in preds.items():
        assert sorted(v) == ids, k
    refs = [normalize_text(preds["600m_direct"][i]["reference"], scoring) for i in ids]
    clusters = _cluster_indices([preds["600m_direct"][i]["cluster_id"] for i in ids])
    scorer = BLEU(tokenize=scoring.bleu.tokenize, lowercase=scoring.bleu.lowercase, smooth_method=scoring.bleu.smooth_method)
    tok_r = [scorer._preprocess_segment(r) for r in refs]
    ref_infos = [scorer._extract_reference_info([r]) for r in tok_r]
    cstats = {}
    for k, v in preds.items():
        hyp = [scorer._preprocess_segment(normalize_text(v[i]["hypothesis"], scoring)) for i in ids]
        sent = [scorer._compute_segment_statistics(h, ri) for h, ri in zip(hyp, ref_infos)]
        cstats[k] = np.array([np.sum([sent[i] for i in grp], axis=0) for grp in clusters], dtype=np.float64)

    def bleu(k: str, draw) -> float:
        return float(scorer._compute_score_from_stats(cstats[k][draw].sum(axis=0).tolist()).score)

    def inter(draw) -> tuple[float, float, float]:
        g600 = bleu("600m_direct", draw) - bleu("600m_pivot", draw)
        g33 = bleu("33b_direct", draw) - bleu("33b_pivot", draw)
        return g600, g33, g33 - g600

    allc = np.arange(len(clusters))
    p600, p33, pint = inter(allc)
    rng = np.random.default_rng(SEED)
    boots = np.array([inter(rng.integers(0, len(clusters), size=len(clusters))) for _ in range(N_BOOT)])
    lo, hi = np.percentile(boots[:, 2], [2.5, 97.5])
    return {
        "direction": direction, "n_items": len(ids), "n_clusters": len(clusters), "num_resamples": N_BOOT, "seed": SEED,
        "gap_600m_direct_minus_pivot": p600, "gap_33b_direct_minus_pivot": p33,
        "interaction_33b_gap_minus_600m_gap": {"point": pint, "ci_low": float(lo), "ci_high": float(hi)},
    }


def first_position(run_dir: str, judge_id: str) -> dict:
    rows = [json.loads(l) for l in (RUNS / run_dir / "judge_rounds.jsonl").open(encoding="utf-8")]
    picks = [(r["cluster_id"], r["raw_display_label"] == "A") for r in rows
             if r["judge_id"] == judge_id and r["round_name"] in ("blind", "swap") and r.get("raw_display_label") in ("A", "B")]
    clusters = _cluster_indices([c for c, _ in picks])
    a = np.array([x for _, x in picks], dtype=float)
    sums = np.array([a[g].sum() for g in clusters])
    cnts = np.array([len(g) for g in clusters])
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(N_BOOT):
        d = rng.integers(0, len(clusters), size=len(clusters))
        boots.append(sums[d].sum() / cnts[d].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_ab_choices": int(len(a)), "picked_first": int(a.sum()), "rate": float(a.mean()),
            "ci_low": float(lo), "ci_high": float(hi)}


def main() -> None:
    scoring = load_scoring_config(ROOT / "configs" / "scoring.yaml").scoring
    out = {"route_by_scale": {d: route_by_scale(d, scoring) for d in ("tr-ka", "ka-tr")}, "first_position": {}}
    for d in ("tr-ka", "ka-tr"):
        for jid in ("gemini-3.8-flash", "qwen3-32b", "gemma3-27b", "phi4", "jev-1.14"):
            out["first_position"][f"nllb600m_{d}_{jid}"] = first_position(f"judge_council_{d}_test_20261211", jid)
        for jid in ("gemini-3.8-flash", "jev-1.14"):
            out["first_position"][f"nllb3.3b_{d}_{jid}"] = first_position(f"judge_main_nllb3.3b_{d}_test_20261213", jid)
    path = RUNS / "extra_stats_20261213.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for d, v in out["route_by_scale"].items():
        print(d, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v["interaction_33b_gap_minus_600m_gap"].items()})
    for k, v in out["first_position"].items():
        print(k, f"{v['rate']:.3f} [{v['ci_low']:.3f}, {v['ci_high']:.3f}] n={v['n_ab_choices']}")


if __name__ == "__main__":
    main()
