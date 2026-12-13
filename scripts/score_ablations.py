"""Score the 2026-12-13 ablations (pivot language, oracle pivot, beam size, full fine-tune, forgetting).

Writes standard `mtbench score` reports (runs/score_<a>_vs_<b>_<dir>_test_20261213.json) for every
comparison whose two prediction files exist, and runs/ablations_summary_20261213.json with:
  - pseudo-Georgian counts (archaic letters / decoded Bulgarian) per system (tr-ka);
  - intermediate-string quality: the pivot string vs the human FLORES string of the pivot language
    (English: eng_Latn; Russian: rus_Cyrl; Azerbaijani: azj_Latn), corpus BLEU / chrF++.

uv run python scripts/score_ablations.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import sacrebleu

sys.path.insert(0, str(Path(__file__).parent))
from audit_pseudo_georgian import is_decoded_bulgarian, is_pseudo_georgian  # noqa: E402

R = Path("runs")
DIRS = ["tr-ka", "ka-tr"]
FLORES = Path("data/raw/flores200_dataset/devtest")


def pred(system: str, d: str) -> Path | None:
    for date in ("20261213", "20261211"):
        p = R / f"{system}_{d}_test_{date}" / "predictions.jsonl"
        if p.exists():
            return p
    return None


# (system_a, system_b, short tag): A - B
# NLLB-3.3B: the official pivot ran on a Colab A100, the ablations on the local GPU, so 3.3B ablations are
# compared with `nllb3.3b-pivot-control` (the English pivot re-decoded on the same GPU); the hardware effect itself
# is scored as pivot-control vs pivot.
COMPARISONS = [("nllb3.3b-pivot-control", "nllb3.3b-pivot", "nllb3.3b_pivot_control_vs_pivot")]
for m in ("nllb600m", "nllb3.3b"):
    base = f"{m}-pivot-control" if m == "nllb3.3b" else f"{m}-pivot"
    for v in ("pivot-rus", "pivot-aze", "oracle-pivot"):
        COMPARISONS.append((f"{m}-{v}", base, f"{m}_{v.replace('-', '_')}_vs_pivot"))
        COMPARISONS.append((f"{m}-direct", f"{m}-{v}", f"{m}_direct_vs_{v.replace('-', '_')}"))
for k in (1, 8):
    COMPARISONS.append((f"nllb600m-direct-beam{k}", f"nllb600m-pivot-beam{k}", f"nllb600m_beam{k}_direct_vs_pivot"))
COMPARISONS += [
    ("nllb600m-fullft-direct", "nllb600m-direct", "nllb600m_fullft_vs_direct"),
    ("nllb600m-fullft-direct", "nllb600m-farabi-lora", "nllb600m_fullft_vs_lora"),
    ("nllb600m-fullft-direct", "nllb600m-pivot", "nllb600m_fullft_vs_pivot"),
    ("nllb600m-fullft-pivot", "nllb600m-pivot", "nllb600m_fullft_pivot_vs_pivot"),
    ("nllb600m-farabi-lora-pivot", "nllb600m-pivot", "nllb600m_lora_pivot_vs_pivot"),
]

FLORES_CODE = {"eng_Latn": "eng_Latn", "rus_Cyrl": "rus_Cyrl", "azj_Latn": "azj_Latn"}


def flores_lines(code: str) -> list[str]:
    return (FLORES / f"{code}.devtest").read_text(encoding="utf-8").splitlines()


def main() -> None:
    for a, b, tag in COMPARISONS:
        for d in DIRS:
            pa, pb = pred(a, d), pred(b, d)
            out = R / f"score_{tag}_{d}_test_20261213.json"
            if not (pa and pb) or out.exists():
                continue
            print("score", out.name, flush=True)
            subprocess.run([sys.executable, "-m", "mtbench.cli", "score", "--direction", d, "--system-a", str(pa),
                            "--system-b", str(pb), "--output-json", str(out)], check=True)

    summary: dict = {"pseudo_georgian_tr-ka": {}, "intermediate_quality": {}}
    systems = sorted({p.parent.name.rsplit("_", 3)[0] for p in R.glob("*_test_2026121[13]/predictions.jsonl")})
    for s in systems:
        p = pred(s, "tr-ka")
        if p:
            recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
            arch = {r["item_id"] for r in recs if is_pseudo_georgian(r["hypothesis"])}
            bulg = {r["item_id"] for r in recs if is_decoded_bulgarian(r["hypothesis"])}
            summary["pseudo_georgian_tr-ka"][s] = {"n": len(recs), "archaic": len(arch), "decoded_bulgarian": len(bulg),
                                                   "either": len(arch | bulg), "item_ids": sorted(arch | bulg)}
        for d in DIRS:
            p = pred(s, d)
            if not p:
                continue
            recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
            if recs[0].get("route") != "pivot" or not recs[0].get("pivot_english"):
                continue
            code = (recs[0].get("metadata") or {}).get("pivot_lang") or "eng_Latn"
            if "oracle" in s:
                continue
            ref = flores_lines(FLORES_CODE[code])
            idx = [int(r["item_id"].rsplit("_", 1)[1]) for r in recs]
            hyps, refs = [r["pivot_english"] for r in recs], [ref[i] for i in idx]
            summary["intermediate_quality"][f"{s}|{d}"] = {
                "pivot_lang": code, "n": len(recs),
                "bleu": sacrebleu.corpus_bleu(hyps, [refs], tokenize="flores200").score,
                "chrf_pp": sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score,
            }
    (R / "ablations_summary_20261213.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {kk: (vv if not isinstance(vv, dict) else {x: y for x, y in vv.items() if x != "item_ids"})
                           for kk, vv in v.items()} for k, v in summary.items()}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
