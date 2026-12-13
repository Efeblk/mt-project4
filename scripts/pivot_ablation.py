"""Pivot ablations on the frozen FLORES-200 devtest (local GPU).

Systems (written to runs/<system>_<dir>_test_20261213/predictions.jsonl, same schema as the
official runs; the intermediate string is kept in `pivot_english` and its language in metadata):

  <m>-pivot-rus      src -> rus_Cyrl -> tgt      (is English the right pivot? Cyrillic pivot)
  <m>-pivot-aze      src -> azj_Latn -> tgt      (a Turkic pivot next door to Georgia)
  <m>-pivot-control  src -> eng_Latn -> tgt re-decoded on this GPU (same-hardware control for 3.3B,
                     whose official pivot ran on a Colab A100)
  <m>-oracle-pivot   human English (FLORES eng_Latn) -> tgt   (pass 2 only: isolates pass-1 error)
  <m>-direct-beamK / <m>-pivot-beamK             (decoding sensitivity, K in {1, 8})

Usage: python scripts/pivot_ablation.py --model 600m --steps rus aze oracle beam1 beam8
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/pivot_ablation.py --model 3.3b --steps eng oracle rus aze
       (without expandable_segments 3.3B fragments 12 GB and spills into shared memory)
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from mtbench.config import LanguageSpec, load_pair_config
from mtbench.schemas import ParallelItem, PredictionRecord, read_jsonl, write_jsonl
from mtbench.translate import Seq2SeqTranslator

MODELS = {
    "600m": ("facebook/nllb-200-distilled-600M", "nllb600m", 16),
    "3.3b": ("facebook/nllb-200-3.3B", "nllb3.3b", 8),
}
DATE = "20261213"

RUS = LanguageSpec(name="Russian", iso_639_1="ru", bcp47="ru_RU", flores_code="rus_Cyrl",
                   madlad_tag="<2ru>", nllb_code="rus_Cyrl", script="Cyrillic")
AZE = LanguageSpec(name="North Azerbaijani", iso_639_1="az", bcp47="az_AZ", flores_code="azj_Latn",
                   madlad_tag="<2az>", nllb_code="azj_Latn", script="Latin")


def save(out_dir: Path, items, hyps, mids, route, system_id, direction, model_id, tr, beams, extra, t0):
    elapsed = time.perf_counter() - t0
    recs = [
        PredictionRecord(
            item_id=it.item_id, cluster_id=it.cluster_id, direction=direction, route=route,
            system_id=system_id, source=it.source, reference=it.reference, hypothesis=h,
            pivot_english=m, latency_ms=round(elapsed * 1000 / len(items), 2),
            metadata={"domain": it.domain, "split": it.split, **extra},
        )
        for it, h, m in zip(items, hyps, mids)
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "predictions.jsonl", recs)
    import torch, transformers

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "frozen": True,
        "direction": direction, "route": route, "system_id": system_id, "model_id": model_id,
        "model_commit_hash": tr.commit_hash, **extra,
        "decoding": {"num_beams": beams, "max_new_tokens": 256, "do_sample": False, "batch_size": tr.batch_size},
        "n_items": len(recs), "elapsed_seconds": round(elapsed, 2),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "transformers": transformers.__version__, "device": tr.device,
                        "gpu_name": torch.cuda.get_device_name(0), "dtype": str(tr.dtype)},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out_dir} ({elapsed:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--steps", nargs="+", default=["rus", "aze", "oracle"])
    ap.add_argument("--directions", nargs="+", default=["tr-ka", "ka-tr"])
    ap.add_argument("--batch-size", type=int, default=None, help="3.3B on a 12 GB GPU needs 2 (8 spills into shared memory)")
    args = ap.parse_args()

    pair = load_pair_config("configs/pair_tr_ka.yaml")
    model_id, prefix, bs = MODELS[args.model]
    bs = args.batch_size or bs
    translators: dict[int, Seq2SeqTranslator] = {}

    def get_tr(beams: int) -> Seq2SeqTranslator:
        if beams not in translators:
            if translators:  # share weights: same model, different beam
                base = next(iter(translators.values()))
                import copy
                t = copy.copy(base)
                t.num_beams = beams
                translators[beams] = t
            else:
                translators[beams] = Seq2SeqTranslator(model_id, "nllb", num_beams=beams, batch_size=bs)
        return translators[beams]

    for direction in args.directions:
        src, tgt = pair.resolve_direction(direction)
        items = read_jsonl(f"data/processed/flores_test_{direction}.jsonl", ParallelItem)
        sources = [it.source for it in items]
        for step in args.steps:
            if step in ("rus", "aze", "eng"):
                # "eng" = the official English pivot re-decoded on this GPU: a same-hardware control
                mid = {"rus": RUS, "aze": AZE, "eng": pair.pivot_lang}[step]
                sid, beams, route = f"{prefix}-pivot-{'control' if step == 'eng' else step}", 4, "pivot"
            elif step == "oracle":
                sid, beams, route = f"{prefix}-oracle-pivot", 4, "pivot"
            elif step.startswith("beam"):
                beams = int(step[4:])
                sid, route = None, None
            else:
                raise ValueError(step)

            if step.startswith("beam"):
                for r in ("direct", "pivot"):
                    sid = f"{prefix}-{r}-beam{beams}"
                    out = Path(f"runs/{sid}_{direction}_test_{DATE}")
                    if (out / "predictions.jsonl").exists():
                        print("skip", out); continue
                    tr = get_tr(beams); t0 = time.perf_counter()
                    if r == "direct":
                        hyps = tr.translate_texts(sources, src, tgt, desc=sid)
                        mids = [None] * len(items)
                    else:
                        mids = tr.translate_texts(sources, src, pair.pivot_lang, desc=sid + " p1")
                        hyps = tr.translate_texts(mids, pair.pivot_lang, tgt, desc=sid + " p2")
                    save(out, items, hyps, mids, r, sid, direction, model_id, tr, beams,
                         {"pivot_lang": "eng_Latn" if r == "pivot" else None}, t0)
                continue

            out = Path(f"runs/{sid}_{direction}_test_{DATE}")
            if (out / "predictions.jsonl").exists():
                print("skip", out); continue
            tr = get_tr(beams); t0 = time.perf_counter()
            if step == "oracle":
                mids = [it.english_ref for it in items]
                assert all(mids), "english_ref missing"
                hyps = tr.translate_texts(mids, pair.pivot_lang, tgt, desc=sid)
                extra = {"pivot_lang": "eng_Latn", "pivot_source": "human FLORES eng_Latn reference (oracle pass 1)"}
            else:
                mids = tr.translate_texts(sources, src, mid, desc=sid + " p1")
                hyps = tr.translate_texts(mids, mid, tgt, desc=sid + " p2")
                extra = {"pivot_lang": mid.nllb_code}
            save(out, items, hyps, mids, route, sid, direction, model_id, tr, beams, extra, t0)


if __name__ == "__main__":
    main()
