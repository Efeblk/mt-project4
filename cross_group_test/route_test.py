"""Cross-group route test (Project 4, bonus 8) -- group `stray`, Turkish <-> Georgian.

One self-contained script any group can run on its own pair. It needs only torch, transformers,
sentencepiece and sacrebleu, and the official FLORES-200 tarball (flores200_dataset/).

It runs the official baseline (facebook/nllb-200-distilled-600M, beam 4) on the first N devtest
items in BOTH directions and three routes:

  direct         X -> Y
  pivot          X -> eng_Latn -> Y          (the English string is saved)
  oracle-pivot   human FLORES English -> Y   (pass 2 only)

and reports, per direction:

  1. BLEU / chrF++ for each route, with article-clustered paired bootstrap 95% CIs (direct - pivot).
  2. Step attribution for the pivot: pass-1 BLEU against the human English, and how much of the
     pivot's loss disappears when pass 1 is perfect (oracle - pivot).
  3. Output-language checks that do not trust BLEU (Slide 18):
       - script share: letters in the target references' main script;
       - unseen characters: characters that never occur in ANY target reference of the split
         (this is how we caught NLLB writing Bulgarian with archaic Georgian letters);
       - source copy: sentence chrF++ against the source >= 60 and higher than against the reference;
       - English leak (pivot): sentence chrF++ against the English intermediate >= 60.
  4. A short list of flagged items to read by hand.

Usage:
  python route_test.py --flores-dir path/to/flores200_dataset --src tur_Latn --tgt kat_Geor --n 200
"""
from __future__ import annotations

import argparse
import json
import random
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

MODEL = "facebook/nllb-200-distilled-600M"
BEAMS = 4
SEED = 20261213


def load_flores(flores_dir: Path, code: str, split: str = "devtest") -> list[str]:
    return (flores_dir / split / f"{code}.{split}").read_text(encoding="utf-8").splitlines()


def load_clusters(flores_dir: Path, split: str = "devtest") -> list[str]:
    lines = (flores_dir / f"metadata_{split}.tsv").read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    return [dict(zip(head, ln.split("\t"))).get("URL", str(i)) for i, ln in enumerate(lines[1:])]


class NLLB:
    def __init__(self, batch_size: int = 16):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.dev == "cuda" and torch.cuda.is_bf16_supported() else (
            torch.float16 if self.dev == "cuda" else torch.float32)
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, dtype=dtype).to(self.dev).eval()
        self.bs = batch_size
        self.revision = getattr(self.model.config, "_commit_hash", None)

    def __call__(self, texts: list[str], src: str, tgt: str) -> list[str]:
        out: list[str] = []
        self.tok.src_lang = src
        bos = self.tok.convert_tokens_to_ids(tgt)
        for i in range(0, len(texts), self.bs):
            enc = self.tok(texts[i:i + self.bs], return_tensors="pt", padding=True, truncation=True,
                           max_length=512).to(self.dev)
            with self.torch.inference_mode():
                gen = self.model.generate(**enc, forced_bos_token_id=bos, num_beams=BEAMS,
                                          max_new_tokens=256, do_sample=False)
            out += [s.strip() for s in self.tok.batch_decode(gen, skip_special_tokens=True)]
            print(f"  {src}->{tgt} {min(i + self.bs, len(texts))}/{len(texts)}", end="\r", flush=True)
        print()
        return out


def corpus(hyps, refs):
    import sacrebleu

    return {"bleu": sacrebleu.corpus_bleu(hyps, [refs], tokenize="flores200").score,
            "chrf_pp": sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score}


def _sentence_stats(hyps, refs, metric: str):
    """Per-sentence sufficient statistics, so each resample is a sum instead of a full re-score."""
    from sacrebleu.metrics import BLEU, CHRF

    if metric == "bleu":
        sc = BLEU(tokenize="flores200")
        th = [sc._preprocess_segment(h) for h in hyps]
        infos = [sc._extract_reference_info([sc._preprocess_segment(r)]) for r in refs]
    else:
        sc = CHRF(word_order=2)
        th = list(hyps)
        infos = [sc._extract_reference_info([r]) for r in refs]
    return sc, [sc._compute_segment_statistics(h, ri) for h, ri in zip(th, infos)]


def clustered_bootstrap(h_a, h_b, refs, clusters, metric: str, n: int = 2000):
    """Paired bootstrap over articles (FLORES sentences from one article are not independent)."""
    import numpy as np

    sc, st_a = _sentence_stats(h_a, refs, metric)
    _, st_b = _sentence_stats(h_b, refs, metric)
    groups = defaultdict(list)
    for i, c in enumerate(clusters):
        groups[c].append(i)
    keys = list(groups)
    ca = np.array([np.sum([st_a[i] for i in groups[k]], axis=0) for k in keys], dtype=np.float64)
    cb = np.array([np.sum([st_b[i] for i in groups[k]], axis=0) for k in keys], dtype=np.float64)
    score = lambda agg: float(sc._compute_score_from_stats(agg.tolist()).score)
    rng = np.random.default_rng(SEED)
    deltas = np.empty(n)
    for b in range(n):
        draw = rng.integers(0, len(keys), size=len(keys))
        deltas[b] = score(ca[draw].sum(axis=0)) - score(cb[draw].sum(axis=0))
    full = score(ca.sum(axis=0)) - score(cb.sum(axis=0))
    lo, hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    return {"delta": full, "ci95": [lo, hi], "significant": lo > 0 or hi < 0, "resamples": n,
            "clusters": len(keys)}


def script_of(ch: str) -> str | None:
    if not ch.isalpha():
        return None
    try:
        return unicodedata.name(ch).split()[0]
    except ValueError:
        return None


def main_script(texts: list[str]) -> str:
    c = Counter(s for t in texts for ch in t if (s := script_of(ch)))
    return c.most_common(1)[0][0]


def sent_chrf(h: str, r: str) -> float:
    import sacrebleu

    return sacrebleu.sentence_chrf(h, [r], word_order=2).score


def audit(hyps, srcs, refs, all_refs, mids=None):
    script = main_script(all_refs)
    charset = {ch for t in all_refs for ch in t}
    rows, flags = [], []
    for i, h in enumerate(hyps):
        letters = [ch for ch in h if script_of(ch)]
        share = sum(script_of(ch) == script for ch in letters) / max(len(letters), 1)
        unseen = sorted({ch for ch in h if ch not in charset and not ch.isspace()})
        c_src, c_ref = sent_chrf(h, srcs[i]), sent_chrf(h, refs[i])
        copy = c_src >= 60 and c_src > c_ref
        leak = bool(mids) and sent_chrf(h, mids[i]) >= 60
        rows.append(share)
        if share < 0.8 or unseen or copy or leak:
            flags.append({"i": i, "script_share": round(share, 3), "unseen_chars": "".join(unseen),
                          "source_copy": copy, "english_leak": leak, "hypothesis": h})
    return {"target_script": script,
            "mean_script_share": sum(rows) / len(rows),
            "n_low_script_share": sum(s < 0.8 for s in rows),
            "n_unseen_chars": sum(bool(f["unseen_chars"]) for f in flags),
            "n_source_copy": sum(f["source_copy"] for f in flags),
            "n_english_leak": sum(f["english_leak"] for f in flags),
            "flagged": flags}


def run_direction(nllb, flores, src, tgt, n, clusters, resamples=2000):
    S, T, E = load_flores(flores, src), load_flores(flores, tgt), load_flores(flores, "eng_Latn")
    srcs, refs, eng, cl = S[:n], T[:n], E[:n], clusters[:n]
    t0 = time.time()
    direct = nllb(srcs, src, tgt)
    p1 = nllb(srcs, src, "eng_Latn")
    pivot = nllb(p1, "eng_Latn", tgt)
    oracle = nllb(eng, "eng_Latn", tgt)
    rep = {
        "direction": f"{src}->{tgt}", "n": n, "elapsed_s": round(time.time() - t0, 1),
        "corpus": {"direct": corpus(direct, refs), "pivot": corpus(pivot, refs),
                   "oracle_pivot": corpus(oracle, refs), "pivot_pass1_vs_human_english": corpus(p1, eng)},
        "direct_minus_pivot": {m: clustered_bootstrap(direct, pivot, refs, cl, m, resamples) for m in ("bleu", "chrf_pp")},
        "oracle_minus_pivot": {m: clustered_bootstrap(oracle, pivot, refs, cl, m, resamples) for m in ("bleu", "chrf_pp")},
        "audit": {"direct": audit(direct, srcs, refs, T), "pivot": audit(pivot, srcs, refs, T, p1),
                  "oracle_pivot": audit(oracle, eng, refs, T, eng)},
    }
    outputs = [{"i": i, "source": srcs[i], "reference": refs[i], "direct": direct[i], "pivot_english": p1[i],
                "pivot": pivot[i], "oracle_pivot": oracle[i]} for i in range(n)]
    return rep, outputs


def to_markdown(reports) -> str:
    L = ["# Cross-group route test", ""]
    for r in reports:
        c = r["corpus"]
        L += [f"## {r['direction']} (n={r['n']}, {MODEL}, beam {BEAMS})", "",
              "| Route | BLEU | chrF++ | low script share | unseen chars | source copy | English leak |",
              "|---|---|---|---|---|---|---|"]
        for k in ("direct", "pivot", "oracle_pivot"):
            a = r["audit"][k]
            L.append(f"| {k} | {c[k]['bleu']:.2f} | {c[k]['chrf_pp']:.2f} | {a['n_low_script_share']} | "
                     f"{a['n_unseen_chars']} | {a['n_source_copy']} | {a['n_english_leak']} |")
        L.append("")
        L.append(f"Pivot pass 1 vs human English: BLEU {c['pivot_pass1_vs_human_english']['bleu']:.2f}.")
        for name in ("direct_minus_pivot", "oracle_minus_pivot"):
            b = r[name]["bleu"]
            L.append(f"- {name.replace('_', ' ')}: BLEU {b['delta']:+.2f} [{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}]"
                     f"{' *' if b['significant'] else ''}")
        L.append("")
        fl = [(k, f) for k in ("direct", "pivot") for f in r["audit"][k]["flagged"]]
        fl = sorted(fl, key=lambda kf: (not kf[1]["unseen_chars"], kf[1]["script_share"]))[:10]
        if fl:
            L += ["Items to read by hand (unseen characters first):", "",
                  "| route | item | script share | unseen | copy | leak | output |", "|---|---|---|---|---|---|---|"]
            for k, f in fl:
                L.append(f"| {k} | {f['i']} | {f['script_share']} | {f['unseen_chars']} | {f['source_copy']} | "
                         f"{f['english_leak']} | {f['hypothesis'][:90].replace('|', '/')} |")
            L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flores-dir", required=True, type=Path)
    ap.add_argument("--src", required=True, help="NLLB code, e.g. tur_Latn")
    ap.add_argument("--tgt", required=True, help="NLLB code, e.g. kat_Geor")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", type=Path, default=Path("route_test_out"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--resamples", type=int, default=2000)
    a = ap.parse_args()

    random.seed(SEED)
    nllb = NLLB(a.batch_size)
    clusters = load_clusters(a.flores_dir)
    reports, outs = [], {}
    for s, t in ((a.src, a.tgt), (a.tgt, a.src)):
        rep, o = run_direction(nllb, a.flores_dir, s, t, a.n, clusters, a.resamples)
        reports.append(rep)
        outs[rep["direction"]] = o
    import sacrebleu, torch, transformers

    a.out.mkdir(parents=True, exist_ok=True)
    meta = {"date_utc": datetime.now(timezone.utc).isoformat(), "model": MODEL, "model_revision": nllb.revision,
            "num_beams": BEAMS, "seed": SEED, "items": f"FLORES-200 devtest first {a.n}",
            "torch": torch.__version__, "transformers": transformers.__version__, "sacrebleu": sacrebleu.__version__,
            "device": nllb.dev}
    (a.out / "report.json").write_text(json.dumps({"meta": meta, "reports": reports}, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    (a.out / "outputs.json").write_text(json.dumps(outs, indent=2, ensure_ascii=False), encoding="utf-8")
    (a.out / "report.md").write_text(to_markdown(reports), encoding="utf-8")
    print((a.out / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
