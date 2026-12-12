"""Colab A100: (1) pivot step-2 rerun with non-modern Georgian tokens banned; (2) FARABI LoRA on NLLB-3.3B.

Run repeatedly; each call does the NEXT pending step only, then packs results, so every
`colab exec` stays short and nothing is lost if the VM is reclaimed:
  colab upload -s p4l <bundle.tar.gz> /content/mtbench_bundle.tar.gz
  colab exec --timeout 0 -s p4l -f scripts/colab_a100_lora33_ban.py      (repeat until ALL DONE)
  colab download -s p4l /content/lora33_ban_results.tar.gz <local>
ASCII only (colab exec -f reads the file in the Windows code page).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK = Path("/content/mtbench")
BUNDLE = Path("/content/mtbench_bundle.tar.gz")
OUT_TAR = Path("/content/lora33_ban_results.tar.gz")
TS = "20261211"
PAIR_CFG = "configs/pair_tr_ka.yaml"
M33 = "facebook/nllb-200-3.3B"
M600 = "facebook/nllb-200-distilled-600M"
ADAPTER_DIR = "checkpoints/nllb3.3b_farabi_lora_tr_ka"
NEW_PREFIXES = ("nllb600m-pivot-noarchaic", "nllb3.3b-pivot-noarchaic", "subtitle_nllb600m-pivot-noarchaic",
                "subtitle_nllb3.3b-pivot-noarchaic", "nllb3.3b-farabi-lora", "subtitle_nllb3.3b-farabi-lora",
                "nllb600m-pivot-rerun", "nllb3.3b-pivot-rerun", "subtitle_nllb600m-pivot-rerun",
                "subtitle_nllb3.3b-pivot-rerun")

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TORCH", "1")


def sh(cmd: list[str]) -> None:
    print("\n>>> RUN:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(WORK), check=True)


def pack() -> None:
    with tarfile.open(OUT_TAR, "w:gz") as tf:
        for p in sorted((WORK / "runs").iterdir()):
            if p.name.startswith(NEW_PREFIXES):
                tf.add(p, arcname=f"runs/{p.name}")
        man = WORK / "runs" / f"nllb3.3b-farabi-lora_train_manifest_{TS}.json"
        if man.exists():
            tf.add(man, arcname=f"runs/{man.name}")
        best = WORK / ADAPTER_DIR / "best_adapter"
        if best.exists():
            tf.add(best, arcname=f"{ADAPTER_DIR}/best_adapter")
    print("PACKED", OUT_TAR, f"{OUT_TAR.stat().st_size / 1e6:.1f} MB", flush=True)


def setup() -> None:
    if (WORK / "configs" / "pair_tr_ka.yaml").exists():
        return
    WORK.mkdir(parents=True, exist_ok=True)
    with tarfile.open(BUNDLE, "r:gz") as tf:
        tf.extractall(WORK, filter="data")
    sh([sys.executable, "-m", "pip", "install", "-q", "sacrebleu>=2.4.3", "sentencepiece>=0.2.0", "peft>=0.13.0",
        "accelerate>=1.0.0", "datasets>=3.0.0", "pydantic>=2.9.0", "pyyaml>=6.0.2", "regex", "httpx", "scikit-learn"])
    sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."])
    sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])


def ban_step(model_id: str, tag: str, ban: bool = True) -> None:
    """Re-run ONLY pivot pass 2 (eng_Latn -> kat_Geor) from the saved English strings, banning every
    vocabulary token that contains a non-modern Georgian letter (U+10F1-U+10F6). Pass 1 is unchanged."""
    import torch
    import transformers
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    suffix = "noarchaic" if ban else "rerun"  # rerun = same hardware/batching, no ban (control)
    jobs = [(f"runs/{tag}-pivot_tr-ka_test_{TS}", f"runs/{tag}-pivot-{suffix}_tr-ka_test_{TS}"),
            (f"runs/subtitle_{tag}-pivot_tr-ka_{TS}", f"runs/subtitle_{tag}-pivot-{suffix}_tr-ka_{TS}")]
    if all((WORK / out / "predictions.jsonl").exists() for _, out in jobs):
        return
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to("cuda").eval()
    banned_chars = {chr(c) for c in range(0x10F1, 0x10F7)}
    banned = [[i] for t, i in tok.get_vocab().items() if any(ch in banned_chars for ch in t)] if ban else []
    print(f"{tag}: banning {len(banned)} vocabulary tokens", flush=True)
    tok.src_lang = "eng_Latn"
    bos = tok.convert_tokens_to_ids("kat_Geor")
    for src_dir, out_dir in jobs:
        rows = [json.loads(l) for l in (WORK / src_dir / "predictions.jsonl").open(encoding="utf-8")]
        hyps: list[str] = []
        t0 = time.perf_counter()
        for i in range(0, len(rows), 16):
            en = [r["pivot_english"] for r in rows[i:i + 16]]
            enc = tok(en, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
            with torch.inference_mode():
                out = model.generate(**enc, forced_bos_token_id=bos, num_beams=4, max_new_tokens=256,
                                     do_sample=False, **({"bad_words_ids": banned} if banned else {}))
            hyps += [s.strip() for s in tok.batch_decode(out, skip_special_tokens=True)]
        el = time.perf_counter() - t0
        od = WORK / out_dir
        od.mkdir(parents=True, exist_ok=True)
        with (od / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            for r, h in zip(rows, hyps):
                r = dict(r, hypothesis=h, system_id=f"{tag}-pivot-{suffix}", latency_ms=round(1000 * el / len(rows), 2))
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        (od / "manifest.json").write_text(json.dumps({
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "frozen": True,
            "system_id": f"{tag}-pivot-{suffix}", "model_id": model_id, "route": "pivot",
            "pass1": f"reused unchanged from {src_dir} (pivot_english)",
            "pass2": ("eng_Latn -> kat_Geor with bad_words_ids = all tokens containing U+10F1-U+10F6" if ban
                      else "eng_Latn -> kat_Geor, no ban (control: same GPU and batching as the ban run)"),
            "n_banned_tokens": len(banned),
            "decoding": {"num_beams": 4, "max_new_tokens": 256, "do_sample": False, "batch_size": 16},
            "n_items": len(rows), "elapsed_seconds": round(el, 2),
            "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                            "gpu_name": torch.cuda.get_device_name(0), "dtype": "bfloat16"},
        }, indent=2), encoding="utf-8")
        print("wrote", out_dir, flush=True)
    del model
    torch.cuda.empty_cache()


def train_step() -> None:
    if (WORK / ADAPTER_DIR / "best_adapter").exists():
        return
    sh(["mtbench", "train-lora", "--pair-config", PAIR_CFG, "--model-id", M33, "--backbone-kind", "nllb",
        "--output-dir", ADAPTER_DIR, "--lora-r", "16", "--epochs", "2", "--learning-rate", "2e-4",
        "--batch-size", "16", "--grad-accum-steps", "2"])
    # the trainer writes its manifest next to the adapter; copy it to runs/ for the repo
    for cand in (WORK / ADAPTER_DIR).glob("*manifest*.json"):
        (WORK / "runs" / f"nllb3.3b-farabi-lora_train_manifest_{TS}.json").write_text(cand.read_text(encoding="utf-8"), encoding="utf-8")


def adapted_translate_step() -> None:
    jobs = [("tr-ka", f"data/processed/flores_test_tr-ka.jsonl", f"runs/nllb3.3b-farabi-lora_tr-ka_test_{TS}"),
            ("ka-tr", f"data/processed/flores_test_ka-tr.jsonl", f"runs/nllb3.3b-farabi-lora_ka-tr_test_{TS}"),
            ("tr-ka", "data/manifests/subtitle_challenge_tr.jsonl", f"runs/subtitle_nllb3.3b-farabi-lora_tr-ka_{TS}")]
    for direction, inp, out in jobs:
        if (WORK / out / "predictions.jsonl").exists():
            continue
        sh(["mtbench", "translate", "--frozen", "--pair-config", PAIR_CFG, "--input-jsonl", inp,
            "--direction", direction, "--route", "adapted_direct", "--system-id", "nllb3.3b-farabi-lora",
            "--model-id", M33, "--backbone-kind", "nllb", "--adapter-path", f"{ADAPTER_DIR}/best_adapter",
            "--num-beams", "4", "--batch-size", "16", "--output-dir", out])
        pack()
        return  # one translation job per exec


def main() -> None:
    setup()
    steps = [
        ("ban600m", lambda: ban_step(M600, "nllb600m"),
         lambda: (WORK / f"runs/subtitle_nllb600m-pivot-noarchaic_tr-ka_{TS}/predictions.jsonl").exists()),
        ("ban33", lambda: ban_step(M33, "nllb3.3b"),
         lambda: (WORK / f"runs/subtitle_nllb3.3b-pivot-noarchaic_tr-ka_{TS}/predictions.jsonl").exists()),
        ("train33", train_step, lambda: (WORK / ADAPTER_DIR / "best_adapter").exists()),
        ("translate33", adapted_translate_step,
         lambda: (WORK / f"runs/subtitle_nllb3.3b-farabi-lora_tr-ka_{TS}/predictions.jsonl").exists()),
        ("ctrl600m", lambda: ban_step(M600, "nllb600m", ban=False),
         lambda: (WORK / f"runs/subtitle_nllb600m-pivot-rerun_tr-ka_{TS}/predictions.jsonl").exists()),
        ("ctrl33", lambda: ban_step(M33, "nllb3.3b", ban=False),
         lambda: (WORK / f"runs/subtitle_nllb3.3b-pivot-rerun_tr-ka_{TS}/predictions.jsonl").exists()),
    ]
    for name, run, done in steps:
        if done():
            continue
        print(f"=== STEP {name} ===", flush=True)
        run()
        pack()
        print(f"=== STEP {name} FINISHED ===", flush=True)
        if not all(d() for _, _, d in steps):
            print("MORE STEPS PENDING", flush=True)
        else:
            print("ALL DONE", flush=True)
        return
    pack()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
