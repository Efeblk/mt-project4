"""Is MADLAD-400-3B's pseudo-Georgian / hallucination a batching or precision artifact?

Re-translates the first 16 FLORES devtest items per direction with batch_size=1 in bf16 and fp32
and compares against the frozen batch-16 bf16 run. Writes /content/madlad_check.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.update(USE_TF="0", TRANSFORMERS_NO_TF="1", USE_TORCH="1")  # protobuf/TF clash on Colab

WORK = Path("/content/mtbench")
sys.path.insert(0, str(WORK / "src"))

import torch  # noqa: E402
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402

ARCH = set("ჱჲჳჴჵჶ")
TAG = {"tr-ka": "<2ka>", "ka-tr": "<2tr>"}
N = 16
tok = AutoTokenizer.from_pretrained("google/madlad400-3b-mt")
report: dict = {}
for dtype_name, dtype in [("bf16", torch.bfloat16), ("fp32", torch.float32)]:
    model = AutoModelForSeq2SeqLM.from_pretrained("google/madlad400-3b-mt", torch_dtype=dtype).to("cuda").eval()
    for d in ["tr-ka", "ka-tr"]:
        rows = [json.loads(x) for x in open(WORK / f"runs/madlad3b-direct_{d}_test_20261211/predictions.jsonl", encoding="utf-8")][:N]
        out = []
        for r in rows:
            enc = tok(f"{TAG[d]} {r['source']}", return_tensors="pt").to("cuda")
            with torch.inference_mode():
                g = model.generate(**enc, num_beams=4, max_new_tokens=256, do_sample=False)
            h = tok.decode(g[0], skip_special_tokens=True).strip()
            out.append({"item_id": r["item_id"], "bs1": h, "batch16": r["hypothesis"],
                        "identical": h == r["hypothesis"], "bs1_pseudo": any(c in ARCH for c in h),
                        "batch16_pseudo": any(c in ARCH for c in r["hypothesis"])})
        key = f"{d}_{dtype_name}"
        report[key] = {"identical": sum(o["identical"] for o in out), "n": N,
                       "bs1_pseudo": sum(o["bs1_pseudo"] for o in out),
                       "batch16_pseudo": sum(o["batch16_pseudo"] for o in out), "items": out}
        print(key, {k: v for k, v in report[key].items() if k != "items"}, flush=True)
    del model
    torch.cuda.empty_cache()
Path("/content/madlad_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print("MADLAD CHECK COMPLETE", flush=True)
