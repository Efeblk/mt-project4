"""Colab A100/L4: NLLB-3.3B pivot ablations (same-GPU English control / oracle / Russian / Azerbaijani pivot).

On a 12 GB local GPU the 3.3B model with beam 4 spills into shared memory (~3 h); on an A100 it takes minutes.
Each call runs the NEXT pending (step, direction) job only, then packs every finished run:
  colab upload -s p4a <bundle.tar.gz> /content/mtbench_bundle.tar.gz
  colab exec --timeout 0 -s p4a -f scripts/colab_a100_pivot_ablation_33b.py     (repeat until ALL DONE)
  colab download -s p4a /content/ablation33_results.tar.gz <local>
ASCII only (colab exec -f reads the file in the Windows code page).
"""
from __future__ import annotations

import os
import subprocess
import sys
import tarfile
from pathlib import Path

WORK = Path("/content/mtbench")
BUNDLE = Path("/content/mtbench_bundle.tar.gz")
OUT_TAR = Path("/content/ablation33_results.tar.gz")
JOBS = [(step, d) for step in ("eng", "oracle", "rus", "aze") for d in ("tr-ka", "ka-tr")]
NAMES = {"eng": "nllb3.3b-pivot-control", "oracle": "nllb3.3b-oracle-pivot", "rus": "nllb3.3b-pivot-rus", "aze": "nllb3.3b-pivot-aze"}
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def sh(cmd: list[str]) -> None:
    print("\n>>> RUN:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(WORK), check=True)


def setup() -> None:
    # mtbench is imported from src/ via PYTHONPATH (no editable install: the bundle has no README for pyproject)
    os.environ["PYTHONPATH"] = str(WORK / "src")
    marker = WORK / ".setup_done"
    if marker.exists():
        return
    WORK.mkdir(parents=True, exist_ok=True)
    with tarfile.open(BUNDLE, "r:gz") as tf:
        tf.extractall(WORK, filter="data")
    sh([sys.executable, "-m", "pip", "install", "-q", "sacrebleu>=2.4.3", "sentencepiece>=0.2.0",
        "pydantic>=2.9.0", "pyyaml>=6.0.2", "regex"])
    sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    marker.write_text("ok")


def out_dir(step: str, d: str) -> Path:
    return WORK / "runs" / f"{NAMES[step]}_{d}_test_20261213"


def pack() -> None:
    with tarfile.open(OUT_TAR, "w:gz") as tf:
        for step, d in JOBS:
            p = out_dir(step, d)
            if (p / "predictions.jsonl").exists():
                tf.add(p, arcname=f"runs/{p.name}")
    print("PACKED", OUT_TAR, f"{OUT_TAR.stat().st_size / 1e6:.1f} MB", flush=True)


def main() -> None:
    setup()
    pending = [(s, d) for s, d in JOBS if not (out_dir(s, d) / "predictions.jsonl").exists()]
    if pending:
        s, d = pending[0]
        sh([sys.executable, "scripts/pivot_ablation.py", "--model", "3.3b", "--steps", s, "--directions", d,
            "--batch-size", "16"])
    pack()
    left = [(s, d) for s, d in JOBS if not (out_dir(s, d) / "predictions.jsonl").exists()]
    print("ALL DONE" if not left else f"PENDING {len(left)}: {left}", flush=True)


if __name__ == "__main__":
    main()
