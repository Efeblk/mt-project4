"""Colab: Unbabel/wmt22-comet-da for every system pair present on the VM (both directions).

Run after colab_l4_part1.py and before colab_a100_judges.py (vLLM can change numpy/torch).
Packs results to /content/comet_results.tar.gz.
"""
from __future__ import annotations

import subprocess
import sys
import tarfile
import traceback
from pathlib import Path

WORK = Path("/content/mtbench")
OUT_TAR = Path("/content/comet_results.tar.gz")
TS = "20261211"

PAIRS = [
    ("nllb600m-direct", "nllb600m-pivot", "nllb600m_direct_vs_pivot"),
    ("nllb600m-farabi-lora", "nllb600m-direct", "nllb600m_farabi_vs_direct"),
    ("nllb600m-farabi-lora", "nllb600m-pivot", "nllb600m_farabi_vs_pivot"),
    ("nllb3.3b-direct", "nllb3.3b-pivot", "nllb3.3b_direct_vs_pivot"),
    ("madlad3b-direct", "madlad3b-pivot", "madlad3b_direct_vs_pivot"),
    ("nllb3.3b-direct", "nllb600m-direct", "nllb3.3b_vs_nllb600m_direct"),
]


def main() -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "unbabel-comet>=2.2.2", "setuptools<81"], check=True)
    done = []
    for direction in ["tr-ka", "ka-tr"]:
        for a, b, name in PAIRS:
            pa = WORK / f"runs/{a}_{direction}_test_{TS}/predictions.jsonl"
            pb = WORK / f"runs/{b}_{direction}_test_{TS}/predictions.jsonl"
            if not (pa.exists() and pb.exists()):
                print("skip (missing preds):", name, direction, flush=True)
                continue
            out = f"runs/comet_{name}_{direction}_test_{TS}.json"
            try:
                subprocess.run(["mtbench", "comet", "--system-a", str(pa), "--system-b", str(pb),
                                "--output-json", out, "--batch-size", "64"], cwd=str(WORK), check=True)
                done.append(out)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
    with tarfile.open(OUT_TAR, "w:gz") as tf:
        for out in done:
            tf.add(WORK / out, arcname=out)
    print("COMET COMPLETE:", done, flush=True)


if __name__ == "__main__":
    main()
