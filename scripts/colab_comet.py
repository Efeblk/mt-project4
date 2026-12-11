"""Colab: Unbabel/wmt22-comet-da for every system pair present on the VM (both directions).

unbabel-comet pins old numpy/protobuf/torchmetrics that break Colab's preinstalled stack, so it runs in
its own venv (/content/cometenv, Python 3.11) and only imports mtbench.comet_score + mtbench.schemas.
Packs results to /content/comet_results.tar.gz.
"""
from __future__ import annotations

import subprocess
import sys
import tarfile
from pathlib import Path

WORK = Path("/content/mtbench")
VENV = Path("/content/cometenv")
PY = VENV / "bin" / "python"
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

RUNNER = """
import sys
sys.path.insert(0, "src")
from mtbench.comet_score import score_comet_paired
r = score_comet_paired(sys.argv[1], sys.argv[2], sys.argv[3], batch_size=64)
print("delta", round(r["delta_a_minus_b"]["point"], 4))
"""


def sh(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    if not PY.exists():
        sh([sys.executable, "-m", "pip", "install", "-q", "uv"])
        sh(["uv", "venv", "--python", "3.11", str(VENV)])
        sh(["uv", "pip", "install", "--python", str(PY), "-q", "torch", "unbabel-comet>=2.2.2",
            "setuptools<81", "pydantic>=2.9.0"])
    done = []
    for direction in ["tr-ka", "ka-tr"]:
        for a, b, name in PAIRS:
            pa = f"runs/{a}_{direction}_test_{TS}/predictions.jsonl"
            pb = f"runs/{b}_{direction}_test_{TS}/predictions.jsonl"
            if not ((WORK / pa).exists() and (WORK / pb).exists()):
                print("skip (missing preds):", name, direction, flush=True)
                continue
            out = f"runs/comet_{name}_{direction}_test_{TS}.json"
            r = subprocess.run([str(PY), "-c", RUNNER, pa, pb, out], cwd=str(WORK), capture_output=True, text=True)
            if r.returncode == 0:
                done.append(out)
                print("OK", out, r.stdout.strip().splitlines()[-1:], flush=True)
            else:
                print("FAILED", out, r.stderr[-2500:], flush=True)
    with tarfile.open(OUT_TAR, "w:gz") as tf:
        for out in done:
            tf.add(WORK / out, arcname=out)
    print("COMET COMPLETE:", len(done), "files", flush=True)


if __name__ == "__main__":
    main()
