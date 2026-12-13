"""Local COMET (Unbabel/wmt22-comet-da) for the systems added on 2026-12-12/13.

unbabel-comet pins old numpy/torchmetrics, so it lives in its own venv (.venv-comet, Python 3.11):
  uv venv --python 3.11 .venv-comet
  uv pip install --python .venv-comet/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python .venv-comet/Scripts/python.exe "unbabel-comet>=2.2.2" "setuptools<81" "pydantic>=2.9.0"
Run with the main venv:  python scripts/comet_local.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

R = Path("runs")
PY = Path(".venv-comet/Scripts/python.exe")
PAIRS = [
    ("nllb3.3b-farabi-lora", "nllb3.3b-direct", "nllb3.3b_farabi_vs_direct"),
    ("nllb3.3b-farabi-lora", "nllb3.3b-pivot", "nllb3.3b_farabi_vs_pivot"),
    ("nllb600m-pivot-noarchaic", "nllb600m-pivot-rerun", "nllb600m_pivot_noarchaic_vs_rerun"),
    ("nllb3.3b-pivot-noarchaic", "nllb3.3b-pivot-rerun", "nllb3.3b_pivot_noarchaic_vs_rerun"),
    ("nllb600m-fullft-direct", "nllb600m-direct", "nllb600m_fullft_vs_direct"),
    ("nllb600m-fullft-direct", "nllb600m-farabi-lora", "nllb600m_fullft_vs_lora"),
    ("nllb600m-fullft-direct", "nllb600m-pivot", "nllb600m_fullft_vs_pivot"),
]
PAIRS += [("nllb600m-farabi-lora-scriptfilter", "nllb600m-farabi-lora", "nllb600m_lora_scriptfilter_vs_lora"),
          ("nllb600m-farabi-lora-scriptfilter", "nllb600m-direct", "nllb600m_lora_scriptfilter_vs_direct")]
PAIRS.append(("nllb3.3b-pivot-control","nllb3.3b-pivot", "nllb3.3b_pivot_control_vs_pivot"))
for m in ("nllb600m", "nllb3.3b"):
    base = f"{m}-pivot-control" if m == "nllb3.3b" else f"{m}-pivot"  # 3.3B ablations: same-GPU control
    for v in ("pivot-rus", "pivot-aze", "oracle-pivot"):
        PAIRS.append((f"{m}-{v}", base, f"{m}_{v.replace('-', '_')}_vs_pivot"))

RUNNER = """
import sys
sys.path.insert(0, "src")
from mtbench.comet_score import score_comet_paired
r = score_comet_paired(sys.argv[1], sys.argv[2], sys.argv[3], batch_size=32)
print("delta", round(r["delta_a_minus_b"]["point"], 4))
"""


def pred(system: str, d: str) -> Path | None:
    for date in ("20261213", "20261211"):
        p = R / f"{system}_{d}_test_{date}" / "predictions.jsonl"
        if p.exists():
            return p
    return None


def main() -> None:
    for d in ("tr-ka", "ka-tr"):
        for a, b, name in PAIRS:
            pa, pb = pred(a, d), pred(b, d)
            out = R / f"comet_{name}_{d}_test_20261213.json"
            if not (pa and pb) or out.exists() or (R / f"comet_{name}_{d}_test_20261211.json").exists():
                continue
            r = subprocess.run([str(PY), "-c", RUNNER, str(pa), str(pb), str(out)], capture_output=True, text=True, encoding="utf-8", errors="replace")
            print(("OK " if r.returncode == 0 else "FAILED ") + out.name,
                  (r.stdout.strip().splitlines() or [""])[-1] if r.returncode == 0 else r.stderr[-1500:], flush=True)


if __name__ == "__main__":
    main()
