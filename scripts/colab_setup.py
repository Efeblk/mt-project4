"""Colab: extract /content/mtbench_bundle.tar.gz into /content/mtbench and install mtbench (no vLLM)."""
import subprocess
import sys
import tarfile
from pathlib import Path

WORK = Path("/content/mtbench")
if not (WORK / "configs" / "pair_tr_ka.yaml").exists():
    WORK.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/content/mtbench_bundle.tar.gz", "r:gz") as tf:
        tf.extractall(WORK, filter="data")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sacrebleu>=2.4.3", "sentencepiece>=0.2.0",
                "pydantic>=2.9.0", "pyyaml>=6.0.2", "regex>=2024.9.11", "httpx>=0.27.0",
                "scikit-learn>=1.5.0"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], cwd=str(WORK), check=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)
print("SETUP OK", sorted(p.name for p in (WORK / "runs").iterdir() if p.is_dir())[:40], flush=True)
