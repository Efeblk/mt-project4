"""Remote Colab A100 Phase A: FARABI LoRA (NLLB-600M) + NLLB-3.3B + MADLAD-400-3B-MT."""
from __future__ import annotations

import os
import subprocess
import sys
import tarfile
from pathlib import Path

WORK = Path("/content/mtbench")
BUNDLE = Path("/content/mtbench_bundle.tar.gz")
TS = "20261211"


def sh(cmd: list[str], cwd: Path = WORK) -> None:
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    with tarfile.open(BUNDLE, "r:gz") as tf:
        tf.extractall(WORK)
    print("Extracted bundle to", WORK, flush=True)

    # Install lightweight deps + editable mtbench (Colab already has CUDA torch preinstalled!)
    sh(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "sacrebleu>=2.4.3",
            "sentencepiece>=0.2.0",
            "peft>=0.13.0",
            "accelerate>=1.0.0",
            "datasets>=3.0.0",
            "protobuf>=4.25.0",
            "pydantic>=2.9.0",
            "pyyaml>=6.0.2",
            "regex>=2024.9.11",
            "httpx>=0.27.0",
            "scikit-learn>=1.5.0",
            "pytest>=8.3.0",
        ]
    )
    sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."])
    sh([sys.executable, "-m", "pytest", "-q"])

    pair_cfg = "configs/pair_tr_ka.yaml"

    # 1. Bonus #2: FARABI-style bidirectional LoRA on frozen facebook/nllb-200-distilled-600M
    lora_dir = "checkpoints/nllb600m_farabi_lora_tr_ka"
    sh(
        [
            "mtbench",
            "train-lora",
            "--pair-config",
            pair_cfg,
            "--train-jsonl",
            "data/processed/adapter/adapter_train.jsonl",
            "--dev-jsonl",
            "data/processed/adapter/adapter_dev.jsonl",
            "--output-dir",
            lora_dir,
            "--model-id",
            "facebook/nllb-200-distilled-600M",
            "--backbone-kind",
            "nllb",
            "--lora-r",
            "16",
            "--epochs",
            "2.0",
            "--learning-rate",
            "2e-4",
            "--batch-size",
            "32",
            "--grad-accum-steps",
            "1",
        ]
    )

    for direction in ["tr-ka", "ka-tr"]:
        inp = f"data/processed/flores_test_{direction}.jsonl"
        sh(
            [
                "mtbench",
                "translate",
                "--frozen",
                "--pair-config",
                pair_cfg,
                "--input-jsonl",
                inp,
                "--direction",
                direction,
                "--route",
                "adapted_direct",
                "--system-id",
                "nllb600m-farabi-lora",
                "--model-id",
                "facebook/nllb-200-distilled-600M",
                "--backbone-kind",
                "nllb",
                "--adapter-path",
                f"{lora_dir}/best_adapter",
                "--num-beams",
                "4",
                "--batch-size",
                "64",
                "--output-dir",
                f"runs/nllb600m-farabi-lora_{direction}_test_{TS}",
            ]
        )

    # Also run FARABI LoRA on the 16 subtitle challenge scenes
    sh(
        [
            "mtbench",
            "translate",
            "--frozen",
            "--pair-config",
            pair_cfg,
            "--input-jsonl",
            "data/manifests/subtitle_challenge_tr.jsonl",
            "--direction",
            "tr-ka",
            "--route",
            "adapted_direct",
            "--system-id",
            "nllb600m-farabi-lora",
            "--model-id",
            "facebook/nllb-200-distilled-600M",
            "--backbone-kind",
            "nllb",
            "--adapter-path",
            f"{lora_dir}/best_adapter",
            "--num-beams",
            "4",
            "--batch-size",
            "16",
            "--output-dir",
            f"runs/subtitle_nllb600m-farabi-lora_tr-ka_{TS}",
        ]
    )

    # Copy train_manifest.json into runs/ so it is preserved cleanly
    manifest_src = WORK / lora_dir / "train_manifest.json"
    if manifest_src.exists():
        (WORK / "runs" / f"nllb600m-farabi-lora_train_manifest_{TS}.json").write_text(
            manifest_src.read_text(encoding="utf-8"), encoding="utf-8"
        )

    # 2. Scale-Up Comparison: facebook/nllb-200-3.3B (5.5x larger same-family checkpoint)
    for direction in ["tr-ka", "ka-tr"]:
        inp = f"data/processed/flores_test_{direction}.jsonl"
        for route in ["direct", "pivot"]:
            sh(
                [
                    "mtbench",
                    "translate",
                    "--frozen",
                    "--pair-config",
                    pair_cfg,
                    "--input-jsonl",
                    inp,
                    "--direction",
                    direction,
                    "--route",
                    route,
                    "--system-id",
                    f"nllb3.3b-{route}",
                    "--model-id",
                    "facebook/nllb-200-3.3B",
                    "--backbone-kind",
                    "nllb",
                    "--num-beams",
                    "4",
                    "--batch-size",
                    "32",
                    "--output-dir",
                    f"runs/nllb3.3b-{route}_{direction}_test_{TS}",
                ]
            )
        sh(
            [
                "mtbench",
                "score",
                "--pair-config",
                pair_cfg,
                "--direction",
                direction,
                "--system-a",
                f"runs/nllb3.3b-direct_{direction}_test_{TS}/predictions.jsonl",
                "--system-b",
                f"runs/nllb3.3b-pivot_{direction}_test_{TS}/predictions.jsonl",
                "--output-json",
                f"runs/score_nllb3.3b_direct_vs_pivot_{direction}_test_{TS}.json",
                "--num-resamples",
                "10000",
            ]
        )

    # 3. T5 Target-Tag Architecture Check: google/madlad400-3b-mt
    for direction in ["tr-ka", "ka-tr"]:
        inp = f"data/processed/flores_test_{direction}.jsonl"
        for route in ["direct", "pivot"]:
            sh(
                [
                    "mtbench",
                    "translate",
                    "--frozen",
                    "--pair-config",
                    pair_cfg,
                    "--input-jsonl",
                    inp,
                    "--direction",
                    direction,
                    "--route",
                    route,
                    "--system-id",
                    f"madlad3b-{route}",
                    "--model-id",
                    "google/madlad400-3b-mt",
                    "--backbone-kind",
                    "madlad",
                    "--num-beams",
                    "4",
                    "--batch-size",
                    "32",
                    "--output-dir",
                    f"runs/madlad3b-{route}_{direction}_test_{TS}",
                ]
            )
        sh(
            [
                "mtbench",
                "score",
                "--pair-config",
                pair_cfg,
                "--direction",
                direction,
                "--system-a",
                f"runs/madlad3b-direct_{direction}_test_{TS}/predictions.jsonl",
                "--system-b",
                f"runs/madlad3b-pivot_{direction}_test_{TS}/predictions.jsonl",
                "--output-json",
                f"runs/score_madlad3b_direct_vs_pivot_{direction}_test_{TS}.json",
                "--num-resamples",
                "10000",
            ]
        )

    # Pack all runs for fast local download
    out_tar = Path("/content/phase_a_results.tar.gz")
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(WORK / "runs", arcname="runs")
    print("PHASE A COMPLETE! Archive:", out_tar, f"{out_tar.stat().st_size / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
