"""Colab L4 (24GB) Part 1: NLLB-200-3.3B + MADLAD-400-3B-MT (both directions + subtitles) + COMET."""
from __future__ import annotations

import subprocess
import sys
import tarfile
from pathlib import Path

WORK = Path("/content/mtbench")
BUNDLE = Path("/content/mtbench_bundle.tar.gz")
TS = "20261211"
PAIR_CFG = "configs/pair_tr_ka.yaml"


def pack() -> None:
    out_tar = Path("/content/l4_part1_results.tar.gz")
    with tarfile.open(out_tar, "w:gz") as tf:
        for p in sorted((WORK / "runs").iterdir()):
            if "nllb3.3b" in p.name or "madlad3b" in p.name:
                tf.add(p, arcname=f"runs/{p.name}")
    print("PACKED", out_tar, f"{out_tar.stat().st_size / 1e6:.2f} MB", flush=True)


def sh(cmd: list[str], cwd: Path = WORK) -> None:
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> None:
    if not (WORK / "configs" / "pair_tr_ka.yaml").exists():
        WORK.mkdir(parents=True, exist_ok=True)
        with tarfile.open(BUNDLE, "r:gz") as tf:
            tf.extractall(WORK)
        print("Extracted bundle to", WORK, flush=True)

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
    else:
        print("Environment already ready in", WORK, flush=True)

    # 1. Scale-Up: facebook/nllb-200-3.3B (5.5x larger same-family checkpoint)
    for direction in ["tr-ka", "ka-tr"]:
        inp = f"data/processed/flores_test_{direction}.jsonl"
        for route in ["direct", "pivot"]:
            sh(
                [
                    "mtbench",
                    "translate",
                    "--frozen",
                    "--pair-config",
                    PAIR_CFG,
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
                    "16",
                    "--output-dir",
                    f"runs/nllb3.3b-{route}_{direction}_test_{TS}",
                ]
            )
        sh(
            [
                "mtbench",
                "score",
                "--pair-config",
                PAIR_CFG,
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

    # Check if NLLB-3.3B also suffers from the Pivot archaic-Georgian mojibake bug on subtitles!
    for route in ["direct", "pivot"]:
        sh(
            [
                "mtbench",
                "translate",
                "--frozen",
                "--pair-config",
                PAIR_CFG,
                "--input-jsonl",
                "data/manifests/subtitle_challenge_tr.jsonl",
                "--direction",
                "tr-ka",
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
                "16",
                "--output-dir",
                f"runs/subtitle_nllb3.3b-{route}_tr-ka_{TS}",
            ]
        )

    pack()

    # 2. T5 Target-Tag Architecture Check: google/madlad400-3b-mt
    for direction in ["tr-ka", "ka-tr"]:
        inp = f"data/processed/flores_test_{direction}.jsonl"
        for route in ["direct", "pivot"]:
            sh(
                [
                    "mtbench",
                    "translate",
                    "--frozen",
                    "--pair-config",
                    PAIR_CFG,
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
                    "16",
                    "--output-dir",
                    f"runs/madlad3b-{route}_{direction}_test_{TS}",
                ]
            )
        sh(
            [
                "mtbench",
                "score",
                "--pair-config",
                PAIR_CFG,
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

    for route in ["direct", "pivot"]:
        sh(
            [
                "mtbench",
                "translate",
                "--frozen",
                "--pair-config",
                PAIR_CFG,
                "--input-jsonl",
                "data/manifests/subtitle_challenge_tr.jsonl",
                "--direction",
                "tr-ka",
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
                "16",
                "--output-dir",
                f"runs/subtitle_madlad3b-{route}_tr-ka_{TS}",
            ]
        )

    out_tar = Path("/content/l4_part1_results.tar.gz")
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(WORK / "runs", arcname="runs")
    print("L4 PART 1 COMPLETE! Archive:", out_tar, f"{out_tar.stat().st_size / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        pack()
