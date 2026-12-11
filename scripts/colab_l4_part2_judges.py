"""Colab L4 (24GB) Part 2: COMET + 3-Vendor Open-Weight 3-Round Judge Council (Qwen3-14B-FP8, Mistral-Small-3.2-24B-4bit, Gemma-3-12B-4bit) + Bonus #5 Facts-as-a-Graph."""
from __future__ import annotations

import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import httpx

WORK = Path("/content/mtbench")
TS = "20261211"
PAIR_CFG = "configs/pair_tr_ka.yaml"
JUDGE_CFG = "configs/judge_council.yaml"


def sh(cmd: list[str], cwd: Path = WORK) -> None:
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def start_vllm(model_id: str, extra_args: list[str] | None = None) -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_id,
        "--port",
        "8000",
        "--max-model-len",
        "3072",
        "--gpu-memory-utilization",
        "0.88",
        "--enforce-eager",
    ]
    if extra_args:
        cmd.extend(extra_args)
    print(f"\n>>> STARTING vLLM: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for attempt in range(180):
        if proc.poll() is not None:
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise RuntimeError(f"vLLM exited early for {model_id} (rc={proc.returncode}): {err[-2000:]}")
        try:
            if httpx.get("http://127.0.0.1:8000/v1/models", timeout=2.0).status_code == 200:
                print(f"vLLM READY for {model_id} after {attempt * 5}s", flush=True)
                return proc
        except Exception:
            pass
        time.sleep(5)
    proc.terminate()
    raise TimeoutError(f"Timed out waiting for vLLM to serve {model_id}")


def stop_vllm(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    time.sleep(5)


def main() -> None:
    # Extract FARABI LoRA predictions if uploaded from local RTX 4070 SUPER
    farabi_tar = Path("/content/farabi_runs.tar.gz")
    if farabi_tar.exists():
        with tarfile.open(farabi_tar, "r:gz") as tf:
            tf.extractall(WORK)
        print("Extracted FARABI LoRA predictions into", WORK, flush=True)

    # 1. Install vLLM + bitsandbytes and run 3-Vendor Open-Weight Judge Council + Bonus #5 Facts-as-a-Graph
    sh([sys.executable, "-m", "pip", "install", "-q", "vllm", "bitsandbytes>=0.45.0"])
    os.environ["VLLM_BASE_URL"] = "http://127.0.0.1:8000/v1"
    os.environ["VLLM_API_KEY"] = "EMPTY"

    # Vendor 1: Alibaba Qwen/Qwen3-14B-FP8 (native FP8 on Ada L4!) + Bonus #5 Facts-as-a-Graph
    proc = start_vllm("Qwen/Qwen3-14B-FP8")
    try:
        for direction in ["tr-ka", "ka-tr"]:
            sh(
                [
                    "mtbench",
                    "judge",
                    "--pair-config",
                    PAIR_CFG,
                    "--judge-config",
                    JUDGE_CFG,
                    "--direction",
                    direction,
                    "--direct-preds",
                    f"runs/nllb600m-direct_{direction}_test_{TS}/predictions.jsonl",
                    "--pivot-preds",
                    f"runs/nllb600m-pivot_{direction}_test_{TS}/predictions.jsonl",
                    "--sample-ids",
                    "data/manifests/tr_ka_judge_test_ids.json",
                    "--output-dir",
                    f"runs/judge_council_{direction}_test_{TS}",
                    "--only-judge",
                    "qwen3-14b",
                ]
            )
            # Bonus #5: Facts-as-a-Graph vs Plain LLM ablation on 50 FLORES test items
            sh(
                [
                    "mtbench",
                    "graph-translate",
                    "--pair-config",
                    PAIR_CFG,
                    "--input-jsonl",
                    f"data/processed/flores_test_{direction}.jsonl",
                    "--direction",
                    direction,
                    "--backend",
                    "openai_compat",
                    "--model-name",
                    "Qwen/Qwen3-14B-FP8",
                    "--limit",
                    "50",
                    "--output-dir",
                    f"runs/facts_graph_{direction}_test_{TS}",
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
                    f"runs/facts_graph_{direction}_test_{TS}/predictions_graph.jsonl",
                    "--system-b",
                    f"runs/facts_graph_{direction}_test_{TS}/predictions_plain.jsonl",
                    "--output-json",
                    f"runs/score_facts_graph_vs_plain_{direction}_test_{TS}.json",
                    "--num-resamples",
                    "10000",
                ]
            )
        # Also run Facts-as-a-Graph on the 16 authored subtitle/challenge scenes!
        sh(
            [
                "mtbench",
                "graph-translate",
                "--pair-config",
                PAIR_CFG,
                "--input-jsonl",
                "data/manifests/subtitle_challenge_tr.jsonl",
                "--direction",
                "tr-ka",
                "--backend",
                "openai_compat",
                "--model-name",
                "Qwen/Qwen3-14B-FP8",
                "--limit",
                "16",
                "--output-dir",
                f"runs/facts_graph_subtitle_tr-ka_{TS}",
            ]
        )
    finally:
        stop_vllm(proc)

    # Vendor 2: Mistral-Small-3.2-24B-Instruct-2506 (4-bit bnb)
    proc = start_vllm(
        "unsloth/Mistral-Small-3.2-24B-Instruct-2506-bnb-4bit",
        extra_args=["--quantization", "bitsandbytes", "--load-format", "bitsandbytes"],
    )
    try:
        for direction in ["tr-ka", "ka-tr"]:
            sh(
                [
                    "mtbench",
                    "judge",
                    "--pair-config",
                    PAIR_CFG,
                    "--judge-config",
                    JUDGE_CFG,
                    "--direction",
                    direction,
                    "--direct-preds",
                    f"runs/nllb600m-direct_{direction}_test_{TS}/predictions.jsonl",
                    "--pivot-preds",
                    f"runs/nllb600m-pivot_{direction}_test_{TS}/predictions.jsonl",
                    "--sample-ids",
                    "data/manifests/tr_ka_judge_test_ids.json",
                    "--output-dir",
                    f"runs/judge_council_{direction}_test_{TS}",
                    "--only-judge",
                    "mistral-small-24b",
                ]
            )
    finally:
        stop_vllm(proc)

    # Vendor 3: Google Gemma-3-12B-IT (4-bit bnb)
    proc = start_vllm(
        "unsloth/gemma-3-12b-it-bnb-4bit",
        extra_args=["--quantization", "bitsandbytes", "--load-format", "bitsandbytes"],
    )
    try:
        for direction in ["tr-ka", "ka-tr"]:
            sh(
                [
                    "mtbench",
                    "judge",
                    "--pair-config",
                    PAIR_CFG,
                    "--judge-config",
                    JUDGE_CFG,
                    "--direction",
                    direction,
                    "--direct-preds",
                    f"runs/nllb600m-direct_{direction}_test_{TS}/predictions.jsonl",
                    "--pivot-preds",
                    f"runs/nllb600m-pivot_{direction}_test_{TS}/predictions.jsonl",
                    "--sample-ids",
                    "data/manifests/tr_ka_judge_test_ids.json",
                    "--output-dir",
                    f"runs/judge_council_{direction}_test_{TS}",
                    "--only-judge",
                    "gemma3-12b",
                ]
            )
    finally:
        stop_vllm(proc)

    # Pack Judge Council + Facts-as-a-Graph results FIRST before installing comet (safe against numpy downgrade)
    out_tar = Path("/content/l4_part2_judges.tar.gz")
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(WORK / "runs", arcname="runs")
    print("L4 PART 2 JUDGES SAVED:", out_tar, f"{out_tar.stat().st_size / 1e6:.2f} MB", flush=True)

    # 2. Neural MT Metric: Unbabel/wmt22-comet-da across all systems (installed last)
    sh([sys.executable, "-m", "pip", "install", "-q", "unbabel-comet>=2.2.2"])
    for direction in ["tr-ka", "ka-tr"]:
        pairs = [
            (
                f"runs/nllb600m-direct_{direction}_test_{TS}/predictions.jsonl",
                f"runs/nllb600m-pivot_{direction}_test_{TS}/predictions.jsonl",
                f"runs/comet_nllb600m_direct_vs_pivot_{direction}_test_{TS}.json",
            ),
            (
                f"runs/nllb600m-farabi-lora_{direction}_test_{TS}/predictions.jsonl",
                f"runs/nllb600m-direct_{direction}_test_{TS}/predictions.jsonl",
                f"runs/comet_nllb600m_farabi_vs_direct_{direction}_test_{TS}.json",
            ),
            (
                f"runs/nllb3.3b-direct_{direction}_test_{TS}/predictions.jsonl",
                f"runs/nllb3.3b-pivot_{direction}_test_{TS}/predictions.jsonl",
                f"runs/comet_nllb3.3b_direct_vs_pivot_{direction}_test_{TS}.json",
            ),
            (
                f"runs/madlad3b-direct_{direction}_test_{TS}/predictions.jsonl",
                f"runs/madlad3b-pivot_{direction}_test_{TS}/predictions.jsonl",
                f"runs/comet_madlad3b_direct_vs_pivot_{direction}_test_{TS}.json",
            ),
        ]
        for sys_a, sys_b, out_json in pairs:
            if (WORK / sys_a).exists() and (WORK / sys_b).exists():
                sh(
                    [
                        "mtbench",
                        "comet",
                        "--system-a",
                        sys_a,
                        "--system-b",
                        sys_b,
                        "--output-json",
                        out_json,
                        "--batch-size",
                        "64",
                    ]
                )

    out_tar2 = Path("/content/l4_part2_all.tar.gz")
    with tarfile.open(out_tar2, "w:gz") as tf:
        tf.add(WORK / "runs", arcname="runs")
    print("L4 PART 2 ALL COMPLETE:", out_tar2, f"{out_tar2.stat().st_size / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
