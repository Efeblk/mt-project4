"""Remote Colab A100 Phase B: COMET + 3-Vendor A100 vLLM Judge Council (Qwen3-14B, Mistral-Small-24B, Gemma-3-27B) + Bonus #5 Facts-as-a-Graph."""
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
        "4096",
        "--gpu-memory-utilization",
        "0.90",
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
    # Extract baseline NLLB-600M predictions uploaded from local RTX 4070 SUPER
    local_runs_tar = Path("/content/local_nllb600m_runs.tar.gz")
    if local_runs_tar.exists():
        with tarfile.open(local_runs_tar, "r:gz") as tf:
            tf.extractall(WORK)
        print("Extracted local NLLB-600M baseline runs into", WORK, flush=True)

    # Refresh updated judge_council.yaml if uploaded
    updated_jcfg = Path("/content/judge_council.yaml")
    if updated_jcfg.exists():
        (WORK / JUDGE_CFG).write_text(updated_jcfg.read_text(encoding="utf-8"), encoding="utf-8")

    # 1. Install unbabel-comet + run COMET on all systems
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

    # 2. Install vLLM and run 3-Vendor Open-Weight Judge Council + Bonus #5 Facts-as-a-Graph
    sh([sys.executable, "-m", "pip", "install", "-q", "vllm"])
    os.environ["VLLM_BASE_URL"] = "http://127.0.0.1:8000/v1"
    os.environ["VLLM_API_KEY"] = "EMPTY"

    # Judge 1: Alibaba Qwen/Qwen3-14B + Bonus #5 Facts-as-a-Graph
    proc = start_vllm("Qwen/Qwen3-14B")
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
        # Bonus #5: Facts-as-a-Graph vs Plain LLM ablation on 50 FLORES test items (both directions) + 16 subtitle scenes
        for direction in ["tr-ka", "ka-tr"]:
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
                    "Qwen/Qwen3-14B",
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
                "Qwen/Qwen3-14B",
                "--limit",
                "16",
                "--output-dir",
                f"runs/facts_graph_subtitle_tr-ka_{TS}",
            ]
        )
    finally:
        stop_vllm(proc)

    # Judge 2: Mistral-Small-3.2-24B-Instruct-2506
    proc = start_vllm("mistralai/Mistral-Small-3.2-24B-Instruct-2506", extra_args=["--tokenizer_mode", "mistral"])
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

    # Judge 3: Google Gemma-3-27B-IT (ungated mirror, 3rd distinct vendor!)
    proc = start_vllm("unsloth/gemma-3-27b-it")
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
                    "gemma3-27b",
                ]
            )
    finally:
        stop_vllm(proc)

    # Pack Phase B results
    out_tar = Path("/content/phase_b_results.tar.gz")
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(WORK / "runs", arcname="runs")
    print("PHASE B COMPLETE! Archive:", out_tar, f"{out_tar.stat().st_size / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
