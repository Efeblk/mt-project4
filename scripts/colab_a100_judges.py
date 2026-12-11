"""Colab A100: 3-vendor open-weight 3-round Judge Council + Bonus #5 Facts-as-a-Graph.

Robust rerun of colab_l4_part2_judges.py (2026-12-11): each judge is isolated
(try/except), and results are packed to /content/judges_results.tar.gz after every
judge so a lost VM never loses finished work. COMET runs locally instead (fits on 12 GB).

Usage (from repo root):
  colab upload -s p4judge <bundle.tar.gz> /content/mtbench_bundle.tar.gz
  colab exec --timeout 0 -s p4judge -f scripts/colab_a100_judges.py
  colab download -s p4judge /content/judges_results.tar.gz <local>
"""
from __future__ import annotations

import os
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

WORK = Path("/content/mtbench")
BUNDLE = Path("/content/mtbench_bundle.tar.gz")
OUT_TAR = Path("/content/judges_results.tar.gz")
TS = "20261211"
PAIR_CFG = "configs/pair_tr_ka.yaml"
JUDGE_CFG = "configs/judge_council_runtime.yaml"  # copy of judge_council.yaml with all judges enabled
DIRECTIONS = ["tr-ka", "ka-tr"]

# One slot per vendor; each slot lists (judge_id, HF model id, extra vLLM args) candidates tried in order
# until one serves (vLLM 0.35 dropped bitsandbytes, so 4-bit checkpoints are compressed-tensors w4a16).
# The model actually served is written into the runtime judge config, so every record names it.
QWEN_BIG = [("qwen3-32b", "Qwen/Qwen3-32B-AWQ", ["--quantization", "awq_marlin"])]
QWEN_SMALL = [("qwen3-14b", "Qwen/Qwen3-14B-FP8", [])]  # fits a 24 GB L4
SLOTS = [  # (vendor, candidates, run facts-as-graph with it?)
    ("alibaba", QWEN_BIG, True),
    ("google", [("gemma3-27b", "RedHatAI/gemma-3-27b-it-quantized.w4a16", []),
                ("gemma3-12b", "unsloth/gemma-3-12b-it", [])], False),
    ("third-vendor", [("mistral-small-24b", "RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-quantized.w4a16", []),
                      ("phi4", "microsoft/phi-4", [])], False),
]

STATUS: dict[str, str] = {}


def sh(cmd: list[str], cwd: Path = WORK) -> None:
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def pack() -> None:
    (WORK / "runs" / f"_colab_judge_status_{TS}.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in STATUS.items()) + "\n", encoding="utf-8"
    )
    with tarfile.open(OUT_TAR, "w:gz") as tf:
        for p in sorted((WORK / "runs").iterdir()):
            if p.name.startswith(("judge_council_", "facts_graph_", "score_facts_graph_", "_colab_judge_status")):
                tf.add(p, arcname=f"runs/{p.name}")
    print(f"PACKED {OUT_TAR} ({OUT_TAR.stat().st_size / 1e6:.2f} MB) status={STATUS}", flush=True)


def start_vllm(model_id: str, extra_args: list[str]) -> subprocess.Popen:
    import httpx

    log = open(f"/content/vllm_{model_id.replace('/', '_')}.log", "w")
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_id, "--port", "8000", "--max-model-len", "4096",
        "--gpu-memory-utilization", "0.90", *extra_args,
    ]
    print(f"\n>>> STARTING vLLM: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    for attempt in range(240):
        if proc.poll() is not None:
            tail = Path(log.name).read_text(errors="replace")[-3000:]
            raise RuntimeError(f"vLLM exited early for {model_id} (rc={proc.returncode}):\n{tail}")
        try:
            if httpx.get("http://127.0.0.1:8000/v1/models", timeout=2.0,
                         headers={"Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', 'EMPTY')}"}).status_code == 200:
                print(f"vLLM READY for {model_id} after ~{attempt * 5}s", flush=True)
                return proc
        except Exception:
            pass
        if attempt % 12 == 0:
            print(f"  ...waiting for vLLM ({attempt * 5}s)", flush=True)
        time.sleep(5)
    proc.terminate()
    raise TimeoutError(f"Timed out waiting for vLLM to serve {model_id}")


def stop_vllm(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    time.sleep(10)


def run_judge(judge_id: str, model_id: str) -> None:
    for direction in DIRECTIONS:
        sh([
            "mtbench", "judge", "--pair-config", PAIR_CFG, "--judge-config", JUDGE_CFG,
            "--direction", direction,
            "--direct-preds", f"runs/nllb600m-direct_{direction}_test_{TS}/predictions.jsonl",
            "--pivot-preds", f"runs/nllb600m-pivot_{direction}_test_{TS}/predictions.jsonl",
            "--sample-ids", "data/manifests/tr_ka_judge_test_ids.json",
            "--output-dir", f"runs/judge_council_{direction}_test_{TS}",
            "--only-judge", judge_id,
        ])
        pack()


def run_facts_graph(model_id: str) -> None:
    for direction in DIRECTIONS:
        sh([
            "mtbench", "graph-translate", "--pair-config", PAIR_CFG,
            "--input-jsonl", f"data/processed/flores_test_{direction}.jsonl",
            "--direction", direction, "--backend", "openai_compat", "--model-name", model_id,
            "--limit", "50", "--output-dir", f"runs/facts_graph_{direction}_test_{TS}",
        ])
        sh([
            "mtbench", "score", "--pair-config", PAIR_CFG, "--direction", direction,
            "--system-a", f"runs/facts_graph_{direction}_test_{TS}/predictions_graph.jsonl",
            "--system-b", f"runs/facts_graph_{direction}_test_{TS}/predictions_plain.jsonl",
            "--output-json", f"runs/score_facts_graph_vs_plain_{direction}_test_{TS}.json",
            "--num-resamples", "10000",
        ])
    sh([
        "mtbench", "graph-translate", "--pair-config", PAIR_CFG,
        "--input-jsonl", "data/manifests/subtitle_challenge_tr.jsonl",
        "--direction", "tr-ka", "--backend", "openai_compat", "--model-name", model_id,
        "--limit", "16", "--output-dir", f"runs/facts_graph_subtitle_tr-ka_{TS}",
    ])


def write_runtime_config(judge_id: str, model_id: str) -> None:
    import yaml

    cfg = yaml.safe_load((WORK / "configs" / "judge_council.yaml").read_text(encoding="utf-8"))
    by_id = {j["id"]: j for j in cfg["judges"]}
    for j in cfg["judges"]:
        j["enabled"] = True
    if judge_id not in by_id:
        cfg["judges"].append({"id": judge_id, "family": judge_id, "backend": "openai_compat", "model": model_id,
                              "temperature": 0.0, "enabled": True, "role": "core_council"})
    else:
        by_id[judge_id]["model"] = model_id
    (WORK / JUDGE_CFG).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def gpu_mem_gb() -> float:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip().splitlines()[0]) / 1024


def main() -> None:
    if not (WORK / "configs" / "pair_tr_ka.yaml").exists():
        WORK.mkdir(parents=True, exist_ok=True)
        with tarfile.open(BUNDLE, "r:gz") as tf:
            tf.extractall(WORK)
        sh([sys.executable, "-m", "pip", "install", "-q", "sacrebleu>=2.4.3", "pydantic>=2.9.0",
            "pyyaml>=6.0.2", "regex>=2024.9.11", "httpx>=0.27.0", "scikit-learn>=1.5.0"])
        sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."])
    try:
        import vllm  # noqa: F401
    except ImportError:
        sh([sys.executable, "-m", "pip", "install", "-q", "vllm", "bitsandbytes>=0.45.0"])
    sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])

    if gpu_mem_gb() < 40:
        SLOTS[0] = ("alibaba", QWEN_SMALL, True)
    print("Judge slots this run:", [(v, [c[0] for c in cands]) for v, cands, _ in SLOTS], flush=True)

    os.environ["VLLM_BASE_URL"] = "http://127.0.0.1:8000/v1"
    os.environ["VLLM_API_KEY"] = "EMPTY"
    os.environ.update(USE_TF="0", TRANSFORMERS_NO_TF="1", USE_TORCH="1")  # protobuf/TF clash on Colab
    os.environ["MTBENCH_JUDGE_CONCURRENCY"] = "32"  # rounds are stateless requests; vLLM batches them

    for vendor, candidates, with_graph in SLOTS:
        for judge_id, model_id, extra in candidates:
            STATUS[judge_id] = f"running ({model_id})"
            proc = None
            try:
                proc = start_vllm(model_id, extra)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                STATUS[judge_id] = f"FAILED to serve {model_id}: {exc!r}"[:500]
                if proc is not None:
                    stop_vllm(proc)
                pack()
                continue  # try the slot's next candidate
            try:
                write_runtime_config(judge_id, model_id)
                run_judge(judge_id, model_id)
                STATUS[judge_id] = f"ok ({model_id})"
                if with_graph:
                    try:
                        run_facts_graph(model_id)
                        STATUS["facts_graph"] = f"ok ({model_id})"
                    except Exception as exc:  # noqa: BLE001
                        traceback.print_exc()
                        STATUS["facts_graph"] = f"FAILED: {exc!r}"[:500]
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                STATUS[judge_id] = f"FAILED judging with {model_id}: {exc!r}"[:500]
            finally:
                stop_vllm(proc)
                pack()
            break  # this vendor slot is done

    print("A100 JUDGES COMPLETE:", STATUS, flush=True)


if __name__ == "__main__":
    main()
