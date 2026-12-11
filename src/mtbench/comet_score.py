from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mtbench.schemas import PredictionRecord, read_jsonl


def score_comet_paired(
    system_a_jsonl: str | Path,
    system_b_jsonl: str | Path,
    output_json: str | Path,
    model_name: str = "Unbabel/wmt22-comet-da",
    batch_size: int = 32,
    num_resamples: int = 10000,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Score two prediction files with Unbabel COMET + cluster-aware paired bootstrap 95% CIs."""
    import torch
    from comet import download_model, load_from_checkpoint

    preds_a = read_jsonl(system_a_jsonl, PredictionRecord)
    preds_b = read_jsonl(system_b_jsonl, PredictionRecord)
    b_map = {p.item_id: p for p in preds_b}
    aligned_a = [p for p in preds_a if p.item_id in b_map]
    aligned_b = [b_map[p.item_id] for p in aligned_a]

    ckpt = download_model(model_name)
    model = load_from_checkpoint(ckpt)
    gpus = 1 if torch.cuda.is_available() else 0

    data_a = [{"src": p.source, "mt": p.hypothesis, "ref": p.reference} for p in aligned_a]
    data_b = [{"src": p.source, "mt": p.hypothesis, "ref": p.reference} for p in aligned_b]

    out_a = model.predict(data_a, batch_size=batch_size, gpus=gpus)
    out_b = model.predict(data_b, batch_size=batch_size, gpus=gpus)

    seg_a = np.array(out_a.scores, dtype=np.float64)
    seg_b = np.array(out_b.scores, dtype=np.float64)

    clusters: dict[str, list[int]] = defaultdict(list)
    for idx, p in enumerate(aligned_a):
        clusters[p.cluster_id].append(idx)
    c_groups = list(clusters.values())
    n_clusters = len(c_groups)

    c_sum_a = np.array([seg_a[g].sum() for g in c_groups], dtype=np.float64)
    c_sum_b = np.array([seg_b[g].sum() for g in c_groups], dtype=np.float64)
    c_len = np.array([len(g) for g in c_groups], dtype=np.float64)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(num_resamples, n_clusters))
    tot_len = c_len[draws].sum(axis=1)
    boot_a = c_sum_a[draws].sum(axis=1) / tot_len
    boot_b = c_sum_b[draws].sum(axis=1) / tot_len
    deltas = boot_a - boot_b

    report = {
        "model": model_name,
        "n_items": len(aligned_a),
        "n_clusters": n_clusters,
        "system_a_id": aligned_a[0].system_id if aligned_a else "a",
        "system_b_id": aligned_b[0].system_id if aligned_b else "b",
        "system_a": {
            "point": float(seg_a.mean()),
            "ci_low": float(np.percentile(boot_a, 2.5)),
            "ci_high": float(np.percentile(boot_a, 97.5)),
        },
        "system_b": {
            "point": float(seg_b.mean()),
            "ci_low": float(np.percentile(boot_b, 2.5)),
            "ci_high": float(np.percentile(boot_b, 97.5)),
        },
        "delta_a_minus_b": {
            "point": float(seg_a.mean() - seg_b.mean()),
            "ci_low": float(np.percentile(deltas, 2.5)),
            "ci_high": float(np.percentile(deltas, 97.5)),
            "p_a_gt_b": float(np.mean(deltas > 0.0)),
        },
    }
    out = Path(output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
