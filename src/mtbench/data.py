from __future__ import annotations

import hashlib
import io
import json
import re
import tarfile
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import httpx
import numpy as np

from mtbench.config import PairConfig
from mtbench.schemas import ParallelItem, write_jsonl


def normalize_for_dedup(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text).casefold()
    norm = re.sub(r"[^\w\s]", " ", norm)
    norm = " ".join(norm.split())
    return norm


def text_fingerprint(text: str) -> str:
    return hashlib.sha256(normalize_for_dedup(text).encode("utf-8")).hexdigest()[:16]


def load_flores_from_huggingface(
    pair: PairConfig,
    split: str,
    hf_token: str | None = None,
) -> list[dict[str, Any]]:
    """Load aligned FLORES+ / FLORES-200 rows for lang_a, lang_b, and pivot English."""
    from datasets import load_dataset

    codes = [pair.lang_a.flores_code, pair.lang_b.flores_code, pair.pivot_lang.flores_code]
    errors: list[str] = []

    # 1. Try openlanguagedata/flores_plus (parquet, auto-gated if token provided)
    try:
        lang_tables: dict[str, dict[int, dict[str, Any]]] = {}
        for code in codes:
            ds = load_dataset(pair.benchmark.hf_dataset, code, split=split, token=hf_token)
            lang_tables[code] = {int(row["id"]): dict(row) for row in ds}
        common_ids = sorted(set.intersection(*(set(t.keys()) for t in lang_tables.values())))
        rows: list[dict[str, Any]] = []
        for idx in common_ids:
            ra = lang_tables[pair.lang_a.flores_code][idx]
            rb = lang_tables[pair.lang_b.flores_code][idx]
            re_row = lang_tables[pair.pivot_lang.flores_code][idx]
            cluster = str(ra.get("url") or ra.get("topic") or f"flores_{split}_{idx}")
            rows.append(
                {
                    "id": idx,
                    "cluster_id": cluster,
                    "domain": str(ra.get("domain") or "flores_web"),
                    "topic": str(ra.get("topic") or ""),
                    "url": str(ra.get("url") or ""),
                    "text_a": str(ra["text"]).strip(),
                    "text_b": str(rb["text"]).strip(),
                    "text_en": str(re_row["text"]).strip(),
                }
            )
        return rows
    except Exception as exc:
        errors.append(f"{pair.benchmark.hf_dataset}: {exc}")

    # 2. Try ungated fallback (e.g., facebook/flores or Muennighoff/flores200)
    if pair.benchmark.fallback_hf_dataset:
        try:
            lang_tables = {}
            for code in codes:
                ds = load_dataset(
                    pair.benchmark.fallback_hf_dataset,
                    code,
                    split=split,
                    trust_remote_code=True,
                )
                lang_tables[code] = {int(row.get("id", i)): dict(row) for i, row in enumerate(ds)}
            common_ids = sorted(set.intersection(*(set(t.keys()) for t in lang_tables.values())))
            rows = []
            for idx in common_ids:
                ra = lang_tables[pair.lang_a.flores_code][idx]
                rb = lang_tables[pair.lang_b.flores_code][idx]
                re_row = lang_tables[pair.pivot_lang.flores_code][idx]
                cluster = str(ra.get("URL") or ra.get("url") or ra.get("topic") or f"flores_{split}_{idx}")
                rows.append(
                    {
                        "id": idx,
                        "cluster_id": cluster,
                        "domain": str(ra.get("domain") or "flores_web"),
                        "topic": str(ra.get("topic") or ""),
                        "url": str(ra.get("URL") or ra.get("url") or ""),
                        "text_a": str(ra.get("sentence") or ra["text"]).strip(),
                        "text_b": str(rb.get("sentence") or rb["text"]).strip(),
                        "text_en": str(re_row.get("sentence") or re_row["text"]).strip(),
                    }
                )
            return rows
        except Exception as exc:
            errors.append(f"{pair.benchmark.fallback_hf_dataset}: {exc}")

    raise RuntimeError(
        "Failed to load FLORES benchmark. Accept openlanguagedata/flores_plus on Hugging Face "
        "and set HF_TOKEN, or pass a local FLORES directory. Errors: " + " | ".join(errors)
    )


OFFICIAL_FLORES200_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"


def download_official_flores200(cache_dir: str | Path) -> Path:
    """Download and extract Meta's official ungated flores200_dataset.tar.gz (includes metadata TSVs)."""
    cdir = Path(cache_dir)
    extracted = cdir / "flores200_dataset"
    if (extracted / "dev").exists() and (extracted / "devtest").exists():
        return extracted

    cdir.mkdir(parents=True, exist_ok=True)
    tgz_path = cdir / "flores200_dataset.tar.gz"
    if not tgz_path.exists():
        with httpx.Client(timeout=180.0, follow_redirects=True) as client:
            with client.stream("GET", OFFICIAL_FLORES200_URL) as resp:
                resp.raise_for_status()
                with tgz_path.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        fh.write(chunk)

    with tarfile.open(tgz_path, "r:gz") as tf:
        tf.extractall(cdir)
    if not (extracted / "devtest").exists():
        raise RuntimeError(f"Expected devtest/ under {extracted} after extracting {tgz_path}")
    return extracted


def load_flores_from_directory(pair: PairConfig, flores_dir: str | Path, split: str) -> list[dict[str, Any]]:
    """Load FLORES-200 from an extracted flores200_dataset directory (dev/ and devtest/)."""
    split_dir = Path(flores_dir) / split
    a_file = split_dir / f"{pair.lang_a.flores_code}.{split}"
    b_file = split_dir / f"{pair.lang_b.flores_code}.{split}"
    en_file = split_dir / f"{pair.pivot_lang.flores_code}.{split}"
    meta_file = Path(flores_dir) / f"metadata_{split}.tsv"

    lines_a = a_file.read_text(encoding="utf-8").splitlines()
    lines_b = b_file.read_text(encoding="utf-8").splitlines()
    lines_en = en_file.read_text(encoding="utf-8").splitlines()
    if not (len(lines_a) == len(lines_b) == len(lines_en)):
        raise ValueError("FLORES line count mismatch across languages.")

    meta_rows: list[dict[str, str]] = []
    if meta_file.exists():
        meta_lines = meta_file.read_text(encoding="utf-8").splitlines()
        headers = meta_lines[0].split("\t")
        for line in meta_lines[1:]:
            parts = line.split("\t")
            meta_rows.append(dict(zip(headers, parts)))

    rows: list[dict[str, Any]] = []
    for idx, (ta, tb, ten) in enumerate(zip(lines_a, lines_b, lines_en)):
        m = meta_rows[idx] if idx < len(meta_rows) else {}
        url = m.get("URL") or m.get("url") or ""
        topic = m.get("topic") or ""
        cluster = url or topic or f"flores_{split}_{idx}"
        rows.append(
            {
                "id": idx,
                "cluster_id": cluster,
                "domain": m.get("domain") or "flores_web",
                "topic": topic,
                "url": url,
                "text_a": ta.strip(),
                "text_b": tb.strip(),
                "text_en": ten.strip(),
            }
        )
    return rows


def build_bidirectional_items(
    pair: PairConfig,
    aligned_rows: Sequence[dict[str, Any]],
    split: str,
) -> dict[str, list[ParallelItem]]:
    """Build identical-ID ParallelItem lists for both primary and reverse directions."""
    out: dict[str, list[ParallelItem]] = {}
    for dir_spec in pair.directions.values():
        src_lang, tgt_lang = pair.resolve_direction(dir_spec.id)
        items: list[ParallelItem] = []
        for row in aligned_rows:
            src_text = row["text_a"] if dir_spec.source == "lang_a" else row["text_b"]
            tgt_text = row["text_b"] if dir_spec.target == "lang_b" else row["text_a"]
            items.append(
                ParallelItem(
                    item_id=f"flores_{split}_{int(row['id']):04d}",
                    split=split,
                    cluster_id=str(row["cluster_id"]),
                    domain=str(row.get("domain") or "flores_web"),
                    source_lang=src_lang.bcp47,
                    target_lang=tgt_lang.bcp47,
                    source=src_text,
                    reference=tgt_text,
                    english_ref=row.get("text_en"),
                    metadata={"flores_id": int(row["id"]), "topic": row.get("topic", ""), "url": row.get("url", "")},
                )
            )
        out[dir_spec.id] = items
    return out


def sample_shared_judge_ids(
    items: Sequence[ParallelItem],
    sample_size: int,
    seed: int,
) -> list[str]:
    """Deterministic stratified-by-domain shared item_id sample for Judge Council."""
    if sample_size >= len(items):
        return [it.item_id for it in items]

    rng = np.random.default_rng(seed)
    by_domain: dict[str, list[str]] = defaultdict(list)
    for it in items:
        by_domain[it.domain].append(it.item_id)

    domains = sorted(by_domain.keys())
    selected: list[str] = []
    # Proportional allocation across domains
    remaining = sample_size
    for idx, dom in enumerate(domains):
        pool = list(by_domain[dom])
        if idx == len(domains) - 1:
            k = min(remaining, len(pool))
        else:
            k = min(len(pool), max(1, round(sample_size * len(pool) / len(items))))
            k = min(k, remaining)
        chosen = rng.choice(pool, size=k, replace=False).tolist()
        selected.extend(chosen)
        remaining -= len(chosen)

    # Top up deterministically if rounding left a small shortfall
    if len(selected) < sample_size:
        chosen_set = set(selected)
        leftovers = [it.item_id for it in items if it.item_id not in chosen_set]
        extra = rng.choice(leftovers, size=sample_size - len(selected), replace=False).tolist()
        selected.extend(extra)

    return sorted(selected)


def download_and_clean_opus_adapter_data(
    pair: PairConfig,
    forbidden_fingerprints: set[str],
    output_dir: str | Path,
    dev_ratio: float = 0.05,
    seed: int = 20261209,
    min_chars: int = 8,
    max_chars: int = 350,
    max_len_ratio: float = 3.0,
) -> dict[str, Any]:
    """Download license-traceable OPUS corpora, filter noise/placeholders, dedup & remove benchmark overlaps."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    iso_a = pair.lang_a.iso_639_1
    iso_b = pair.lang_b.iso_639_1

    placeholder_re = re.compile(r"(%[0-9]*[sdf]|%[0-9]+\$[sdf]|\{[0-9a-zA-Z_]+\}|&amp;|&lt;|&gt;|\\n|\\t|<[^>]+>)")

    audit_stats: dict[str, Any] = {"corpora": [], "totals": {}}
    seen_pairs: set[tuple[str, str]] = set()
    kept_rows: list[dict[str, Any]] = []

    raw_total = 0
    dropped_empty_len = 0
    dropped_placeholder = 0
    dropped_identical = 0
    dropped_dup = 0
    dropped_benchmark_overlap = 0

    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        for corp in pair.scarcity_context.adapter_corpora:
            resp = client.get(corp.opus_url)
            resp.raise_for_status()
            zf = zipfile.ZipFile(io.BytesIO(resp.content))
            names = zf.namelist()
            file_a = next((n for n in names if n.endswith(f".{iso_a}")), None)
            file_b = next((n for n in names if n.endswith(f".{iso_b}")), None)
            if not file_a or not file_b:
                raise ValueError(f"Could not find .{iso_a}/.{iso_b} files inside {corp.opus_url}: {names}")

            lines_a = zf.read(file_a).decode("utf-8", errors="replace").splitlines()
            lines_b = zf.read(file_b).decode("utf-8", errors="replace").splitlines()
            n_corp = min(len(lines_a), len(lines_b))
            corp_kept = 0

            for idx in range(n_corp):
                raw_total += 1
                ta = " ".join(lines_a[idx].strip().split())
                tb = " ".join(lines_b[idx].strip().split())
                if not ta or not tb:
                    dropped_empty_len += 1
                    continue
                if len(ta) < min_chars or len(tb) < min_chars or len(ta) > max_chars or len(tb) > max_chars:
                    dropped_empty_len += 1
                    continue
                ratio = max(len(ta), len(tb)) / max(min(len(ta), len(tb)), 1)
                if ratio > max_len_ratio:
                    dropped_empty_len += 1
                    continue
                if placeholder_re.search(ta) or placeholder_re.search(tb):
                    dropped_placeholder += 1
                    continue

                fp_a = text_fingerprint(ta)
                fp_b = text_fingerprint(tb)
                if fp_a == fp_b:
                    dropped_identical += 1
                    continue
                if fp_a in forbidden_fingerprints or fp_b in forbidden_fingerprints:
                    dropped_benchmark_overlap += 1
                    continue
                pair_key = (fp_a, fp_b)
                if pair_key in seen_pairs:
                    dropped_dup += 1
                    continue
                seen_pairs.add(pair_key)

                # Group by corpus + chunk block (50 lines) to avoid splitting adjacent UI/article context
                cluster_id = f"{corp.name}_blk_{idx // 50:05d}"
                kept_rows.append(
                    {
                        "corpus": corp.name,
                        "license": corp.license,
                        "cluster_id": cluster_id,
                        "text_a": ta,
                        "text_b": tb,
                        "fp_a": fp_a,
                        "fp_b": fp_b,
                    }
                )
                corp_kept += 1

            audit_stats["corpora"].append(
                {"name": corp.name, "license": corp.license, "raw_pairs": n_corp, "kept_pairs": corp_kept}
            )

    # Cluster-disjoint train / dev split, plus single-side dedup so train_dev_overlap == 0
    clusters = sorted({r["cluster_id"] for r in kept_rows})
    rng = np.random.default_rng(seed)
    rng.shuffle(clusters)
    n_dev_clusters = max(1, int(round(len(clusters) * dev_ratio)))
    dev_clusters = set(clusters[:n_dev_clusters])

    train_rows = [r for r in kept_rows if r["cluster_id"] not in dev_clusters]
    train_side_fps = {r["fp_a"] for r in train_rows} | {r["fp_b"] for r in train_rows}
    dev_rows = [
        r for r in kept_rows if r["cluster_id"] in dev_clusters and r["fp_a"] not in train_side_fps and r["fp_b"] not in train_side_fps
    ]
    dropped_train_dev_side = sum(1 for r in kept_rows if r["cluster_id"] in dev_clusters) - len(dev_rows)

    train_items: list[ParallelItem] = []
    dev_items: list[ParallelItem] = []

    for split_name, target_list, split_rows in [
        ("adapter_train", train_items, train_rows),
        ("adapter_dev", dev_items, dev_rows),
    ]:
        for i, row in enumerate(split_rows):
            # Balanced bidirectional examples (each cleaned pair emits both directions!)
            for dir_spec in pair.directions.values():
                src_lang, tgt_lang = pair.resolve_direction(dir_spec.id)
                src_txt = row["text_a"] if dir_spec.source == "lang_a" else row["text_b"]
                tgt_txt = row["text_b"] if dir_spec.target == "lang_b" else row["text_a"]
                target_list.append(
                    ParallelItem(
                        item_id=f"{row['corpus']}_{split_name}_{i:06d}_{dir_spec.id}",
                        split=split_name,
                        cluster_id=row["cluster_id"],
                        domain=row["corpus"],
                        source_lang=src_lang.bcp47,
                        target_lang=tgt_lang.bcp47,
                        source=src_txt,
                        reference=tgt_txt,
                        metadata={"corpus": row["corpus"], "license": row["license"], "direction": dir_spec.id},
                    )
                )

    write_jsonl(out_dir / "adapter_train.jsonl", train_items)
    write_jsonl(out_dir / "adapter_dev.jsonl", dev_items)

    audit_stats["totals"] = {
        "raw_total": raw_total,
        "dropped_empty_len": dropped_empty_len,
        "dropped_placeholder": dropped_placeholder,
        "dropped_identical": dropped_identical,
        "dropped_dup": dropped_dup,
        "dropped_benchmark_overlap": dropped_benchmark_overlap,
        "kept_unique_pairs": len(kept_rows),
        "train_bidirectional_examples": len(train_items),
        "dev_bidirectional_examples": len(dev_items),
        "zero_detected_overlap_with_benchmark": True,
    }
    (out_dir / "adapter_cleaning_audit.json").write_text(
        json.dumps(audit_stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return audit_stats


def verify_zero_overlap(
    train_items: Sequence[ParallelItem],
    dev_items: Sequence[ParallelItem],
    test_items: Sequence[ParallelItem],
) -> dict[str, Any]:
    """Verify zero detected exact/normalized overlap on either side between test and train/dev."""
    def collect_fps(items: Sequence[ParallelItem]) -> set[str]:
        fps: set[str] = set()
        for it in items:
            fps.add(text_fingerprint(it.source))
            fps.add(text_fingerprint(it.reference))
            if it.english_ref:
                fps.add(text_fingerprint(it.english_ref))
        return fps

    train_fps = collect_fps(train_items)
    dev_fps = collect_fps(dev_items)
    test_fps = collect_fps(test_items)

    train_test = train_fps & test_fps
    dev_test = dev_fps & test_fps
    train_dev = train_fps & dev_fps

    return {
        "train_test_overlap_count": len(train_test),
        "dev_test_overlap_count": len(dev_test),
        "train_dev_overlap_count": len(train_dev),
        "passed": len(train_test) == 0 and len(dev_test) == 0 and len(train_dev) == 0,
    }
