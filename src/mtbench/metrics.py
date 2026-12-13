from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Callable, Sequence

import numpy as np
import regex
import sacrebleu
from sacrebleu.metrics import BLEU, CHRF
from sklearn.metrics import cohen_kappa_score

from mtbench.config import LanguageSpec, ScoringSection
from mtbench.schemas import CanonicalLabel, JudgeConsolidatedRecord, PredictionRecord

CANONICAL_LABELS: tuple[CanonicalLabel, ...] = ("direct", "pivot", "tie", "review")
DECISIVE_LABELS: tuple[CanonicalLabel, ...] = ("direct", "pivot", "tie")


def normalize_text(text: str, scoring: ScoringSection) -> str:
    out = text
    if scoring.unicode_normalization != "NONE":
        out = unicodedata.normalize(scoring.unicode_normalization, out)
    if scoring.strip_whitespace:
        out = " ".join(out.strip().split())
    return out


def compute_corpus_metrics(
    hypotheses: Sequence[str],
    references: Sequence[str],
    scoring: ScoringSection,
) -> dict[str, Any]:
    if len(hypotheses) != len(references):
        raise ValueError(f"Length mismatch: {len(hypotheses)} hyps vs {len(references)} refs")
    norm_hyps = [normalize_text(h, scoring) for h in hypotheses]
    norm_refs = [normalize_text(r, scoring) for r in references]

    bleu_metric = BLEU(
        tokenize=scoring.bleu.tokenize,
        lowercase=scoring.bleu.lowercase,
        smooth_method=scoring.bleu.smooth_method,
    )
    chrf_metric = CHRF(
        char_order=scoring.chrf.char_order,
        word_order=scoring.chrf.word_order,
        beta=scoring.chrf.beta,
        lowercase=scoring.chrf.lowercase,
    )

    bleu_res = bleu_metric.corpus_score(norm_hyps, [norm_refs])
    chrf_res = chrf_metric.corpus_score(norm_hyps, [norm_refs])

    return {
        "n": len(norm_hyps),
        "bleu": float(bleu_res.score),
        "bleu_bp": float(bleu_res.bp),
        "bleu_signature": str(bleu_metric.get_signature()),
        "chrf_pp": float(chrf_res.score),
        "chrf_signature": str(chrf_metric.get_signature()),
        "sacrebleu_version": sacrebleu.__version__,
    }


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    clean = "".join(ch.lower() for ch in text if not ch.isspace())
    if len(clean) < n:
        return {clean} if clean else set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def audit_predictions(
    predictions: Sequence[PredictionRecord],
    source_lang: LanguageSpec,
    target_lang: LanguageSpec,
    scoring: ScoringSection,
) -> dict[str, Any]:
    """Slide-18 output-language, script-ratio, and source-copying audit."""
    cfg = scoring.output_language_audit
    tgt_pat = regex.compile(target_lang.script_regex) if target_lang.script_regex else None
    src_pat = regex.compile(source_lang.script_regex) if source_lang.script_regex else None
    letter_pat = regex.compile(r"\p{L}")
    same_script = source_lang.script == target_lang.script

    flagged_items: list[dict[str, Any]] = []
    empty_count = 0
    low_target_script_count = 0
    high_source_script_count = 0
    source_copy_count = 0
    length_anomaly_count = 0
    target_script_ratios: list[float] = []

    for pred in predictions:
        src = normalize_text(pred.source, scoring)
        hyp = normalize_text(pred.hypothesis, scoring)
        flags: list[str] = []

        if not hyp:
            empty_count += 1
            flags.append("empty_output")
            target_ratio = 0.0
            source_ratio = 0.0
            jaccard = 0.0
            len_ratio = 0.0
        else:
            letters = letter_pat.findall(hyp)
            n_letters = len(letters)
            if n_letters > 0 and tgt_pat is not None:
                target_ratio = len(tgt_pat.findall(hyp)) / n_letters
                target_script_ratios.append(target_ratio)
                if target_ratio < cfg.min_target_script_ratio:
                    low_target_script_count += 1
                    flags.append("low_target_script_ratio")
            else:
                target_ratio = 0.0

            if n_letters > 0 and src_pat is not None and not same_script:
                source_ratio = len(src_pat.findall(hyp)) / n_letters
                if source_ratio > cfg.max_source_script_ratio:
                    high_source_script_count += 1
                    flags.append("source_script_leakage")
            else:
                source_ratio = 0.0

            jaccard = _jaccard(_char_ngrams(src), _char_ngrams(hyp))
            if jaccard >= cfg.source_copy_char_jaccard_threshold or hyp.lower() == src.lower():
                source_copy_count += 1
                flags.append("source_copy")

            len_ratio = len(hyp) / max(len(src), 1)
            if len_ratio < cfg.min_length_ratio or len_ratio > cfg.max_length_ratio:
                length_anomaly_count += 1
                flags.append("length_anomaly")

        if flags:
            flagged_items.append(
                {
                    "item_id": pred.item_id,
                    "flags": flags,
                    "target_script_ratio": round(target_ratio, 4),
                    "source_script_ratio": round(source_ratio, 4),
                    "source_copy_jaccard": round(jaccard, 4),
                    "length_ratio": round(len_ratio, 4),
                    "source": src,
                    "hypothesis": hyp,
                }
            )

    n = len(predictions)
    return {
        "n": n,
        "same_script_pair": same_script,
        "mean_target_script_ratio": float(np.mean(target_script_ratios)) if target_script_ratios else 0.0,
        "empty_count": empty_count,
        "low_target_script_count": low_target_script_count,
        "high_source_script_count": high_source_script_count,
        "source_copy_count": source_copy_count,
        "length_anomaly_count": length_anomaly_count,
        "any_flag_count": len(flagged_items),
        "any_flag_rate": len(flagged_items) / n if n else 0.0,
        "flagged_examples": flagged_items[:50],
    }


def _cluster_indices(cluster_ids: Sequence[str]) -> list[list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, cid in enumerate(cluster_ids):
        grouped[cid].append(idx)
    return list(grouped.values())


def paired_bootstrap_metric(
    hyps_a: Sequence[str],
    hyps_b: Sequence[str],
    refs: Sequence[str],
    cluster_ids: Sequence[str],
    scoring: ScoringSection,
    metric_name: str = "bleu",
    num_resamples: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Cluster-aware paired bootstrap 95% CI for corpus BLEU or chrF++ (A, B, and A - B)."""
    n = len(refs)
    if not (len(hyps_a) == len(hyps_b) == len(cluster_ids) == n):
        raise ValueError("All inputs must have identical length.")

    n_boot = num_resamples if num_resamples is not None else scoring.bootstrap.num_resamples
    rng = np.random.default_rng(seed if seed is not None else scoring.bootstrap.seed)
    alpha = 1.0 - scoring.bootstrap.confidence_level

    norm_a = [normalize_text(h, scoring) for h in hyps_a]
    norm_b = [normalize_text(h, scoring) for h in hyps_b]
    norm_r = [normalize_text(r, scoring) for r in refs]

    if metric_name == "bleu":
        scorer = BLEU(
            tokenize=scoring.bleu.tokenize,
            lowercase=scoring.bleu.lowercase,
            smooth_method=scoring.bleu.smooth_method,
        )
        # Pre-tokenize with the exact sacrebleu tokenizer (e.g. flores200 SPM) before computing segment stats!
        tok_a = [scorer._preprocess_segment(h) for h in norm_a]
        tok_b = [scorer._preprocess_segment(h) for h in norm_b]
        tok_r = [scorer._preprocess_segment(r) for r in norm_r]
        ref_infos = [scorer._extract_reference_info([r]) for r in tok_r]
        sent_stats_a = [scorer._compute_segment_statistics(h, ri) for h, ri in zip(tok_a, ref_infos)]
        sent_stats_b = [scorer._compute_segment_statistics(h, ri) for h, ri in zip(tok_b, ref_infos)]

        def eval_subset(indices: Sequence[int]) -> tuple[float, float]:
            agg_a = np.sum([sent_stats_a[i] for i in indices], axis=0).tolist()
            agg_b = np.sum([sent_stats_b[i] for i in indices], axis=0).tolist()
            return (
                float(scorer._compute_score_from_stats(agg_a).score),
                float(scorer._compute_score_from_stats(agg_b).score),
            )

    elif metric_name == "chrf_pp":
        scorer = CHRF(
            char_order=scoring.chrf.char_order,
            word_order=scoring.chrf.word_order,
            beta=scoring.chrf.beta,
            lowercase=scoring.chrf.lowercase,
        )
        ref_infos = [scorer._extract_reference_info([r]) for r in norm_r]
        sent_stats_a = [scorer._compute_segment_statistics(h, ri) for h, ri in zip(norm_a, ref_infos)]
        sent_stats_b = [scorer._compute_segment_statistics(h, ri) for h, ri in zip(norm_b, ref_infos)]

        def eval_subset(indices: Sequence[int]) -> tuple[float, float]:
            agg_a = np.sum([sent_stats_a[i] for i in indices], axis=0).tolist()
            agg_b = np.sum([sent_stats_b[i] for i in indices], axis=0).tolist()
            return (
                float(scorer._compute_score_from_stats(agg_a).score),
                float(scorer._compute_score_from_stats(agg_b).score),
            )
    else:
        raise ValueError(f"Unsupported metric_name '{metric_name}'. Expected 'bleu' or 'chrf_pp'.")

    clusters = _cluster_indices(cluster_ids)
    n_clusters = len(clusters)
    cluster_stats_a = np.array([np.sum([sent_stats_a[i] for i in grp], axis=0) for grp in clusters], dtype=np.float64)
    cluster_stats_b = np.array([np.sum([sent_stats_b[i] for i in grp], axis=0) for grp in clusters], dtype=np.float64)

    point_a, point_b = eval_subset(range(n))
    point_delta = point_a - point_b

    scores_a = np.empty(n_boot, dtype=np.float64)
    scores_b = np.empty(n_boot, dtype=np.float64)
    deltas = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        draw = rng.integers(0, n_clusters, size=n_clusters)
        agg_a = cluster_stats_a[draw].sum(axis=0).tolist()
        agg_b = cluster_stats_b[draw].sum(axis=0).tolist()
        sa = float(scorer._compute_score_from_stats(agg_a).score)
        sb = float(scorer._compute_score_from_stats(agg_b).score)
        scores_a[b] = sa
        scores_b[b] = sb
        deltas[b] = sa - sb

    lo_q, hi_q = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)
    p_a_beats_b = float(np.mean(deltas > 0.0))
    p_b_beats_a = float(np.mean(deltas < 0.0))

    return {
        "metric": metric_name,
        "n_items": n,
        "n_clusters": n_clusters,
        "num_resamples": n_boot,
        "system_a": {
            "point": point_a,
            "ci_low": float(np.percentile(scores_a, lo_q)),
            "ci_high": float(np.percentile(scores_a, hi_q)),
        },
        "system_b": {
            "point": point_b,
            "ci_low": float(np.percentile(scores_b, lo_q)),
            "ci_high": float(np.percentile(scores_b, hi_q)),
        },
        "delta_a_minus_b": {
            "point": point_delta,
            "ci_low": float(np.percentile(deltas, lo_q)),
            "ci_high": float(np.percentile(deltas, hi_q)),
            "p_a_gt_b": p_a_beats_b,
            "p_b_gt_a": p_b_beats_a,
        },
    }


def compute_kappa_report(
    rater1: Sequence[str | None],
    rater2: Sequence[str | None],
    labels: Sequence[str] = CANONICAL_LABELS,
) -> dict[str, Any]:
    """Unweighted 4-class Cohen's kappa with raw agreement, class counts, coverage, and secondary decisive-only kappa."""
    if len(rater1) != len(rater2):
        raise ValueError(f"Rater length mismatch: {len(rater1)} vs {len(rater2)}")

    paired = [(a, b) for a, b in zip(rater1, rater2) if a is not None and b is not None]
    missing = len(rater1) - len(paired)
    n = len(paired)

    if n == 0:
        return {
            "n_total": len(rater1),
            "n_scored": 0,
            "n_missing": missing,
            "kappa": None,
            "undefined_reason": "no_non_missing_pairs",
            "raw_agreement": None,
            "counts_rater1": {},
            "counts_rater2": {},
            "coverage_rater1": 0.0,
            "coverage_rater2": 0.0,
            "secondary_mutually_decisive": None,
        }

    r1 = [a for a, _ in paired]
    r2 = [b for _, b in paired]
    raw_agreement = sum(a == b for a, b in paired) / n
    c1 = dict(Counter(r1))
    c2 = dict(Counter(r2))
    cov1 = sum(a != "review" for a in r1) / n
    cov2 = sum(b != "review" for b in r2) / n

    kappa_val: float | None
    undefined_reason: str | None = None
    if len(set(r1)) == 1 and len(set(r2)) == 1 and r1[0] == r2[0]:
        # Both raters always give the same single label: expected agreement is 1, kappa is 0/0.
        kappa_val = None
        undefined_reason = "both_raters_constant"
    elif len(set(r1)) == 1 and len(set(r2)) == 1:
        # Both constant but on different labels: observed and expected agreement are both 0, kappa = 0.
        kappa_val = 0.0
    else:
        raw_k = float(cohen_kappa_score(r1, r2, labels=list(labels)))
        if math.isnan(raw_k):
            kappa_val = None
            undefined_reason = "nan_expected_agreement"
        else:
            kappa_val = raw_k

    # Secondary analysis on mutually decisive (non-review) items only
    decisive_pairs = [(a, b) for a, b in paired if a != "review" and b != "review"]
    sec: dict[str, Any] = {"n": len(decisive_pairs), "kappa": None, "raw_agreement": None, "undefined_reason": None}
    if decisive_pairs:
        dr1 = [a for a, _ in decisive_pairs]
        dr2 = [b for _, b in decisive_pairs]
        sec["raw_agreement"] = sum(a == b for a, b in decisive_pairs) / len(decisive_pairs)
        if len(set(dr1)) == 1 and len(set(dr2)) == 1 and dr1[0] == dr2[0]:
            sec["undefined_reason"] = "both_raters_constant_on_decisive_subset"
        elif len(set(dr1)) == 1 and len(set(dr2)) == 1:
            sec["kappa"] = 0.0
        else:
            dk = float(cohen_kappa_score(dr1, dr2, labels=list(DECISIVE_LABELS)))
            if math.isnan(dk):
                sec["undefined_reason"] = "nan_expected_agreement"
            else:
                sec["kappa"] = dk

    return {
        "n_total": len(rater1),
        "n_scored": n,
        "n_missing": missing,
        "kappa": kappa_val,
        "undefined_reason": undefined_reason,
        "raw_agreement": raw_agreement,
        "counts_rater1": c1,
        "counts_rater2": c2,
        "coverage_rater1": cov1,
        "coverage_rater2": cov2,
        "secondary_mutually_decisive": sec,
    }


def _fast_kappa(a: np.ndarray, b: np.ndarray, k: int) -> float | None:
    """Unweighted Cohen's kappa on integer-coded labels 0..k-1; None when undefined (0/0)."""
    n = len(a)
    if n == 0:
        return None
    po = float(np.mean(a == b))
    pe = float(np.sum(np.bincount(a, minlength=k) * np.bincount(b, minlength=k))) / (n * n)
    if pe >= 1.0:
        return None
    return (po - pe) / (1.0 - pe)


def bootstrap_kappa_ci(
    rater1: Sequence[str | None],
    rater2: Sequence[str | None],
    cluster_ids: Sequence[str],
    num_resamples: int = 10000,
    seed: int = 20261209,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Article-clustered percentile bootstrap CI for 4-class kappa and decisive-only kappa.

    Replicates where kappa is undefined (e.g. one label only) are dropped and counted, not imputed.
    """
    keep = [i for i, (a, b) in enumerate(zip(rater1, rater2)) if a is not None and b is not None]
    labels = list(CANONICAL_LABELS)
    code = {lab: i for i, lab in enumerate(labels)}
    a_all = np.array([code[rater1[i]] for i in keep], dtype=int)
    b_all = np.array([code[rater2[i]] for i in keep], dtype=int)
    clusters = _cluster_indices([cluster_ids[i] for i in keep])
    rev = code["review"]
    rng = np.random.default_rng(seed)
    four, dec = [], []
    und_four = und_dec = 0
    for _ in range(num_resamples):
        pick = rng.integers(0, len(clusters), size=len(clusters))
        idx = np.concatenate([clusters[c] for c in pick]) if len(clusters) else np.array([], dtype=int)
        a, b = a_all[idx], b_all[idx]
        k4 = _fast_kappa(a, b, len(labels))
        if k4 is None:
            und_four += 1
        else:
            four.append(k4)
        m = (a != rev) & (b != rev)
        kd = _fast_kappa(a[m], b[m], len(labels))
        if kd is None:
            und_dec += 1
        else:
            dec.append(kd)
    alpha = (1.0 - confidence_level) / 2.0

    def ci(vals: list[float]) -> dict[str, float | None]:
        if not vals:
            return {"ci_low": None, "ci_high": None}
        return {"ci_low": float(np.quantile(vals, alpha)), "ci_high": float(np.quantile(vals, 1 - alpha))}

    return {
        "num_resamples": num_resamples,
        "n_clusters": len(clusters),
        "four_class": {**ci(four), "n_undefined_replicates": und_four},
        "decisive_only": {**ci(dec), "n_undefined_replicates": und_dec},
    }


def bootstrap_verdict_rates(
    verdicts: Sequence[CanonicalLabel],
    cluster_ids: Sequence[str],
    num_resamples: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Cluster-aware bootstrap 95% CIs for direct/pivot/tie/review rates and net direct-minus-pivot preference."""
    n = len(verdicts)
    if len(cluster_ids) != n or n == 0:
        raise ValueError("Verdicts and cluster_ids must be non-empty and same length.")

    clusters = _cluster_indices(cluster_ids)
    n_clusters = len(clusters)
    rng = np.random.default_rng(seed)
    alpha = 1.0 - confidence_level
    lo_q, hi_q = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)

    label_idx = {lbl: i for i, lbl in enumerate(CANONICAL_LABELS)}
    # Per-cluster counts of [direct, pivot, tie, review] and cluster size
    cluster_counts = np.zeros((n_clusters, len(CANONICAL_LABELS)), dtype=np.float64)
    cluster_sizes = np.zeros(n_clusters, dtype=np.float64)
    for ci, grp in enumerate(clusters):
        cluster_sizes[ci] = len(grp)
        for idx in grp:
            cluster_counts[ci, label_idx[verdicts[idx]]] += 1.0

    draws = rng.integers(0, n_clusters, size=(num_resamples, n_clusters))
    boot_counts = cluster_counts[draws].sum(axis=1)  # (B, 4)
    boot_sizes = cluster_sizes[draws].sum(axis=1, keepdims=True)  # (B, 1)
    boot_rates = boot_counts / boot_sizes  # (B, 4)

    point_counts = cluster_counts.sum(axis=0)
    point_rates = point_counts / n

    out: dict[str, Any] = {
        "n_items": n,
        "n_clusters": n_clusters,
        "num_resamples": num_resamples,
        "rates": {},
    }
    for lbl, idx in label_idx.items():
        out["rates"][lbl] = {
            "count": int(point_counts[idx]),
            "point": float(point_rates[idx]),
            "ci_low": float(np.percentile(boot_rates[:, idx], lo_q)),
            "ci_high": float(np.percentile(boot_rates[:, idx], hi_q)),
        }

    net_boot = boot_rates[:, label_idx["direct"]] - boot_rates[:, label_idx["pivot"]]
    net_point = float(point_rates[label_idx["direct"]] - point_rates[label_idx["pivot"]])
    out["net_direct_minus_pivot"] = {
        "point": net_point,
        "ci_low": float(np.percentile(net_boot, lo_q)),
        "ci_high": float(np.percentile(net_boot, hi_q)),
        "p_direct_gt_pivot": float(np.mean(net_boot > 0.0)),
    }
    return out


def compute_position_bias(records: Sequence[JudgeConsolidatedRecord]) -> dict[str, Any]:
    """Measure first-position ('A') vs second-position ('B') preference across blind + swap rounds."""
    display_choices: list[str] = []
    for rec in records:
        if rec.r1_display_label in ("A", "B"):
            display_choices.append(rec.r1_display_label)
        if rec.r2_display_label in ("A", "B"):
            display_choices.append(rec.r2_display_label)

    total_ab = len(display_choices)
    a_count = sum(x == "A" for x in display_choices)
    b_count = sum(x == "B" for x in display_choices)
    consistent = sum(1 for r in records if r.swap_consistent)
    n_records = len(records)

    return {
        "n_items": n_records,
        "swap_consistency_rate": consistent / n_records if n_records else 0.0,
        "n_ab_decisions": total_ab,
        "picked_A_count": a_count,
        "picked_B_count": b_count,
        "picked_A_rate": a_count / total_ab if total_ab else None,
        "first_position_bias": (a_count - b_count) / total_ab if total_ab else None,
    }
