from __future__ import annotations

import pytest

from mtbench.config import load_pair_config, load_scoring_config
from mtbench.metrics import (
    audit_predictions,
    bootstrap_verdict_rates,
    compute_corpus_metrics,
    compute_kappa_report,
    compute_position_bias,
    paired_bootstrap_metric,
)
from mtbench.schemas import JudgeConsolidatedRecord, PredictionRecord


def test_config_loads_and_resolves_directions() -> None:
    pair = load_pair_config("configs/pair_tr_ka.yaml")
    src, tgt = pair.resolve_direction("tr-ka")
    assert src.iso_639_1 == "tr"
    assert tgt.iso_639_1 == "ka"
    src_r, tgt_r = pair.resolve_direction("ka-tr")
    assert src_r.iso_639_1 == "ka"
    assert tgt_r.iso_639_1 == "tr"


def test_corpus_metrics_and_paired_bootstrap() -> None:
    scoring = load_scoring_config("configs/scoring.yaml").scoring
    refs = [
        "საქართველო და თურქეთი მეზობელი ქვეყნები არიან.",
        "დღეს დილით თბილისში მატარებელი ჩამოვიდა.",
        "ექიმმა პაციენტს ახალი წამალი დაუნიშნა.",
        "ქალაქის მუზეუმმა ნახატი მერიას გადასცა.",
    ]
    hyps_good = list(refs)
    hyps_bad = [
        "საქართველო მეზობელია.",
        "დილით მატარებელი.",
        "ექიმმა წამალი.",
        "მერიამ ნახატი მუზეუმს.",
    ]
    clusters = ["art1", "art1", "art2", "art3"]

    m_good = compute_corpus_metrics(hyps_good, refs, scoring)
    m_bad = compute_corpus_metrics(hyps_bad, refs, scoring)
    assert m_good["bleu"] > 99.0
    assert m_good["chrf_pp"] > 99.0

    boot_bleu = paired_bootstrap_metric(
        hyps_good, hyps_bad, refs, clusters, scoring, metric_name="bleu", num_resamples=200, seed=42
    )
    assert boot_bleu["system_a"]["point"] == pytest.approx(m_good["bleu"], abs=1e-6)
    assert boot_bleu["system_b"]["point"] == pytest.approx(m_bad["bleu"], abs=1e-6)
    assert boot_bleu["delta_a_minus_b"]["point"] > 0.0
    assert boot_bleu["delta_a_minus_b"]["ci_low"] > 0.0

    boot_chrf = paired_bootstrap_metric(
        hyps_good, hyps_bad, refs, clusters, scoring, metric_name="chrf_pp", num_resamples=200, seed=42
    )
    assert boot_chrf["system_a"]["point"] == pytest.approx(m_good["chrf_pp"], abs=1e-6)
    assert boot_chrf["system_b"]["point"] == pytest.approx(m_bad["chrf_pp"], abs=1e-6)
    assert boot_chrf["delta_a_minus_b"]["point"] > 0.0


def test_slide18_output_language_audit_catches_source_copy() -> None:
    pair = load_pair_config("configs/pair_tr_ka.yaml")
    scoring = load_scoring_config("configs/scoring.yaml").scoring
    src_lang, tgt_lang = pair.resolve_direction("tr-ka")

    preds = [
        PredictionRecord(
            item_id="1",
            cluster_id="c1",
            direction="tr-ka",
            route="direct",
            system_id="sys",
            source="O içer",
            reference="ის სვამს",
            hypothesis="O içer",  # Slide-18 QwenMT-style verbatim source copy!
        ),
        PredictionRecord(
            item_id="2",
            cluster_id="c1",
            direction="tr-ka",
            route="direct",
            system_id="sys",
            source="O içer",
            reference="ის სვამს",
            hypothesis="ის სვამს",
        ),
    ]
    audit = audit_predictions(preds, src_lang, tgt_lang, scoring)
    assert audit["source_copy_count"] == 1
    assert audit["low_target_script_count"] == 1
    assert audit["high_source_script_count"] == 1
    assert audit["any_flag_count"] == 1


def test_kappa_handles_normal_and_constant_cases() -> None:
    r1 = ["direct", "pivot", "tie", "review", "direct", "pivot"]
    r2 = ["direct", "pivot", "tie", "review", "pivot", "pivot"]
    rep = compute_kappa_report(r1, r2)
    assert rep["kappa"] is not None
    assert 0.5 < rep["kappa"] < 1.0
    assert rep["raw_agreement"] == pytest.approx(5 / 6)
    assert rep["secondary_mutually_decisive"]["n"] == 5

    # Constant raters -> undefined kappa explicitly reported
    const_rep = compute_kappa_report(["direct", "direct"], ["direct", "direct"])
    assert const_rep["kappa"] is None
    assert const_rep["undefined_reason"] == "both_raters_constant"


def test_verdict_rates_and_position_bias() -> None:
    verdicts = ["direct", "direct", "pivot", "tie", "review", "direct"]
    clusters = ["a", "a", "b", "b", "c", "c"]
    res = bootstrap_verdict_rates(verdicts, clusters, num_resamples=300, seed=7)
    assert res["rates"]["direct"]["count"] == 3
    assert res["net_direct_minus_pivot"]["point"] == pytest.approx((3 - 1) / 6)

    recs = [
        JudgeConsolidatedRecord(
            item_id="1",
            cluster_id="a",
            direction="tr-ka",
            judge_id="j1",
            r1_display_label="A",
            r2_display_label="A",  # position-biased!
            r1_canonical="direct",
            r2_canonical="pivot",
            swap_consistent=False,
            final_vote="review",
        ),
        JudgeConsolidatedRecord(
            item_id="2",
            cluster_id="a",
            direction="tr-ka",
            judge_id="j1",
            r1_display_label="A",
            r2_display_label="B",  # consistent!
            r1_canonical="direct",
            r2_canonical="direct",
            swap_consistent=True,
            final_vote="direct",
        ),
    ]
    pb = compute_position_bias(recs)
    assert pb["swap_consistency_rate"] == pytest.approx(0.5)
    assert pb["picked_A_rate"] == pytest.approx(0.75)


def test_kappa_constant_raters_and_fast_kappa_matches_sklearn() -> None:
    import numpy as np
    from sklearn.metrics import cohen_kappa_score

    from mtbench.metrics import _fast_kappa, bootstrap_kappa_ci, compute_kappa_report

    same = compute_kappa_report(["pivot"] * 5, ["pivot"] * 5)
    assert same["kappa"] is None and same["undefined_reason"] == "both_raters_constant"
    diff = compute_kappa_report(["pivot"] * 5, ["direct"] * 5)
    assert diff["kappa"] == 0.0

    rng = np.random.default_rng(0)
    a = rng.integers(0, 4, 60)
    b = np.where(rng.random(60) < 0.6, a, rng.integers(0, 4, 60))
    assert abs(_fast_kappa(a, b, 4) - cohen_kappa_score(a, b, labels=[0, 1, 2, 3])) < 1e-12

    labs = ["direct", "pivot", "tie", "review"]
    r1 = [labs[i] for i in a]
    r2 = [labs[i] for i in b]
    clusters = [f"c{i // 3}" for i in range(60)]
    ci = bootstrap_kappa_ci(r1, r2, clusters, num_resamples=300, seed=1)
    point = compute_kappa_report(r1, r2)["kappa"]
    assert ci["n_clusters"] == 20
    assert ci["four_class"]["ci_low"] <= point <= ci["four_class"]["ci_high"]
