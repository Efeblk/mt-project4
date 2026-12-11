from __future__ import annotations

from pathlib import Path

from mtbench.config import JudgeSpec, load_pair_config
from mtbench.judge import (
    aggregate_council,
    consolidate_judge_rounds,
    run_three_round_judge,
    summarize_council_evaluation,
)
from mtbench.schemas import HumanCalibrationRecord, PredictionRecord


class FakeConsistentJudge:
    """Always prefers the longer candidate (consistent across A/B swaps)."""

    def judge_blind(self, src_name: str, tgt_name: str, source: str, cand_a: str, cand_b: str) -> dict:
        if len(cand_a) > len(cand_b):
            return {"choice": "A", "evidence": "A more complete", "confidence": 0.92}
        if len(cand_b) > len(cand_a):
            return {"choice": "B", "evidence": "B more complete", "confidence": 0.91}
        return {"choice": "tie", "evidence": "equal length", "confidence": 0.85}

    def judge_reference(
        self, src_name: str, tgt_name: str, source: str, reference: str, cand_a: str, cand_b: str
    ) -> dict:
        status = "material_conflict" if "CONFLICT" in reference else "corroborates"
        return {"reference_status": status, "evidence": status, "confidence": 0.95}


class FakePositionBiasedJudge:
    """Always picks A regardless of content -> must fail swap consistency and become 'review'."""

    def judge_blind(self, src_name: str, tgt_name: str, source: str, cand_a: str, cand_b: str) -> dict:
        return {"choice": "A", "evidence": "always A"}

    def judge_reference(
        self, src_name: str, tgt_name: str, source: str, reference: str, cand_a: str, cand_b: str
    ) -> dict:
        return {"reference_status": "corroborates", "evidence": "ok"}


def test_three_round_protocol_swap_and_r3_conflict_veto(tmp_path: Path) -> None:
    pair = load_pair_config("configs/pair_tr_ka.yaml")
    src_lang, tgt_lang = pair.resolve_direction("tr-ka")

    direct_preds = [
        PredictionRecord(
            item_id="item_1", cluster_id="c1", direction="tr-ka", route="direct", system_id="d",
            source="src1", reference="ref1", hypothesis="longer direct translation"
        ),
        PredictionRecord(
            item_id="item_2", cluster_id="c1", direction="tr-ka", route="direct", system_id="d",
            source="src2", reference="ref2 CONFLICT", hypothesis="longer direct translation"
        ),
        PredictionRecord(
            item_id="item_3", cluster_id="c2", direction="tr-ka", route="direct", system_id="d",
            source="src3", reference="ref3", hypothesis="short"
        ),
    ]
    pivot_preds = [
        PredictionRecord(
            item_id="item_1", cluster_id="c1", direction="tr-ka", route="pivot", system_id="p",
            source="src1", reference="ref1", hypothesis="short"
        ),
        PredictionRecord(
            item_id="item_2", cluster_id="c1", direction="tr-ka", route="pivot", system_id="p",
            source="src2", reference="ref2 CONFLICT", hypothesis="short"
        ),
        PredictionRecord(
            item_id="item_3", cluster_id="c2", direction="tr-ka", route="pivot", system_id="p",
            source="src3", reference="ref3", hypothesis="longer pivot translation"
        ),
    ]

    j1_spec = JudgeSpec(id="judge-clean", family="f1", backend="gemini", model="m1")
    j2_spec = JudgeSpec(id="judge-clean-2", family="f2", backend="jev", model="m2")
    j3_spec = JudgeSpec(id="judge-biased", family="f3", backend="openai_compat", model="m3")

    rounds_path = tmp_path / "rounds.jsonl"
    run_three_round_judge(direct_preds, pivot_preds, src_lang, tgt_lang, j1_spec, FakeConsistentJudge(), rounds_path)
    run_three_round_judge(direct_preds, pivot_preds, src_lang, tgt_lang, j2_spec, FakeConsistentJudge(), rounds_path)
    rounds = run_three_round_judge(
        direct_preds, pivot_preds, src_lang, tgt_lang, j3_spec, FakePositionBiasedJudge(), rounds_path
    )
    assert len(rounds) == 3 * 3 * 3  # 3 items * 3 judges * 3 rounds

    cons = consolidate_judge_rounds(rounds)
    by_key = {(c.item_id, c.judge_id): c for c in cons}

    # Clean judge: item_1 -> direct; item_2 -> vetoed to review by R3 CONFLICT; item_3 -> pivot
    assert by_key[("item_1", "judge-clean")].final_vote == "direct"
    assert by_key[("item_2", "judge-clean")].final_vote == "review"
    assert by_key[("item_3", "judge-clean")].final_vote == "pivot"

    # Position-biased judge: fails swap consistency on all items -> all become review!
    for iid in ("item_1", "item_2", "item_3"):
        assert by_key[(iid, "judge-biased")].swap_consistent is False
        assert by_key[(iid, "judge-biased")].final_vote == "review"

    # Council strict majority (2 of 3 agree on item_1=direct, item_3=pivot; item_2=review)
    council = aggregate_council(cons, ["judge-clean", "judge-clean-2", "judge-biased"])
    c_map = {c.item_id: c.council_verdict for c in council}
    assert c_map == {"item_1": "direct", "item_2": "review", "item_3": "pivot"}

    human = [
        HumanCalibrationRecord(item_id="item_1", cluster_id="c1", direction="tr-ka", reviewer_id="h1", source_decision="direct"),
        HumanCalibrationRecord(item_id="item_2", cluster_id="c1", direction="tr-ka", reviewer_id="h1", source_decision="review"),
        HumanCalibrationRecord(item_id="item_3", cluster_id="c2", direction="tr-ka", reviewer_id="h1", source_decision="pivot"),
    ]
    summary = summarize_council_evaluation(
        cons, council, ["judge-clean", "judge-clean-2", "judge-biased"], human_labels=human, num_resamples=200
    )
    assert summary["human_calibration"]["council_vs_human_source"]["raw_agreement"] == 1.0
    assert summary["per_judge"]["judge-biased"]["position_bias"]["picked_A_rate"] == 1.0
