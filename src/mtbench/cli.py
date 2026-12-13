from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from mtbench.config import load_judge_council_config, load_pair_config, load_scoring_config
from mtbench.data import (
    build_bidirectional_items,
    download_and_clean_opus_adapter_data,
    download_official_flores200,
    load_flores_from_directory,
    load_flores_from_huggingface,
    sample_shared_judge_ids,
    text_fingerprint,
    verify_zero_overlap,
)
from mtbench.judge import (
    aggregate_council,
    build_judge_backend,
    consolidate_judge_rounds,
    run_three_round_judge,
    summarize_council_evaluation,
)
from mtbench.metrics import audit_predictions, compute_corpus_metrics, paired_bootstrap_metric
from mtbench.schemas import (
    CouncilVerdictRecord,
    HumanCalibrationRecord,
    JudgeRoundRecord,
    ParallelItem,
    PredictionRecord,
    read_jsonl,
    write_jsonl,
)


def cmd_prepare_data(args: argparse.Namespace) -> None:
    pair = load_pair_config(args.pair_config)
    data_dir = Path(args.data_dir)
    manifests_dir = Path(args.manifests_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    hf_token = os.environ.get("HF_TOKEN")
    if args.flores_dir:
        flores_root = Path(args.flores_dir)
        dev_rows = load_flores_from_directory(pair, flores_root, pair.benchmark.dev_split)
        test_rows = load_flores_from_directory(pair, flores_root, pair.benchmark.test_split)
    elif args.use_hf_flores:
        dev_rows = load_flores_from_huggingface(pair, pair.benchmark.dev_split, hf_token=hf_token)
        test_rows = load_flores_from_huggingface(pair, pair.benchmark.test_split, hf_token=hf_token)
    else:
        flores_root = download_official_flores200(data_dir.parent / "raw")
        dev_rows = load_flores_from_directory(pair, flores_root, pair.benchmark.dev_split)
        test_rows = load_flores_from_directory(pair, flores_root, pair.benchmark.test_split)

    dev_by_dir = build_bidirectional_items(pair, dev_rows, "dev")
    test_by_dir = build_bidirectional_items(pair, test_rows, "test")

    for dir_id, items in dev_by_dir.items():
        write_jsonl(data_dir / f"flores_dev_{dir_id}.jsonl", items)
    for dir_id, items in test_by_dir.items():
        write_jsonl(data_dir / f"flores_test_{dir_id}.jsonl", items)

    primary_dir = pair.directions["primary"].id
    judge_ids = sample_shared_judge_ids(
        test_by_dir[primary_dir],
        sample_size=pair.benchmark.judge_sample_size,
        seed=pair.benchmark.judge_sample_seed,
    )
    human_dev_ids = sample_shared_judge_ids(
        dev_by_dir[primary_dir],
        sample_size=pair.benchmark.human_dev_calibration_size,
        seed=pair.benchmark.judge_sample_seed + 1,
    )
    human_test_ids = sorted(judge_ids[: pair.benchmark.human_test_calibration_size])

    (manifests_dir / f"{pair.pair_id}_judge_test_ids.json").write_text(
        json.dumps(judge_ids, indent=2), encoding="utf-8"
    )
    (manifests_dir / f"{pair.pair_id}_human_dev_ids.json").write_text(
        json.dumps(human_dev_ids, indent=2), encoding="utf-8"
    )
    (manifests_dir / f"{pair.pair_id}_human_test_ids.json").write_text(
        json.dumps(human_test_ids, indent=2), encoding="utf-8"
    )

    # Collect benchmark fingerprints on BOTH language sides (+ English) to guarantee zero overlap
    forbidden_fps: set[str] = set()
    for split_map in (dev_by_dir, test_by_dir):
        for items in split_map.values():
            for it in items:
                forbidden_fps.add(text_fingerprint(it.source))
                forbidden_fps.add(text_fingerprint(it.reference))
                if it.english_ref:
                    forbidden_fps.add(text_fingerprint(it.english_ref))

    adapter_audit: dict[str, Any] | None = None
    overlap_report: dict[str, Any] | None = None
    if not args.skip_opus:
        adapter_audit = download_and_clean_opus_adapter_data(
            pair=pair,
            forbidden_fingerprints=forbidden_fps,
            output_dir=data_dir / "adapter",
        )
        tr_items = read_jsonl(data_dir / "adapter" / "adapter_train.jsonl", ParallelItem)
        dv_items = read_jsonl(data_dir / "adapter" / "adapter_dev.jsonl", ParallelItem)
        all_test = [it for items in test_by_dir.values() for it in items]
        overlap_report = verify_zero_overlap(tr_items, dv_items, all_test)

    summary = {
        "pair_id": pair.pair_id,
        "flores_dev_count_per_dir": len(dev_rows),
        "flores_test_count_per_dir": len(test_rows),
        "judge_test_sample_size": len(judge_ids),
        "human_dev_calibration_size": len(human_dev_ids),
        "human_test_calibration_size": len(human_test_ids),
        "adapter_audit": adapter_audit,
        "overlap_audit": overlap_report,
    }
    (manifests_dir / f"{pair.pair_id}_data_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def cmd_translate(args: argparse.Namespace) -> None:
    from mtbench.translate import run_translation_job

    pair = load_pair_config(args.pair_config)
    items = read_jsonl(args.input_jsonl, ParallelItem)
    if args.limit:
        items = items[: args.limit]
    pred_path = run_translation_job(
        items=items,
        pair=pair,
        direction_id=args.direction,
        route=args.route,
        system_id=args.system_id,
        model_id=args.model_id,
        output_dir=args.output_dir,
        backbone_kind=args.backbone_kind,
        adapter_path=args.adapter_path,
        num_beams=args.num_beams,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        frozen=args.frozen,
    )
    print(f"Saved predictions to {pred_path}")


def cmd_train_lora(args: argparse.Namespace) -> None:
    from mtbench.train_lora import train_farabi_lora

    pair = load_pair_config(args.pair_config)
    adapter_dir = train_farabi_lora(
        pair=pair,
        train_jsonl=args.train_jsonl,
        dev_jsonl=args.dev_jsonl,
        output_dir=args.output_dir,
        model_id=args.model_id,
        backbone_kind=args.backbone_kind,
        lora_r=args.lora_r,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_train_samples=args.max_train_samples,
        full_finetune=args.full_finetune,
    )
    print(f"Saved best {'model' if args.full_finetune else 'LoRA adapter'} to {adapter_dir}")


def cmd_score(args: argparse.Namespace) -> None:
    pair = load_pair_config(args.pair_config)
    scoring = load_scoring_config(args.scoring_config).scoring
    src_lang, tgt_lang = pair.resolve_direction(args.direction)

    preds_a = read_jsonl(args.system_a, PredictionRecord)
    preds_b = read_jsonl(args.system_b, PredictionRecord)
    b_by_id = {p.item_id: p for p in preds_b}
    aligned_a = [p for p in preds_a if p.item_id in b_by_id]
    aligned_b = [b_by_id[p.item_id] for p in aligned_a]

    hyps_a = [p.hypothesis for p in aligned_a]
    hyps_b = [p.hypothesis for p in aligned_b]
    refs = [p.reference for p in aligned_a]
    clusters = [p.cluster_id for p in aligned_a]

    report = {
        "pair_id": pair.pair_id,
        "direction": args.direction,
        "system_a_id": aligned_a[0].system_id if aligned_a else "unknown",
        "system_b_id": aligned_b[0].system_id if aligned_b else "unknown",
        "corpus_a": compute_corpus_metrics(hyps_a, refs, scoring),
        "corpus_b": compute_corpus_metrics(hyps_b, refs, scoring),
        "audit_a": audit_predictions(aligned_a, src_lang, tgt_lang, scoring),
        "audit_b": audit_predictions(aligned_b, src_lang, tgt_lang, scoring),
        "paired_bootstrap_bleu": paired_bootstrap_metric(
            hyps_a, hyps_b, refs, clusters, scoring, metric_name="bleu", num_resamples=args.num_resamples
        ),
        "paired_bootstrap_chrf_pp": paired_bootstrap_metric(
            hyps_a, hyps_b, refs, clusters, scoring, metric_name="chrf_pp", num_resamples=args.num_resamples
        ),
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved score report to {out_path}")


def cmd_judge(args: argparse.Namespace) -> None:
    pair = load_pair_config(args.pair_config)
    council_cfg = load_judge_council_config(args.judge_config)
    src_lang, tgt_lang = pair.resolve_direction(args.direction)

    direct_preds = read_jsonl(args.direct_preds, PredictionRecord)
    pivot_preds = read_jsonl(args.pivot_preds, PredictionRecord)

    if args.sample_ids:
        keep = set(json.loads(Path(args.sample_ids).read_text(encoding="utf-8")))
        direct_preds = [p for p in direct_preds if p.item_id in keep]
        pivot_preds = [p for p in pivot_preds if p.item_id in keep]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rounds_path = out_dir / "judge_rounds.jsonl"

    active = council_cfg.active_judges()
    if args.only_judge:
        active = [j for j in active if j.id == args.only_judge]

    if not args.aggregate_only:
        for jspec in active:
            backend = build_judge_backend(jspec)
            run_three_round_judge(
                direct_preds=direct_preds,
                pivot_preds=pivot_preds,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                judge_spec=jspec,
                backend=backend,
                output_rounds_path=rounds_path,
                seed=council_cfg.protocol.balance_first_position_seed,
            )

    all_rounds = read_jsonl(rounds_path, JudgeRoundRecord)
    consolidated = consolidate_judge_rounds(
        all_rounds,
        require_swap_agreement=council_cfg.protocol.require_swap_agreement,
        veto_on_reference_conflict=council_cfg.protocol.veto_on_reference_conflict,
    )
    scheduled_ids = [j.id for j in council_cfg.active_judges()]
    # Specialized judges (Jev) are reported next to the LLM judges but do not vote in the council.
    council_ids = [j.id for j in council_cfg.active_judges() if j.role != "specialized_judge"]
    council_verdicts = aggregate_council(
        consolidated,
        scheduled_judge_ids=council_ids,
        aggregation=council_cfg.protocol.council_aggregation,
    )
    write_jsonl(out_dir / "judge_consolidated.jsonl", consolidated)
    write_jsonl(out_dir / "council_verdicts.jsonl", council_verdicts)

    human_labels = read_jsonl(args.human_labels, HumanCalibrationRecord) if args.human_labels else None
    summary = summarize_council_evaluation(
        consolidated=consolidated,
        council_verdicts=council_verdicts,
        scheduled_judge_ids=scheduled_ids,
        council_judge_ids=council_ids,
        human_labels=human_labels,
        num_resamples=args.num_resamples,
    )
    (out_dir / "council_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved council evaluation summary to {out_dir / 'council_summary.json'}")


def cmd_error_table(args: argparse.Namespace) -> None:
    """Export Slide-18-style Markdown error-analysis tables with source, Direct, Pivot, English intermediate, and Council verdict."""
    direct_preds = {p.item_id: p for p in read_jsonl(args.direct_preds, PredictionRecord)}
    pivot_preds = {p.item_id: p for p in read_jsonl(args.pivot_preds, PredictionRecord)}
    verdicts = read_jsonl(args.council_verdicts, CouncilVerdictRecord)

    rows = []
    for v in verdicts:
        dp = direct_preds.get(v.item_id)
        pp = pivot_preds.get(v.item_id)
        if not dp or not pp:
            continue
        if args.filter_verdict and v.council_verdict != args.filter_verdict:
            continue
        rows.append((v, dp, pp))

    lines = [
        f"# Qualitative Error Analysis Candidates (`{args.filter_verdict or 'all'}`)",
        "",
        "| Item ID | Source | Reference | Direct Output | English Pivot Intermediate | Pivot Output | Council Verdict | Judge Votes |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for v, dp, pp in rows[: args.max_rows]:
        esc = lambda s: (s or "").replace("|", "\\|").replace("\n", " ")
        votes_str = ", ".join(f"{k}:{val}" for k, val in v.judge_votes.items())
        lines.append(
            f"| `{v.item_id}` | {esc(dp.source)} | {esc(dp.reference)} | {esc(dp.hypothesis)} "
            f"| {esc(pp.pivot_english)} | {esc(pp.hypothesis)} | **{v.council_verdict}** | `{votes_str}` |"
        )

    out = Path(args.output_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows[: args.max_rows])} error-analysis rows to {out}")


def cmd_graph_translate(args: argparse.Namespace) -> None:
    from mtbench.graph_mt import run_facts_as_graph_translation

    pair = load_pair_config(args.pair_config)
    src_lang, tgt_lang = pair.resolve_direction(args.direction)
    items = read_jsonl(args.input_jsonl, ParallelItem)
    if args.limit:
        items = items[: args.limit]
    out_path = run_facts_as_graph_translation(
        items=items,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        direction_id=args.direction,
        model_name=args.model_name,
        output_dir=args.output_dir,
        backend=args.backend,
        also_run_plain_baseline=not args.skip_plain_baseline,
    )
    print(f"Saved Facts-as-a-Graph predictions to {out_path}")


def cmd_comet(args: argparse.Namespace) -> None:
    from mtbench.comet_score import score_comet_paired

    rep = score_comet_paired(
        system_a_jsonl=args.system_a,
        system_b_jsonl=args.system_b,
        output_json=args.output_json,
        model_name=args.model_name,
        batch_size=args.batch_size,
        num_resamples=args.num_resamples,
    )
    print(json.dumps(rep, indent=2))


def cmd_make_calibration_sheet(args: argparse.Namespace) -> None:
    """Generate a blind A/B calibration sheet and save the hidden A/B key separately (Blackboard rule)."""
    from mtbench.judge import balanced_display_map

    direct_preds = {p.item_id: p for p in read_jsonl(args.direct_preds, PredictionRecord)}
    pivot_preds = {p.item_id: p for p in read_jsonl(args.pivot_preds, PredictionRecord)}
    item_ids = json.loads(Path(args.sample_ids).read_text(encoding="utf-8"))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hidden_key: dict[str, dict[str, str]] = {}
    blind_rows: list[dict[str, Any]] = []
    md_lines = [
        f"# Blind Bilingual Calibration Sheet (`{args.direction}`)",
        "",
        "Instructions: Judge **A vs. B** strictly from the **Source** first (`A`, `B`, `tie`, or `review`). "
        "System identities are hidden in `ab_mapping_HIDDEN.json` until all judgments are recorded.",
        "",
    ]

    for idx, iid in enumerate(item_ids, start=1):
        dp = direct_preds.get(iid)
        pp = pivot_preds.get(iid)
        if not dp or not pp:
            continue
        dmap = balanced_display_map(iid, seed=args.seed)
        cand_by_route = {"direct": dp.hypothesis, "pivot": pp.hypothesis}
        cand_a = cand_by_route[dmap["A"]]
        cand_b = cand_by_route[dmap["B"]]
        hidden_key[iid] = dict(dmap)
        blind_rows.append(
            {
                "item_id": iid,
                "cluster_id": dp.cluster_id,
                "direction": args.direction,
                "source": dp.source,
                "candidate_A": cand_a,
                "candidate_B": cand_b,
                "reference_REVEAL_AFTER_SOURCE_DECISION": dp.reference,
                "source_decision": "",
                "reference_decision": "",
                "reference_conflict": False,
                "evidence": "",
            }
        )
        md_lines.extend(
            [
                f"## {idx}. `{iid}`",
                f"- **Source:** {dp.source}",
                f"- **Candidate A:** {cand_a}",
                f"- **Candidate B:** {cand_b}",
                f"- **Decision (`A` / `B` / `tie` / `review`):** ",
                f"- **Evidence:** ",
                "",
            ]
        )

    (out_dir / f"ab_mapping_{args.direction}_HIDDEN.json").write_text(
        json.dumps(hidden_key, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / f"blind_sheet_{args.direction}.json").write_text(
        json.dumps(blind_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / f"blind_sheet_{args.direction}.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {len(blind_rows)} blind calibration items to {out_dir}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mtbench", description="Project 4 Rare-Pair MT Evaluation Harness")
    sub = p.add_subparsers(dest="command", required=True)

    p_data = sub.add_parser("prepare-data", help="Prepare FLORES-200 + license-clean OPUS adapter splits")
    p_data.add_argument("--pair-config", default="configs/pair_tr_ka.yaml")
    p_data.add_argument("--data-dir", default="data/processed")
    p_data.add_argument("--manifests-dir", default="data/manifests")
    p_data.add_argument("--flores-dir", default=None, help="Optional local extracted flores200_dataset dir")
    p_data.add_argument("--use-hf-flores", action="store_true", help="Load FLORES from Hugging Face instead of official Meta tarball")
    p_data.add_argument("--skip-opus", action="store_true")
    p_data.set_defaults(func=cmd_prepare_data)

    p_tr = sub.add_parser("translate", help="Run Direct, English-Pivot, or LoRA-Adapted translation")
    p_tr.add_argument("--pair-config", default="configs/pair_tr_ka.yaml")
    p_tr.add_argument("--input-jsonl", required=True)
    p_tr.add_argument("--direction", required=True)
    p_tr.add_argument("--route", choices=["direct", "pivot", "adapted_direct"], required=True)
    p_tr.add_argument("--system-id", required=True)
    p_tr.add_argument("--model-id", default="facebook/nllb-200-distilled-600M")
    p_tr.add_argument("--backbone-kind", choices=["madlad", "nllb"], default="nllb")
    p_tr.add_argument("--adapter-path", default=None)
    p_tr.add_argument("--output-dir", required=True)
    p_tr.add_argument("--num-beams", type=int, default=4)
    p_tr.add_argument("--max-new-tokens", type=int, default=256)
    p_tr.add_argument("--batch-size", type=int, default=16)
    p_tr.add_argument("--limit", type=int, default=None)
    p_tr.add_argument("--frozen", action="store_true")
    p_tr.set_defaults(func=cmd_translate)

    p_lora = sub.add_parser("train-lora", help="Train FARABI-style bidirectional LoRA adapter")
    p_lora.add_argument("--pair-config", default="configs/pair_tr_ka.yaml")
    p_lora.add_argument("--train-jsonl", default="data/processed/adapter/adapter_train.jsonl")
    p_lora.add_argument("--dev-jsonl", default="data/processed/adapter/adapter_dev.jsonl")
    p_lora.add_argument("--output-dir", default="checkpoints/nllb600m_farabi_lora")
    p_lora.add_argument("--model-id", default="facebook/nllb-200-distilled-600M")
    p_lora.add_argument("--backbone-kind", choices=["madlad", "nllb"], default="nllb")
    p_lora.add_argument("--lora-r", type=int, default=16)
    p_lora.add_argument("--epochs", type=float, default=2.0)
    p_lora.add_argument("--learning-rate", type=float, default=2e-4)
    p_lora.add_argument("--batch-size", type=int, default=16)
    p_lora.add_argument("--grad-accum-steps", type=int, default=2)
    p_lora.add_argument("--max-train-samples", type=int, default=None)
    p_lora.add_argument("--full-finetune", action="store_true", help="Train every weight instead of a LoRA adapter")
    p_lora.set_defaults(func=cmd_train_lora)

    p_sc = sub.add_parser("score", help="Compute BLEU/chrF++/Slide-18 audit + cluster paired bootstrap CIs")
    p_sc.add_argument("--pair-config", default="configs/pair_tr_ka.yaml")
    p_sc.add_argument("--scoring-config", default="configs/scoring.yaml")
    p_sc.add_argument("--direction", required=True)
    p_sc.add_argument("--system-a", required=True)
    p_sc.add_argument("--system-b", required=True)
    p_sc.add_argument("--output-json", required=True)
    p_sc.add_argument("--num-resamples", type=int, default=10000)
    p_sc.set_defaults(func=cmd_score)

    p_jd = sub.add_parser("judge", help="Run 3-round Judge Council + Jev and compute Kappa/CIs")
    p_jd.add_argument("--pair-config", default="configs/pair_tr_ka.yaml")
    p_jd.add_argument("--judge-config", default="configs/judge_council.yaml")
    p_jd.add_argument("--direction", required=True)
    p_jd.add_argument("--direct-preds", required=True)
    p_jd.add_argument("--pivot-preds", required=True)
    p_jd.add_argument("--sample-ids", default=None)
    p_jd.add_argument("--output-dir", required=True)
    p_jd.add_argument("--only-judge", default=None)
    p_jd.add_argument("--aggregate-only", action="store_true")
    p_jd.add_argument("--human-labels", default=None)
    p_jd.add_argument("--num-resamples", type=int, default=10000)
    p_jd.set_defaults(func=cmd_judge)

    p_err = sub.add_parser("error-table", help="Export Slide-18 qualitative error analysis Markdown table")
    p_err.add_argument("--direct-preds", required=True)
    p_err.add_argument("--pivot-preds", required=True)
    p_err.add_argument("--council-verdicts", required=True)
    p_err.add_argument("--output-md", required=True)
    p_err.add_argument("--filter-verdict", default=None)
    p_err.add_argument("--max-rows", type=int, default=40)
    p_err.set_defaults(func=cmd_error_table)

    p_gr = sub.add_parser("graph-translate", help="Bonus #5: Facts-as-a-Graph pre-extraction translation")
    p_gr.add_argument("--pair-config", default="configs/pair_tr_ka.yaml")
    p_gr.add_argument("--input-jsonl", required=True)
    p_gr.add_argument("--direction", required=True)
    p_gr.add_argument("--backend", choices=["gemini", "openai_compat"], default="openai_compat")
    p_gr.add_argument("--model-name", default="Qwen/Qwen3-14B")
    p_gr.add_argument("--output-dir", required=True)
    p_gr.add_argument("--limit", type=int, default=50)
    p_gr.add_argument("--skip-plain-baseline", action="store_true")
    p_gr.set_defaults(func=cmd_graph_translate)

    p_cm = sub.add_parser("comet", help="Compute Unbabel COMET + clustered paired bootstrap 95%% CIs")
    p_cm.add_argument("--system-a", required=True)
    p_cm.add_argument("--system-b", required=True)
    p_cm.add_argument("--output-json", required=True)
    p_cm.add_argument("--model-name", default="Unbabel/wmt22-comet-da")
    p_cm.add_argument("--batch-size", type=int, default=32)
    p_cm.add_argument("--num-resamples", type=int, default=10000)
    p_cm.set_defaults(func=cmd_comet)

    p_cal = sub.add_parser("make-calibration-sheet", help="Create blind A/B sheet + hidden mapping key")
    p_cal.add_argument("--direction", required=True)
    p_cal.add_argument("--direct-preds", required=True)
    p_cal.add_argument("--pivot-preds", required=True)
    p_cal.add_argument("--sample-ids", required=True)
    p_cal.add_argument("--output-dir", required=True)
    p_cal.add_argument("--seed", type=int, default=20261209)
    p_cal.set_defaults(func=cmd_make_calibration_sheet)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
