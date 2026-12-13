from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import re
from collections import Counter
from pathlib import Path
from typing import Any, Literal, Protocol, Sequence

import httpx
import numpy as np
from tqdm import tqdm

from mtbench.config import JudgeCouncilConfig, JudgeSpec, LanguageSpec
from mtbench.metrics import bootstrap_kappa_ci, bootstrap_verdict_rates, compute_kappa_report, compute_position_bias
from mtbench.schemas import (
    CanonicalLabel,
    CouncilVerdictRecord,
    DisplayLabel,
    HumanCalibrationRecord,
    JudgeConsolidatedRecord,
    JudgeRoundRecord,
    PredictionRecord,
    ReferenceStatus,
    append_jsonl,
    read_jsonl,
    write_jsonl,
)

BLIND_RUBRIC_PROMPT = """You are an expert bilingual machine translation evaluator.
Evaluate two anonymous translations (Candidate A and Candidate B) from {src_name} into {tgt_name}.
System identities are hidden and no reference is shown.

Step 1 — Read the original {src_name} source carefully. Briefly note the key participants (who), actions (did what to whom), tense/evidentiality/formality, and concrete details.
Step 2 — Compare Candidate A and Candidate B strictly against the source for adequacy, target-language fluency ({tgt_name}), absence of source-language copying, and preservation of facts/roles/formality.
Step 3 — Choose ONE ordering label:
- "A": Candidate A is meaningfully better than Candidate B.
- "B": Candidate B is meaningfully better than Candidate A.
- "tie": Both candidates are of comparable quality (supported by evidence).
- "review": Evidence is insufficient or you have low confidence; escalate to a bilingual human reviewer.

Source ({src_name}):
{source}

Candidate A ({tgt_name}):
{cand_a}

Candidate B ({tgt_name}):
{cand_b}

Return STRICT JSON only with keys:
{{"evidence": "<1-3 concise sentences>", "choice": "A" | "B" | "tie" | "review"}}"""

REFERENCE_RUBRIC_PROMPT = """You are an expert bilingual machine translation evaluator performing Round 3 (reference verification).
Read the original {src_name} source, the human {tgt_name} reference, and the two candidate translations (A and B).
Your previous source-based decision is hidden on purpose.

Check the human reference against the original source and both candidates, and classify the reference relationship:
- "corroborates": The reference is consistent with the source and clearly supports one candidate (or confirms equivalence) without contradicting the source.
- "acceptable_alternative": Both candidates and the reference reflect valid alternative translations of the source (e.g., acceptable synonymy or phrasing) with no factual conflict.
- "material_conflict": The reference reveals a concrete factual error, omitted detail, role swap, wrong entity, or ambiguity conflict that warrants bilingual human review.

Source ({src_name}):
{source}

Human Reference ({tgt_name}):
{reference}

Candidate A ({tgt_name}):
{cand_a}

Candidate B ({tgt_name}):
{cand_b}

Return STRICT JSON only with keys:
{{"evidence": "<1-3 concise sentences>", "reference_status": "corroborates" | "acceptable_alternative" | "material_conflict"}}"""


def balanced_display_map(item_id: str, seed: int) -> dict[Literal["A", "B"], Literal["direct", "pivot"]]:
    """Deterministically balance whether direct or pivot appears as Candidate A in Round 1."""
    h = sum(ord(ch) * (i + 1) for i, ch in enumerate(item_id)) + seed
    if h % 2 == 0:
        return {"A": "direct", "B": "pivot"}
    return {"A": "pivot", "B": "direct"}


def swap_display_map(
    dmap: dict[Literal["A", "B"], Literal["direct", "pivot"]]
) -> dict[Literal["A", "B"], Literal["direct", "pivot"]]:
    return {"A": dmap["B"], "B": dmap["A"]}


def display_to_canonical(
    label: DisplayLabel | None,
    display_map: dict[Literal["A", "B"], Literal["direct", "pivot"]],
) -> CanonicalLabel | None:
    if label is None:
        return None
    if label in ("A", "B"):
        return display_map[label]
    return label


def normalize_display_label(raw: Any) -> DisplayLabel:
    val = str(raw).strip()
    low = val.lower()
    if low in ("a", "candidate a", "translation a"):
        return "A"
    if low in ("b", "candidate b", "translation b"):
        return "B"
    if low == "tie":
        return "tie"
    if low == "review":
        return "review"
    raise ValueError(f"Invalid display choice: {raw!r}")


def normalize_reference_status(raw: Any) -> ReferenceStatus:
    low = str(raw).strip().lower().replace(" ", "_").replace("-", "_")
    if low in ("corroborates", "acceptable_alternative", "material_conflict"):
        return low  # type: ignore[return-value]
    return "unknown"


def parse_json_payload(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    # Strip markdown fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if brace_match:
            text = brace_match.group(0)
    return json.loads(text)


class JudgeBackend(Protocol):
    def judge_blind(
        self,
        src_name: str,
        tgt_name: str,
        source: str,
        cand_a: str,
        cand_b: str,
    ) -> dict[str, Any]: ...

    def judge_reference(
        self,
        src_name: str,
        tgt_name: str,
        source: str,
        reference: str,
        cand_a: str,
        cand_b: str,
    ) -> dict[str, Any]: ...


class JevJudgeBackend:
    """TypeSafe Jev System-One judge (typesafe-sdk >= 0.7, Choice primitive).

    Jev returns a calibrated distribution over the options instead of free text. "review" is not
    offered as an option (the docs advise against catch-all options); it is produced by abstention
    when the top probability is below ``confidence_abstention_threshold``. The raw distribution is
    stored so the threshold can be re-applied offline.
    """

    BLIND_CRITERIA = {
        "A": "Translation A conveys the source more faithfully and fluently than Translation B "
        "(participants, actions, facts, numbers, names, register), and is written in the target language.",
        "B": "Translation B conveys the source more faithfully and fluently than Translation A "
        "(participants, actions, facts, numbers, names, register), and is written in the target language.",
        "tie": "Neither translation is meaningfully better: both are equally correct or share comparable errors.",
    }
    REFERENCE_CRITERIA = {
        "corroborates": "The human reference agrees with the source and supports one candidate over the other "
        "(or confirms they are equivalent).",
        "acceptable_alternative": "The reference and both candidates are valid alternative renderings of the source "
        "with no factual conflict.",
        "material_conflict": "Comparing with the reference reveals a concrete factual error, omission, role swap, "
        "wrong entity or ambiguity that a bilingual human should review.",
    }

    def __init__(self, spec: JudgeSpec) -> None:
        from typesafe_sdk import Choice, TypeSafeClient

        if not os.environ.get("TYPESAFE_API_KEY"):
            raise RuntimeError("TYPESAFE_API_KEY environment variable is required for JevJudgeBackend.")
        self.spec = spec
        self.Choice = Choice
        self.client = TypeSafeClient()

    def _ask(self, state: dict[str, str], instructions: str, criteria: dict[str, str]) -> tuple[str, dict[str, float], float, str]:
        resp = self.client.system_one(
            state=state,
            questions={"verdict": self.Choice(instructions=instructions, criteria=criteria)},
            model=self.spec.model,
        )
        ans = resp.answers["verdict"]
        probs = {str(k): float(v) for k, v in (ans.probabilities or {}).items()}
        p_max = max(probs.values()) if probs else float(ans.confidence or 0.0)
        raw = json.dumps({"model": resp.model, "choice": ans.choice, "confidence": ans.confidence, "probabilities": probs})
        return str(ans.choice), probs, p_max, raw

    def judge_blind(
        self, src_name: str, tgt_name: str, source: str, cand_a: str, cand_b: str
    ) -> dict[str, Any]:
        state = {
            "task": f"Machine translation from {src_name} into {tgt_name}. System identities are hidden.",
            f"source_{src_name.lower()}": source,
            f"translation_A_{tgt_name.lower()}": cand_a,
            f"translation_B_{tgt_name.lower()}": cand_b,
        }
        instructions = (
            f"Compare the two {tgt_name} translations against the {src_name} source. Which translation is better "
            "overall in adequacy (who did what to whom, facts, numbers, names, tense, register) and fluency, "
            f"and is actually written in {tgt_name}?"
        )
        choice, probs, p_max, raw = self._ask(state, instructions, self.BLIND_CRITERIA)
        threshold = self.spec.confidence_abstention_threshold
        final_choice = "review" if (threshold is not None and p_max < threshold) else choice
        return {
            "choice": final_choice,
            "evidence": f"jev p_max={p_max:.3f} raw_choice={choice} probs={probs}",
            "probabilities": probs,
            "confidence": p_max,
            "raw_response": raw,
        }

    def judge_reference(
        self, src_name: str, tgt_name: str, source: str, reference: str, cand_a: str, cand_b: str
    ) -> dict[str, Any]:
        state = {
            "task": f"Round 3 reference check for machine translation from {src_name} into {tgt_name}.",
            f"source_{src_name.lower()}": source,
            f"human_reference_{tgt_name.lower()}": reference,
            f"translation_A_{tgt_name.lower()}": cand_a,
            f"translation_B_{tgt_name.lower()}": cand_b,
        }
        instructions = (
            "Read the source, the human reference and both candidate translations. How does the human reference "
            "relate to the candidates?"
        )
        status, probs, p_max, raw = self._ask(state, instructions, self.REFERENCE_CRITERIA)
        return {
            "reference_status": status,
            "evidence": f"jev p_max={p_max:.3f} probs={probs}",
            "probabilities": probs,
            "confidence": p_max,
            "raw_response": raw,
        }


class GeminiJudgeBackend:
    """Google Gemini API backend (fresh stateless request per round)."""

    def __init__(self, spec: JudgeSpec) -> None:
        from google import genai
        from google.genai import types

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY environment variable is required for GeminiJudgeBackend.")
        self.spec = spec
        self.client = genai.Client(api_key=api_key)
        self.types = types

    def _call(self, prompt: str) -> str:
        # Back off on rate limits / transient server errors / empty bodies instead of logging an error round.
        delay = 10.0
        for attempt in range(8):
            try:
                resp = self.client.models.generate_content(
                    model=self.spec.model,
                    contents=prompt,
                    config=self.types.GenerateContentConfig(
                        temperature=self.spec.temperature,
                        response_mime_type="application/json",
                    ),
                )
                if resp.text:
                    return resp.text
                err: Exception = RuntimeError("empty response")
            except Exception as exc:
                msg = str(exc)
                if not any(code in msg for code in ("429", "500", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                    raise
                err = exc
            if attempt == 7:
                raise err
            time.sleep(delay)
            delay = min(delay * 2, 300.0)
        return ""

    def judge_blind(
        self, src_name: str, tgt_name: str, source: str, cand_a: str, cand_b: str
    ) -> dict[str, Any]:
        prompt = BLIND_RUBRIC_PROMPT.format(
            src_name=src_name, tgt_name=tgt_name, source=source, cand_a=cand_a, cand_b=cand_b
        )
        raw = self._call(prompt)
        parsed = parse_json_payload(raw)
        return {
            "choice": parsed["choice"],
            "evidence": str(parsed.get("evidence", "")),
            "probabilities": None,
            "confidence": None,
            "raw_response": raw,
        }

    def judge_reference(
        self, src_name: str, tgt_name: str, source: str, reference: str, cand_a: str, cand_b: str
    ) -> dict[str, Any]:
        prompt = REFERENCE_RUBRIC_PROMPT.format(
            src_name=src_name,
            tgt_name=tgt_name,
            source=source,
            reference=reference,
            cand_a=cand_a,
            cand_b=cand_b,
        )
        raw = self._call(prompt)
        parsed = parse_json_payload(raw)
        return {
            "reference_status": parsed["reference_status"],
            "evidence": str(parsed.get("evidence", "")),
            "probabilities": None,
            "confidence": None,
            "raw_response": raw,
        }


class OpenAICompatJudgeBackend:
    """OpenAI-compatible backend for Colab vLLM open-weight judges (Qwen3-14B, Mistral-Small-24B)."""

    def __init__(self, spec: JudgeSpec, base_url: str | None = None, api_key: str | None = None) -> None:
        self.spec = spec
        self.base_url = (base_url or os.environ.get("VLLM_BASE_URL") or "").rstrip("/")
        self.api_key = api_key or os.environ.get("VLLM_API_KEY") or "EMPTY"
        if not self.base_url:
            raise RuntimeError("VLLM_BASE_URL is required for OpenAICompatJudgeBackend.")
        self.http = httpx.Client(timeout=120.0)

    def _call(self, prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": self.spec.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.spec.temperature,
            "max_tokens": 256,
        }
        payload.update(self.spec.extra_body)
        resp = self.http.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"])

    def judge_blind(
        self, src_name: str, tgt_name: str, source: str, cand_a: str, cand_b: str
    ) -> dict[str, Any]:
        prompt = BLIND_RUBRIC_PROMPT.format(
            src_name=src_name, tgt_name=tgt_name, source=source, cand_a=cand_a, cand_b=cand_b
        )
        raw = self._call(prompt)
        parsed = parse_json_payload(raw)
        return {
            "choice": parsed["choice"],
            "evidence": str(parsed.get("evidence", "")),
            "probabilities": None,
            "confidence": None,
            "raw_response": raw,
        }

    def judge_reference(
        self, src_name: str, tgt_name: str, source: str, reference: str, cand_a: str, cand_b: str
    ) -> dict[str, Any]:
        prompt = REFERENCE_RUBRIC_PROMPT.format(
            src_name=src_name,
            tgt_name=tgt_name,
            source=source,
            reference=reference,
            cand_a=cand_a,
            cand_b=cand_b,
        )
        raw = self._call(prompt)
        parsed = parse_json_payload(raw)
        return {
            "reference_status": parsed["reference_status"],
            "evidence": str(parsed.get("evidence", "")),
            "probabilities": None,
            "confidence": None,
            "raw_response": raw,
        }


def build_judge_backend(spec: JudgeSpec) -> JudgeBackend:
    if spec.backend == "jev":
        return JevJudgeBackend(spec)
    if spec.backend == "gemini":
        return GeminiJudgeBackend(spec)
    if spec.backend == "openai_compat":
        return OpenAICompatJudgeBackend(spec)
    raise ValueError(f"Unsupported judge backend: {spec.backend}")


def run_three_round_judge(
    direct_preds: Sequence[PredictionRecord],
    pivot_preds: Sequence[PredictionRecord],
    src_lang: LanguageSpec,
    tgt_lang: LanguageSpec,
    judge_spec: JudgeSpec,
    backend: JudgeBackend,
    output_rounds_path: str | Path,
    seed: int = 20261209,
) -> list[JudgeRoundRecord]:
    """Execute Slide-15 3-round blind -> fresh swap -> reference protocol with JSONL resume support."""
    pivot_by_id = {p.item_id: p for p in pivot_preds}
    out_path = Path(output_rounds_path)

    existing_keys: set[tuple[str, str, str]] = set()
    all_records: list[JudgeRoundRecord] = []
    if out_path.exists():
        all_records = read_jsonl(out_path, JudgeRoundRecord)
        for rec in all_records:
            if rec.error is None:
                existing_keys.add((rec.item_id, rec.judge_id, rec.round_name))

    def _one(dp: PredictionRecord, round_name: str, dmap: dict) -> JudgeRoundRecord:
        pp = pivot_by_id[dp.item_id]
        cand_by_route = {"direct": dp.hypothesis, "pivot": pp.hypothesis}
        cand_a = cand_by_route[dmap["A"]]
        cand_b = cand_by_route[dmap["B"]]
        try:
            if round_name in ("blind", "swap"):
                res = backend.judge_blind(src_lang.name, tgt_lang.name, dp.source, cand_a, cand_b)
                raw_choice: DisplayLabel = normalize_display_label(res["choice"])
                return JudgeRoundRecord(
                    item_id=dp.item_id,
                    cluster_id=dp.cluster_id,
                    direction=dp.direction,
                    judge_id=judge_spec.id,
                    judge_model=judge_spec.model,
                    round_name=round_name,  # type: ignore[arg-type]
                    display_map=dmap,
                    raw_display_label=raw_choice,
                    canonical_label=display_to_canonical(raw_choice, dmap),
                    evidence=str(res.get("evidence", "")),
                    probabilities=res.get("probabilities"),
                    confidence=res.get("confidence"),
                    raw_response=str(res.get("raw_response", "")),
                )
            res = backend.judge_reference(src_lang.name, tgt_lang.name, dp.source, dp.reference, cand_a, cand_b)
            ref_status: ReferenceStatus = normalize_reference_status(res["reference_status"])
            return JudgeRoundRecord(
                item_id=dp.item_id,
                cluster_id=dp.cluster_id,
                direction=dp.direction,
                judge_id=judge_spec.id,
                judge_model=judge_spec.model,
                round_name="reference",
                display_map=dmap,
                reference_status=ref_status,
                evidence=str(res.get("evidence", "")),
                probabilities=res.get("probabilities"),
                confidence=res.get("confidence"),
                raw_response=str(res.get("raw_response", "")),
            )
        except Exception as exc:
            return JudgeRoundRecord(
                item_id=dp.item_id,
                cluster_id=dp.cluster_id,
                direction=dp.direction,
                judge_id=judge_spec.id,
                judge_model=judge_spec.model,
                round_name=round_name,  # type: ignore[arg-type]
                display_map=dmap,
                error=str(exc),
            )

    # Every round is an independent, stateless request ("fresh session"), so rounds can run
    # concurrently against a local vLLM server. Default 1 keeps API judges sequential.
    tasks = []
    for dp in direct_preds:
        r1_map = balanced_display_map(dp.item_id, seed)
        r2_map = swap_display_map(r1_map)
        for round_name, dmap in [("blind", r1_map), ("swap", r2_map), ("reference", r1_map)]:
            if (dp.item_id, judge_spec.id, round_name) not in existing_keys:
                tasks.append((dp, round_name, dmap))

    workers = max(1, int(os.environ.get("MTBENCH_JUDGE_CONCURRENCY", "1")))
    lock = threading.Lock()
    desc = f"Judge {judge_spec.id} ({src_lang.iso_639_1}->{tgt_lang.iso_639_1})"
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_one, *t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=desc):
            rec = fut.result()
            with lock:
                append_jsonl(out_path, rec)
                all_records.append(rec)

    return all_records


def consolidate_judge_rounds(
    rounds: Sequence[JudgeRoundRecord],
    require_swap_agreement: bool = True,
    veto_on_reference_conflict: bool = True,
) -> list[JudgeConsolidatedRecord]:
    """Apply Slide-15 consolidation rules per (item_id, judge_id): swap consistency + R3 conflict veto."""
    grouped: dict[tuple[str, str], dict[str, JudgeRoundRecord]] = {}
    for rec in rounds:
        key = (rec.item_id, rec.judge_id)
        grouped.setdefault(key, {})[rec.round_name] = rec

    consolidated: list[JudgeConsolidatedRecord] = []
    for (item_id, judge_id), by_round in sorted(grouped.items()):
        r1 = by_round.get("blind")
        r2 = by_round.get("swap")
        r3 = by_round.get("reference")
        ref_rec = r1 or r2 or r3
        assert ref_rec is not None

        if not r1 or not r2 or r1.error or r2.error or r1.canonical_label is None or r2.canonical_label is None:
            consolidated.append(
                JudgeConsolidatedRecord(
                    item_id=item_id,
                    cluster_id=ref_rec.cluster_id,
                    direction=ref_rec.direction,
                    judge_id=judge_id,
                    r1_display_label=r1.raw_display_label if r1 else None,
                    r2_display_label=r2.raw_display_label if r2 else None,
                    r1_canonical=r1.canonical_label if r1 else None,
                    r2_canonical=r2.canonical_label if r2 else None,
                    r3_reference_status=r3.reference_status if r3 else None,
                    swap_consistent=False,
                    final_vote=None,
                    missing_reason="missing_or_errored_round",
                )
            )
            continue

        swap_consistent = r1.canonical_label == r2.canonical_label
        r3_status = r3.reference_status if (r3 and not r3.error) else None
        confs = [c for c in (r1.confidence, r2.confidence) if c is not None]
        mean_conf = float(np.mean(confs)) if confs else None

        if require_swap_agreement and not swap_consistent:
            final_vote: CanonicalLabel = "review"
        elif veto_on_reference_conflict and r3_status == "material_conflict":
            final_vote = "review"
        elif veto_on_reference_conflict and r3_status is None:
            # Round 3 missing, errored or unparsable: the reference check never happened, so the
            # vote is not confirmed and goes to human review (Slide 15: flag what you cannot check).
            final_vote = "review"
        else:
            final_vote = r1.canonical_label

        consolidated.append(
            JudgeConsolidatedRecord(
                item_id=item_id,
                cluster_id=ref_rec.cluster_id,
                direction=ref_rec.direction,
                judge_id=judge_id,
                r1_display_label=r1.raw_display_label,
                r2_display_label=r2.raw_display_label,
                r1_canonical=r1.canonical_label,
                r2_canonical=r2.canonical_label,
                r3_reference_status=r3_status,
                swap_consistent=swap_consistent,
                final_vote=final_vote,
                confidence=mean_conf,
            )
        )

    return consolidated


def aggregate_council(
    consolidated: Sequence[JudgeConsolidatedRecord],
    scheduled_judge_ids: Sequence[str],
    aggregation: Literal["strict_majority", "plurality"] = "strict_majority",
) -> list[CouncilVerdictRecord]:
    """Aggregate per-judge consolidated votes into a Multi-Model Judge Council verdict."""
    by_item: dict[str, list[JudgeConsolidatedRecord]] = {}
    for rec in consolidated:
        by_item.setdefault(rec.item_id, []).append(rec)

    n_scheduled = len(scheduled_judge_ids)
    majority_threshold = (n_scheduled // 2) + 1
    out: list[CouncilVerdictRecord] = []

    for item_id, recs in sorted(by_item.items()):
        rec_map = {r.judge_id: r for r in recs}
        votes: dict[str, CanonicalLabel | None] = {
            jid: (rec_map[jid].final_vote if jid in rec_map else None) for jid in scheduled_judge_ids
        }
        substantive = [v for v in votes.values() if v in ("direct", "pivot", "tie")]
        counts = Counter(substantive)

        verdict: CanonicalLabel = "review"
        if counts:
            top_label, top_count = counts.most_common(1)[0]
            if aggregation == "strict_majority":
                if top_count >= majority_threshold:
                    verdict = top_label  # type: ignore[assignment]
            else:
                # Plurality without ties
                top_two = counts.most_common(2)
                if len(top_two) == 1 or top_two[0][1] > top_two[1][1]:
                    verdict = top_label  # type: ignore[assignment]

        non_missing = [v for v in votes.values() if v is not None]
        unanimous = len(non_missing) == n_scheduled and len(set(non_missing)) == 1
        sample_rec = recs[0]

        out.append(
            CouncilVerdictRecord(
                item_id=item_id,
                cluster_id=sample_rec.cluster_id,
                direction=sample_rec.direction,
                judge_votes=votes,
                council_verdict=verdict,
                unanimous=unanimous,
                substantive_votes=len(substantive),
                scheduled_judges=n_scheduled,
                needs_bilingual_review=(verdict == "review" or not unanimous),
            )
        )

    return out


def summarize_council_evaluation(
    consolidated: Sequence[JudgeConsolidatedRecord],
    council_verdicts: Sequence[CouncilVerdictRecord],
    scheduled_judge_ids: Sequence[str],
    human_labels: Sequence[HumanCalibrationRecord] | None = None,
    num_resamples: int = 10000,
    seed: int = 20261209,
    council_judge_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute swap-consistency kappas, position bias, pairwise judge kappas, human calibration, and bootstrap CIs."""
    by_judge: dict[str, list[JudgeConsolidatedRecord]] = {jid: [] for jid in scheduled_judge_ids}
    for rec in consolidated:
        if rec.judge_id in by_judge:
            by_judge[rec.judge_id].append(rec)

    per_judge_summary: dict[str, Any] = {}
    for jid, recs in by_judge.items():
        recs_sorted = sorted(recs, key=lambda r: r.item_id)
        swap_kappa = compute_kappa_report(
            [r.r1_canonical for r in recs_sorted],
            [r.r2_canonical for r in recs_sorted],
        )
        pos_bias = compute_position_bias(recs_sorted)
        voted = [r for r in recs_sorted if r.final_vote is not None]
        per_judge_summary[jid] = {
            "n_items_with_vote": len(voted),
            "swap_consistency_kappa": swap_kappa,
            "position_bias": pos_bias,
            "final_vote_counts": dict(Counter(r.final_vote for r in recs_sorted)),
            # The judge on its own (main-judge view): direct/pivot/tie/review rates with clustered CIs.
            "bootstrap": bootstrap_verdict_rates(
                [r.final_vote for r in voted], [r.cluster_id for r in voted],
                num_resamples=num_resamples, seed=seed,
            ) if voted else None,
        }

    # Pairwise inter-judge Cohen's Kappa matrix
    item_ids = [c.item_id for c in council_verdicts]
    vote_lookup = {
        jid: {r.item_id: r.final_vote for r in recs} for jid, recs in by_judge.items()
    }
    pairwise_kappa: dict[str, dict[str, Any]] = {}
    for i, j1 in enumerate(scheduled_judge_ids):
        for j2 in scheduled_judge_ids[i + 1 :]:
            v1 = [vote_lookup[j1].get(iid) for iid in item_ids]
            v2 = [vote_lookup[j2].get(iid) for iid in item_ids]
            pairwise_kappa[f"{j1}__vs__{j2}"] = compute_kappa_report(v1, v2)

    council_boot = bootstrap_verdict_rates(
        [c.council_verdict for c in council_verdicts],
        [c.cluster_id for c in council_verdicts],
        num_resamples=num_resamples,
        seed=seed,
    )

    human_cal: dict[str, Any] | None = None
    if human_labels:
        h_by_id = {h.item_id: h for h in human_labels}
        shared_ids = [iid for iid in item_ids if iid in h_by_id]
        h_source = [h_by_id[iid].source_decision for iid in shared_ids]
        council_by_id = {c.item_id: c.council_verdict for c in council_verdicts}
        h_clusters = [h_by_id[iid].cluster_id for iid in shared_ids]

        def with_ci(votes: list[str | None]) -> dict[str, Any]:
            rep = compute_kappa_report(votes, h_source)
            rep["clustered_bootstrap_ci"] = bootstrap_kappa_ci(
                votes, h_source, h_clusters, num_resamples=num_resamples, seed=seed
            )
            return rep

        human_cal = {
            "n_shared": len(shared_ids),
            "council_vs_human_source": with_ci([council_by_id[iid] for iid in shared_ids]),
            "per_judge_vs_human_source": {
                jid: with_ci([vote_lookup[jid].get(iid) for iid in shared_ids]) for jid in scheduled_judge_ids
            },
        }

    return {
        "n_items": len(council_verdicts),
        "scheduled_judges": list(scheduled_judge_ids),
        "council_judges": list(council_judge_ids or scheduled_judge_ids),
        "per_judge": per_judge_summary,
        "pairwise_judge_kappa": pairwise_kappa,
        "council_bootstrap": council_boot,
        "human_calibration": human_cal,
    }
