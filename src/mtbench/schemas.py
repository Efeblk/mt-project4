from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field

CanonicalLabel = Literal["direct", "pivot", "tie", "review"]
DisplayLabel = Literal["A", "B", "tie", "review"]
ReferenceStatus = Literal["corroborates", "acceptable_alternative", "material_conflict", "unknown"]

T = TypeVar("T", bound=BaseModel)


class ParallelItem(BaseModel):
    item_id: str
    split: str
    cluster_id: str
    domain: str = "general"
    source_lang: str
    target_lang: str
    source: str
    reference: str
    english_ref: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PredictionRecord(BaseModel):
    item_id: str
    cluster_id: str
    direction: str
    route: Literal["direct", "pivot", "adapted_direct", "llm_direct", "llm_pivot"]
    system_id: str
    source: str
    reference: str
    hypothesis: str
    pivot_english: str | None = None
    latency_ms: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class JudgeRoundRecord(BaseModel):
    item_id: str
    cluster_id: str
    direction: str
    judge_id: str
    judge_model: str
    round_name: Literal["blind", "swap", "reference"]
    display_map: dict[Literal["A", "B"], Literal["direct", "pivot"]]
    raw_display_label: DisplayLabel | None = None
    canonical_label: CanonicalLabel | None = None
    reference_status: ReferenceStatus | None = None
    evidence: str = ""
    probabilities: dict[str, float] | None = None
    confidence: float | None = None
    raw_response: str = ""
    error: str | None = None


class JudgeConsolidatedRecord(BaseModel):
    item_id: str
    cluster_id: str
    direction: str
    judge_id: str
    r1_display_label: DisplayLabel | None = None
    r2_display_label: DisplayLabel | None = None
    r1_canonical: CanonicalLabel | None = None
    r2_canonical: CanonicalLabel | None = None
    r3_reference_status: ReferenceStatus | None = None
    swap_consistent: bool
    final_vote: CanonicalLabel | None = None
    confidence: float | None = None
    missing_reason: str | None = None


class CouncilVerdictRecord(BaseModel):
    item_id: str
    cluster_id: str
    direction: str
    judge_votes: dict[str, CanonicalLabel | None]
    council_verdict: CanonicalLabel
    unanimous: bool
    substantive_votes: int
    scheduled_judges: int
    needs_bilingual_review: bool


class HumanCalibrationRecord(BaseModel):
    item_id: str
    cluster_id: str
    direction: str
    reviewer_id: str
    source_decision: CanonicalLabel
    reference_decision: CanonicalLabel | None = None
    reference_conflict: bool = False
    evidence: str = ""
    notes: str = ""


def write_jsonl(path: str | Path, records: list[BaseModel]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")


def append_jsonl(path: str | Path, record: BaseModel) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(record.model_dump_json() + "\n")


def read_jsonl(path: str | Path, model_cls: type[T]) -> list[T]:
    items: list[T] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                items.append(model_cls.model_validate_json(stripped))
            except Exception as exc:
                raise ValueError(f"Failed parsing {path}:{line_no}: {exc}") from exc
    return items


def read_raw_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows
