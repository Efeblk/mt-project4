from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class LanguageSpec(BaseModel):
    name: str
    iso_639_1: str
    bcp47: str
    flores_code: str
    madlad_tag: str
    nllb_code: str
    script: str
    script_regex: str | None = None
    distinctive_chars: str = ""


class DirectionSpec(BaseModel):
    id: str
    source: Literal["lang_a", "lang_b"]
    target: Literal["lang_a", "lang_b"]


class AdapterCorpusSpec(BaseModel):
    name: str
    opus_url: str
    license: str


class ScarcityContext(BaseModel):
    domain: str
    opus_snapshot_date: str
    opus_raw_pairs: dict[str, int]
    adapter_corpora: list[AdapterCorpusSpec] = Field(default_factory=list)


class BenchmarkSpec(BaseModel):
    name: str
    hf_dataset: str
    fallback_hf_dataset: str | None = None
    dev_split: str = "dev"
    test_split: str = "devtest"
    judge_sample_size: int = 200
    judge_sample_seed: int = 20261209
    human_dev_calibration_size: int = 20
    human_test_calibration_size: int = 40


class PairConfig(BaseModel):
    pair_id: str
    unordered_pair: list[str]
    frozen: bool = False
    lang_a: LanguageSpec
    lang_b: LanguageSpec
    pivot_lang: LanguageSpec
    directions: dict[str, DirectionSpec]
    scarcity_context: ScarcityContext
    benchmark: BenchmarkSpec

    def resolve_direction(self, direction_id: str) -> tuple[LanguageSpec, LanguageSpec]:
        for spec in self.directions.values():
            if spec.id == direction_id:
                src = self.lang_a if spec.source == "lang_a" else self.lang_b
                tgt = self.lang_a if spec.target == "lang_a" else self.lang_b
                return src, tgt
        valid = [d.id for d in self.directions.values()]
        raise ValueError(f"Unknown direction '{direction_id}'. Valid directions: {valid}")

    def all_direction_ids(self) -> list[str]:
        return [spec.id for spec in self.directions.values()]


class BleuConfig(BaseModel):
    library: str = "sacrebleu"
    tokenize: str = "flores200"
    lowercase: bool = False
    smooth_method: str = "exp"


class ChrfConfig(BaseModel):
    library: str = "sacrebleu"
    char_order: int = 6
    word_order: int = 2
    beta: int = 2
    lowercase: bool = False


class CometConfig(BaseModel):
    enabled_on_gpu: bool = True
    model: str = "Unbabel/wmt22-comet-da"


class BootstrapConfig(BaseModel):
    num_resamples: int = 10000
    confidence_level: float = 0.95
    seed: int = 20261209
    cluster_key: str = "cluster_id"


class OutputLanguageAuditConfig(BaseModel):
    min_target_script_ratio: float = 0.65
    max_source_script_ratio: float = 0.25
    source_copy_char_jaccard_threshold: float = 0.80
    min_length_ratio: float = 0.25
    max_length_ratio: float = 3.50


class ScoringSection(BaseModel):
    unicode_normalization: Literal["NFC", "NFKC", "NFD", "NONE"] = "NFC"
    strip_whitespace: bool = True
    bleu: BleuConfig = Field(default_factory=BleuConfig)
    chrf: ChrfConfig = Field(default_factory=ChrfConfig)
    comet: CometConfig = Field(default_factory=CometConfig)
    bootstrap: BootstrapConfig = Field(default_factory=BootstrapConfig)
    output_language_audit: OutputLanguageAuditConfig = Field(default_factory=OutputLanguageAuditConfig)


class ScoringConfig(BaseModel):
    scoring: ScoringSection


class JudgeSpec(BaseModel):
    id: str
    family: str
    backend: Literal["gemini", "openai_compat", "jev"]
    model: str
    temperature: float = 0.0
    extra_body: dict[str, Any] = Field(default_factory=dict)
    confidence_abstention_threshold: float | None = None
    enabled: bool = True
    role: str = "core_council"


class JudgeProtocolConfig(BaseModel):
    rubric_language: str = "en"
    rounds: list[str] = Field(default_factory=lambda: ["blind", "swap", "reference"])
    canonical_labels: list[str] = Field(default_factory=lambda: ["direct", "pivot", "tie", "review"])
    display_labels: list[str] = Field(default_factory=lambda: ["A", "B", "tie", "review"])
    require_swap_agreement: bool = True
    veto_on_reference_conflict: bool = True
    council_aggregation: Literal["strict_majority", "plurality"] = "strict_majority"
    balance_first_position_seed: int = 20261209


class JudgeCouncilConfig(BaseModel):
    protocol: JudgeProtocolConfig
    judges: list[JudgeSpec]

    def active_judges(self) -> list[JudgeSpec]:
        return [j for j in self.judges if j.enabled]


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def load_pair_config(path: str | Path) -> PairConfig:
    return PairConfig.model_validate(load_yaml(path))


def load_scoring_config(path: str | Path) -> ScoringConfig:
    return ScoringConfig.model_validate(load_yaml(path))


def load_judge_council_config(path: str | Path) -> JudgeCouncilConfig:
    return JudgeCouncilConfig.model_validate(load_yaml(path))
