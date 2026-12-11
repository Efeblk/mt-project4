from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal, Sequence

import httpx
from tqdm import tqdm

from mtbench.config import LanguageSpec
from mtbench.judge import parse_json_payload
from mtbench.schemas import ParallelItem, PredictionRecord, write_jsonl

EXTRACT_GRAPH_PROMPT = """Analyze the following {src_name} sentence and turn its factual content into a compact structured graph BEFORE translation.
Extract:
1. "entities": list of objects {{"id": "E1", "text": "...", "type": "person|org|place|object|concept|time|number"}}
2. "relations": list of objects {{"subject": "E1", "predicate": "...", "object": "E2", "tense_or_evidentiality": "..."}}
3. "properties": list of objects {{"entity": "E1", "attribute": "...", "value": "..."}}
4. "pragmatics": {{"formality_tv": "informal|formal|neutral", "pronoun_gender_specified": true|false, "ambiguity_notes": "..."}}

Sentence ({src_name}):
{source}

Return STRICT JSON only."""

TRANSLATE_FROM_GRAPH_PROMPT = """Translate the {src_name} sentence into natural, accurate {tgt_name}, strictly preserving EVERY entity, relationship (who did what to whom), property, tense/evidentiality, and formality captured in the verified fact graph below.
Do NOT reverse agent/patient roles, do NOT invent gender if unspecified, and output ONLY valid {tgt_name}.

Source ({src_name}):
{source}

Verified Fact Graph (JSON):
{graph_json}

Return STRICT JSON only: {{"translation": "<natural {tgt_name} translation>"}}"""

PLAIN_LLM_TRANSLATE_PROMPT = """Translate the following {src_name} sentence into natural, accurate {tgt_name}. Output ONLY STRICT JSON: {{"translation": "<natural {tgt_name} translation>"}}.

Source ({src_name}):
{source}"""


def _make_caller(backend: Literal["gemini", "openai_compat"], model_name: str):
    if backend == "gemini":
        from google import genai
        from google.genai import types

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is required for backend='gemini'.")
        client = genai.Client(api_key=api_key)

        def call_gemini(prompt: str) -> str:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"),
            )
            return resp.text or "{}"

        return call_gemini

    base_url = (os.environ.get("VLLM_BASE_URL") or "").rstrip("/")
    api_key = os.environ.get("VLLM_API_KEY") or "EMPTY"
    if not base_url:
        raise RuntimeError("VLLM_BASE_URL is required for backend='openai_compat'.")
    http = httpx.Client(timeout=120.0)

    def call_oai(prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 512,
        }
        if "qwen3" in model_name.lower():
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        resp = http.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
        )
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"]["content"])

    return call_oai


def run_facts_as_graph_translation(
    items: Sequence[ParallelItem],
    src_lang: LanguageSpec,
    tgt_lang: LanguageSpec,
    direction_id: str,
    model_name: str,
    output_dir: str | Path,
    backend: Literal["gemini", "openai_compat"] = "openai_compat",
    also_run_plain_baseline: bool = True,
) -> Path:
    """Official Bonus #5 ('Facts as a graph'): extract Entity-Relation-Property graph before translating, with optional plain-LLM ablation."""
    call_llm = _make_caller(backend, model_name)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    graph_preds: list[PredictionRecord] = []
    plain_preds: list[PredictionRecord] = []
    graphs: list[dict[str, Any]] = []

    for it in tqdm(items, desc=f"Facts-as-Graph ({direction_id})"):
        g_raw = call_llm(EXTRACT_GRAPH_PROMPT.format(src_name=src_lang.name, source=it.source))
        try:
            graph_obj = parse_json_payload(g_raw)
        except Exception:
            graph_obj = {"raw_parse_error": g_raw}
        graph_str = json.dumps(graph_obj, ensure_ascii=False)

        t_raw = call_llm(
            TRANSLATE_FROM_GRAPH_PROMPT.format(
                src_name=src_lang.name,
                tgt_name=tgt_lang.name,
                source=it.source,
                graph_json=graph_str,
            )
        )
        try:
            hyp = str(parse_json_payload(t_raw).get("translation", "")).strip()
        except Exception:
            hyp = t_raw.strip()

        plain_hyp = None
        if also_run_plain_baseline:
            p_raw = call_llm(
                PLAIN_LLM_TRANSLATE_PROMPT.format(
                    src_name=src_lang.name, tgt_name=tgt_lang.name, source=it.source
                )
            )
            try:
                plain_hyp = str(parse_json_payload(p_raw).get("translation", "")).strip()
            except Exception:
                plain_hyp = p_raw.strip()
            plain_preds.append(
                PredictionRecord(
                    item_id=it.item_id,
                    cluster_id=it.cluster_id,
                    direction=direction_id,
                    route="llm_direct",
                    system_id=f"plain-llm-{model_name.split('/')[-1]}",
                    source=it.source,
                    reference=it.reference,
                    hypothesis=plain_hyp,
                    metadata={"domain": it.domain, "split": it.split},
                )
            )

        graphs.append(
            {
                "item_id": it.item_id,
                "source": it.source,
                "reference": it.reference,
                "graph": graph_obj,
                "graph_translation": hyp,
                "plain_translation": plain_hyp,
            }
        )
        graph_preds.append(
            PredictionRecord(
                item_id=it.item_id,
                cluster_id=it.cluster_id,
                direction=direction_id,
                route="llm_direct",
                system_id=f"facts-graph-{model_name.split('/')[-1]}",
                source=it.source,
                reference=it.reference,
                hypothesis=hyp,
                metadata={"fact_graph": graph_obj, "domain": it.domain, "split": it.split},
            )
        )

    pred_path = out_dir / "predictions_graph.jsonl"
    write_jsonl(pred_path, graph_preds)
    if plain_preds:
        write_jsonl(out_dir / "predictions_plain.jsonl", plain_preds)
    (out_dir / "fact_graphs.json").write_text(
        json.dumps(graphs, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return pred_path
