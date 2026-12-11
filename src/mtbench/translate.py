from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

from tqdm import tqdm

from mtbench.config import LanguageSpec, PairConfig
from mtbench.schemas import ParallelItem, PredictionRecord, write_jsonl


def _resolve_device_and_dtype() -> tuple[str, Any]:
    import torch

    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dtype
    return "cpu", torch.float32


class Seq2SeqTranslator:
    """Unified Direct / English-Pivot / LoRA-Adapted translator for MADLAD-400 (T5 tags) and NLLB-200."""

    def __init__(
        self,
        model_id: str,
        backbone_kind: Literal["madlad", "nllb"] = "madlad",
        adapter_path: str | Path | None = None,
        num_beams: int = 4,
        max_new_tokens: int = 256,
        batch_size: int = 16,
    ) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.model_id = model_id
        self.backbone_kind = backbone_kind
        self.adapter_path = str(adapter_path) if adapter_path else None
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.device, self.dtype = _resolve_device_and_dtype()

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        base_model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
        )
        if adapter_path:
            from peft import PeftModel

            base_model = PeftModel.from_pretrained(base_model, str(adapter_path))

        self.model = base_model.to(self.device)
        self.model.eval()
        self._torch = torch
        self.commit_hash = getattr(self.model.config, "_commit_hash", None)

    def _translate_batch(
        self,
        texts: Sequence[str],
        src_lang: LanguageSpec,
        tgt_lang: LanguageSpec,
    ) -> list[str]:
        torch = self._torch
        if self.backbone_kind == "madlad":
            prefixed = [f"{tgt_lang.madlad_tag} {t}" for t in texts]
            inputs = self.tokenizer(
                prefixed,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self.device)
            gen_kwargs: dict[str, Any] = {
                "num_beams": self.num_beams,
                "max_new_tokens": self.max_new_tokens,
                "do_sample": False,
            }
        elif self.backbone_kind == "nllb":
            self.tokenizer.src_lang = src_lang.nllb_code
            inputs = self.tokenizer(
                list(texts),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self.device)
            forced_bos = self.tokenizer.convert_tokens_to_ids(tgt_lang.nllb_code)
            gen_kwargs = {
                "forced_bos_token_id": forced_bos,
                "num_beams": self.num_beams,
                "max_new_tokens": self.max_new_tokens,
                "do_sample": False,
            }
        else:
            raise ValueError(f"Unsupported backbone_kind: {self.backbone_kind}")

        with torch.inference_mode():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        return [s.strip() for s in self.tokenizer.batch_decode(outputs, skip_special_tokens=True)]

    def translate_texts(
        self,
        texts: Sequence[str],
        src_lang: LanguageSpec,
        tgt_lang: LanguageSpec,
        desc: str = "Translating",
    ) -> list[str]:
        out: list[str] = []
        for i in tqdm(range(0, len(texts), self.batch_size), desc=desc):
            batch = texts[i : i + self.batch_size]
            out.extend(self._translate_batch(batch, src_lang, tgt_lang))
        return out


def run_translation_job(
    items: Sequence[ParallelItem],
    pair: PairConfig,
    direction_id: str,
    route: Literal["direct", "pivot", "adapted_direct"],
    system_id: str,
    model_id: str,
    output_dir: str | Path,
    backbone_kind: Literal["madlad", "nllb"] = "madlad",
    adapter_path: str | Path | None = None,
    num_beams: int = 4,
    max_new_tokens: int = 256,
    batch_size: int = 16,
    frozen: bool = False,
) -> Path:
    """Run Direct (1-pass), English Pivot (2-pass), or LoRA-Adapted Direct translation and save raw JSONL + manifest."""
    import torch
    import transformers

    src_lang, tgt_lang = pair.resolve_direction(direction_id)
    translator = Seq2SeqTranslator(
        model_id=model_id,
        backbone_kind=backbone_kind,
        adapter_path=adapter_path,
        num_beams=num_beams,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )

    sources = [it.source for it in items]
    t0 = time.perf_counter()

    pivot_outputs: list[str | None]
    if route == "pivot":
        en_texts = translator.translate_texts(
            sources, src_lang, pair.pivot_lang, desc=f"{system_id} Pass 1 ({src_lang.iso_639_1}->en)"
        )
        hyps = translator.translate_texts(
            en_texts, pair.pivot_lang, tgt_lang, desc=f"{system_id} Pass 2 (en->{tgt_lang.iso_639_1})"
        )
        pivot_outputs = list(en_texts)
    else:
        hyps = translator.translate_texts(
            sources, src_lang, tgt_lang, desc=f"{system_id} ({src_lang.iso_639_1}->{tgt_lang.iso_639_1})"
        )
        pivot_outputs = [None] * len(items)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_item_ms = elapsed_ms / max(len(items), 1)

    preds: list[PredictionRecord] = []
    for it, hyp, piv in zip(items, hyps, pivot_outputs):
        preds.append(
            PredictionRecord(
                item_id=it.item_id,
                cluster_id=it.cluster_id,
                direction=direction_id,
                route=route,
                system_id=system_id,
                source=it.source,
                reference=it.reference,
                hypothesis=hyp,
                pivot_english=piv,
                latency_ms=round(per_item_ms, 2),
                metadata={"domain": it.domain, "split": it.split},
            )
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    write_jsonl(pred_path, preds)

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "frozen": frozen,
        "pair_id": pair.pair_id,
        "direction": direction_id,
        "source_variety": src_lang.bcp47,
        "target_variety": tgt_lang.bcp47,
        "route": route,
        "system_id": system_id,
        "model_id": model_id,
        "model_commit_hash": translator.commit_hash,
        "backbone_kind": backbone_kind,
        "adapter_path": str(adapter_path) if adapter_path else None,
        "decoding": {
            "num_beams": num_beams,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "batch_size": batch_size,
        },
        "n_items": len(preds),
        "elapsed_seconds": round(elapsed_ms / 1000.0, 2),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": translator.device,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "dtype": str(translator.dtype),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return pred_path
