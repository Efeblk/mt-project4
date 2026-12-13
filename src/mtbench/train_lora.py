from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from mtbench.config import PairConfig
from mtbench.schemas import ParallelItem, read_jsonl


def train_farabi_lora(
    pair: PairConfig,
    train_jsonl: str | Path,
    dev_jsonl: str | Path,
    output_dir: str | Path,
    model_id: str = "facebook/nllb-200-distilled-600M",
    backbone_kind: Literal["madlad", "nllb"] = "nllb",
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    epochs: float = 2.0,
    learning_rate: float = 2e-4,
    batch_size: int = 16,
    grad_accum_steps: int = 2,
    max_source_len: int = 256,
    max_target_len: int = 256,
    seed: int = 20261209,
    max_train_samples: int | None = None,
    full_finetune: bool = False,
) -> Path:
    """FARABI-inspired training: freeze multilingual backbone + train shared bidirectional LoRA adapter.

    With full_finetune=True every weight is trained instead (fp32 master weights, bf16 autocast,
    Adafactor to fit a 12 GB GPU); this is the "fine-tune a many-to-many model with tags" option.
    """
    import torch
    from datasets import Dataset, concatenate_datasets
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    train_items = read_jsonl(train_jsonl, ParallelItem)
    dev_items = read_jsonl(dev_jsonl, ParallelItem)
    if max_train_samples is not None:
        train_items = train_items[:max_train_samples]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    target_modules = ["q", "v"] if backbone_kind == "madlad" else ["q_proj", "v_proj"]
    if full_finetune:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype=torch.float32)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = total_params
    else:
        base_model = AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype=dtype)
        # Freeze entire base model and attach lightweight attention LoRA controller
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
        )
        model = get_peft_model(base_model, lora_cfg)
        trainable_params, total_params = model.get_nb_trainable_parameters()

    def to_hf_dataset(items: list[ParallelItem]) -> Dataset:
        if backbone_kind == "madlad":
            rows = []
            for it in items:
                _, tgt_lang = pair.resolve_direction(str(it.metadata.get("direction", "")))
                rows.append({"src": f"{tgt_lang.madlad_tag} {it.source}", "tgt": it.reference})
            ds = Dataset.from_list(rows)

            def preprocess_madlad(batch: dict[str, list[str]]) -> dict:
                model_inputs = tokenizer(batch["src"], max_length=max_source_len, truncation=True)
                labels = tokenizer(text_target=batch["tgt"], max_length=max_target_len, truncation=True)
                model_inputs["labels"] = labels["input_ids"]
                return model_inputs

            return ds.map(preprocess_madlad, batched=True, remove_columns=["src", "tgt"])

        # NLLB: tokenize per direction so tokenizer.src_lang and tokenizer.tgt_lang match each direction's codes!
        by_dir: dict[str, list[ParallelItem]] = {}
        for it in items:
            d = str(it.metadata.get("direction", ""))
            by_dir.setdefault(d, []).append(it)

        parts: list[Dataset] = []
        for dir_id, dir_items in by_dir.items():
            src_lang, tgt_lang = pair.resolve_direction(dir_id)
            tokenizer.src_lang = src_lang.nllb_code
            tokenizer.tgt_lang = tgt_lang.nllb_code
            ds = Dataset.from_list([{"src": it.source, "tgt": it.reference} for it in dir_items])

            def preprocess_nllb(batch: dict[str, list[str]]) -> dict:
                model_inputs = tokenizer(batch["src"], max_length=max_source_len, truncation=True)
                labels = tokenizer(text_target=batch["tgt"], max_length=max_target_len, truncation=True)
                model_inputs["labels"] = labels["input_ids"]
                return model_inputs

            parts.append(ds.map(preprocess_nllb, batched=True, remove_columns=["src", "tgt"]))

        combined = concatenate_datasets(parts) if len(parts) > 1 else parts[0]
        return combined.shuffle(seed=seed)

    train_ds = to_hf_dataset(train_items)
    dev_ds = to_hf_dataset(dev_items)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 5% linear warmup, as a step count: newer transformers dropped `warmup_ratio`.
    import inspect
    import math

    total_steps = math.ceil(math.ceil(len(train_ds) / batch_size) / grad_accum_steps * epochs)
    warmup_kw = (
        {"warmup_ratio": 0.05}
        if "warmup_ratio" in inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
        else {"warmup_steps": max(1, int(0.05 * total_steps))}
    )

    args = Seq2SeqTrainingArguments(
        **warmup_kw,
        output_dir=str(out_path / "trainer_state"),
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=(dtype == torch.bfloat16),
        fp16=(dtype == torch.float16),
        logging_steps=25,
        seed=seed,
        report_to="none",
        lr_scheduler_type="cosine",
        **({"optim": "adafactor", "gradient_checkpointing": True} if full_finetune else {}),
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )

    # Resume after an interrupted run (e.g. a killed background job) from the newest checkpoint.
    from transformers.trainer_utils import get_last_checkpoint

    last_ckpt = get_last_checkpoint(str(out_path / "trainer_state")) if (out_path / "trainer_state").is_dir() else None
    train_result = trainer.train(resume_from_checkpoint=last_ckpt)
    eval_metrics = trainer.evaluate()

    adapter_dir = out_path / ("best_model" if full_finetune else "best_adapter")
    if full_finetune:
        model = model.to(torch.bfloat16)
        model.save_pretrained(str(adapter_dir), safe_serialization=True)
    else:
        model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "pair_id": pair.pair_id,
        "model_id": model_id,
        "backbone_kind": backbone_kind,
        "mode": "full_finetune" if full_finetune else "lora",
        "lora": None if full_finetune else {
            "r": lora_r,
            "alpha": lora_alpha,
            "dropout": lora_dropout,
            "target_modules": target_modules,
            "trainable_params": trainable_params,
            "total_params": total_params,
        },
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 4),
        "hyperparams": {
            "epochs": epochs,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "seed": seed,
        },
        "n_train_examples": len(train_items),
        "n_dev_examples": len(dev_items),
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
        "adapter_dir": str(adapter_dir),
    }
    (out_path / "train_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return adapter_dir
