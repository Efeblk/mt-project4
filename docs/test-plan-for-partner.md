# Project 4 — Reproducible Partner Test Plan (Slide 19)

> **Superseded planning document (written before the main runs).** The runnable cross-group test (bonus 8) is [`cross_group_test/`](../cross_group_test/README.md); what was actually run is in [`README.md`](../README.md) and [`docs/results.md`](results.md). Sizes, models and bonus numbers below are the original plan.

*Designed to be handed to another group so they can independently execute and reproduce our core test on their own machine or API setup (Bonus #6).*

| Slide 19 Prompt | Concrete Specification |
| :--- | :--- |
| **Who needs it?** | **Turkish (`tr_TR`, `tur_Latn`) → Georgian (`ka_GE`, `kat_Geor`)** (and reverse `ka_GE → tr_TR`) for cross-border civic, medical-tourism, and community-media subtitling along the Artvin/Trabzon–Batumi corridor. **Scarcity evidence:** OPUS lists 1.37M raw `tr–ka` alignments (~202× fewer than `tr–en` at 276.5M and ~11.8× fewer than `ka–en` at 16.1M), with only ~27k license-clean human localization/Wikimedia/Tatoeba pairs. |
| **What changes?** | **Direct 1-pass route** (`google/madlad400-3b-mt` with `<2ka>`/`<2tr>`) vs. **English-pivot 2-pass route** (same checkpoint: `<2en>` then `<2ka>`/`<2tr>` reading only the generated English) on the exact same frozen held-out `FLORES-200 devtest` sentences (`N=1,012` automatic; `N=200` shared-ID items for 3-round Judge Council) plus our unpublished 24–32 scene subtitle diagnostic slice. |
| **What counts as success?** | 1. **Concrete facts to preserve:** Who did what to whom (agent/patient role integrity), T-V formality (`sen`/`siz` ↔ `შენ`/`თქვენ`), gender-neutral reference (`o` ↔ `ის`), and target-language script fidelity (no Latin source-copying into Georgian).<br>2. **Bilingual reviewer:** Blind Turkish–Georgian bilingual calibration on 20 dev + 40 frozen test comparisons per direction before trusting Judge Council / `Jev` win rates.<br>3. **Reason to request more context:** Short ambiguous utterances (e.g., Turkish `"O içer"` or context-dependent subtitle fragments where speaker formality, referent identity, or witnessed vs. hearsay evidentiality cannot be determined from a single isolated line → must output `review`). |
| **What changes when reversed (`ka_GE → tr_TR`)?** | Going `tr → ka` demands generating Georgian's **split-ergative polypersonal verb agreement** (encoding subject + direct/indirect object simultaneously), whereas going `ka → tr` demands generating Turkish **evidentiality** (`-di` vs. `-miş`) and vowel-harmonic agglutinative suffixes. Even on identical underlying content, the relative strength of Direct vs. English Pivot (and LoRA transfer) can shift or invert across directions. |

## Reproduction Commands (Partner Group Quickstart)

```bash
uv sync --extra hf --extra judge
mtbench prepare-data --pair-config configs/pair_tr_ka.yaml
mtbench translate --pair-config configs/pair_tr_ka.yaml --input-jsonl data/processed/flores_test_tr-ka.jsonl --direction tr-ka --route direct --system-id madlad-direct --output-dir runs/repro_direct_tr-ka --frozen
mtbench translate --pair-config configs/pair_tr_ka.yaml --input-jsonl data/processed/flores_test_tr-ka.jsonl --direction tr-ka --route pivot --system-id madlad-pivot --output-dir runs/repro_pivot_tr-ka --frozen
mtbench score --pair-config configs/pair_tr_ka.yaml --direction tr-ka --system-a runs/repro_direct_tr-ka/predictions.jsonl --system-b runs/repro_pivot_tr-ka/predictions.jsonl --output-json runs/repro_score_tr-ka.json
```
