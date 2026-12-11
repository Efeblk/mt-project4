# Data Provenance & Split Policy (`tr_TR ↔ ka_GE`)

Raw corpora under `data/raw/` and processed JSONL splits under `data/processed/` are gitignored; lightweight deterministic manifests under `data/manifests/` and this documentation are committed for full reproducibility.

## 1. Benchmark Evaluation Dataset (`FLORES-200`)

- **Source:** Meta AI official release (`https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz`)
- **Language Varieties & Codes:**
  - Turkish (Turkey): `tur_Latn` (`tr_TR`)
  - Georgian (Georgia): `kat_Geor` (`ka_GE`)
  - English (pivot verification reference only — never fed to translators): `eng_Latn`
- **Splits:**
  - **`dev`:** 997 aligned sentences per direction (used for sanity checks, LoRA checkpoint selection, and judge/Jev calibration).
  - **`devtest` (Frozen Test):** **1,012** aligned sentences per direction (`data/processed/flores_test_tr-ka.jsonl` & `flores_test_ka-tr.jsonl`), clustered by source article URL (`metadata_devtest.tsv`) for cluster-aware bootstrap CIs.
- **Frozen Judge Council Sample:** 200 domain-stratified shared-ID sentences (`data/manifests/tr_ka_judge_test_ids.json`, seed `20261209`), evaluated identically in both directions (`tr-ka` and `ka-tr`).
- **Pretraining Caveat:** Both `NLLB-200` and `MADLAD-400` used `FLORES-200` as an evaluation benchmark and filtered it from training, while hosted LLM pretraining exposure is unknown. Our freshly authored unpublished subtitle challenge slice provides contamination-free supplemental evidence.

## 2. Scarcity Proof & License-Clean Adapter Training Data (`OPUS tr–ka`)

Queried live from `https://opus.nlpl.eu/opusapi/` on `2026-12-09`:
- `tr–en`: **276,508,922** raw alignment pairs (37 corpora)
- `ka–en`: **16,075,839** raw alignment pairs (17 corpora)
- **`tr–ka`:** **1,367,177** raw alignment pairs (14 corpora) — **~202× scarcer than `tr–en`** and **~11.8× scarcer than `ka–en`**.

To ensure spotless licensing for our FARABI-style LoRA adapter (avoiding `TED2020` AI/ML license restrictions and `OpenSubtitles` film-dialogue copyright ambiguity), adapter training uses **only license-traceable OPUS releases**:
- `KDE4` (GPL/LGPL localization): 17,472 raw pairs
- `GNOME` (GPL/LGPL localization): 8,273 raw pairs
- `wikimedia` (CC BY-SA 4.0): 978 raw pairs
- `Tatoeba` (CC BY 2.0 FR): 469 raw pairs
