# Data Provenance & Split Policy (`tr_TR ↔ ka_GE`)

Raw corpora under `data/raw/` and processed JSONL splits under `data/processed/` are gitignored; lightweight deterministic manifests under `data/manifests/` and this documentation are committed for full reproducibility.

## 1. Benchmark Evaluation Dataset (`FLORES-200`)

- **Source:** Meta AI official release (`https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz`)
- **Language Varieties & Codes:**
  - Turkish (Turkey): `tur_Latn` (`tr_TR`)
  - Georgian (Georgia): `kat_Geor` (`ka_GE`)
  - English (pivot verification reference only — never fed to translators): `eng_Latn`
- **Splits:**
  - **`dev`:** 997 aligned sentences per direction (used for harness sanity checks only). The adapter checkpoint was chosen on the OPUS `adapter_dev` split (1,192 examples), not on FLORES. No judge or human calibration was run on FLORES dev; Jev's 0.67 abstention threshold was fixed a priori from the TypeSafe documentation.
  - **`devtest` (Frozen Test):** **1,012** aligned sentences per direction (`data/processed/flores_test_tr-ka.jsonl` & `flores_test_ka-tr.jsonl`), clustered by source article URL (`metadata_devtest.tsv`) for cluster-aware bootstrap CIs.
- **Frozen Judge Council Sample:** 200 domain-stratified shared-ID sentences (`data/manifests/tr_ka_judge_test_ids.json`, seed `20261209`), evaluated identically in both directions (`tr-ka` and `ka-tr`).
- **Contamination caveat:** We verified that our own adapter data does not overlap FLORES dev or devtest (§3 of [`CLEANING.md`](CLEANING.md)). We cannot verify what the pretrained models saw: NLLB-200 and MADLAD-400 both report FLORES as an evaluation benchmark (NLLB Team 2022, arXiv:2207.04672; Kudugunta et al. 2023, arXiv:2309.04662), and the hosted LLM judges' training data are unknown. FLORES results should be read with that in mind.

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

- **What the cleaning did not catch (found in a 2026-12-13 audit):** the rules above check length, placeholders,
  copies and duplicates, but not the script of each side. Of the 14,145 training pairs, 1,975 (14.0%) have no Georgian
  letters on the Georgian side and 3,228 more (22.8%) are under half Georgian, almost all KDE4 UI strings (e.g.
  `ParleyComment → GenericName`, `(C) 2003- 2004 Kontact geliştiricileri → (C) 2001- 2004, разработчики Kontact`), and
  some KDE4 geography pairs are misaligned (`Isabela → ისრაელი`, "Israel"). The adapter results in `docs/results.md`
  §2 were trained on this data as is. `scripts/filter_adapter_data.py` applies the script rule fixed in
  `configs/scoring.yaml` (Georgian side >= 65% Georgian letters, Turkish side >= 65% Latin with no Georgian or Cyrillic)
  and keeps 7,442 of 14,145 training pairs and 387 of 596 dev pairs
  ([`manifests/adapter_scriptfilter_audit.json`](manifests/adapter_scriptfilter_audit.json)); the adapter retrained on
  the filtered data is reported next to the original.

## 3. Subtitle challenge slice (`data/manifests/subtitle_challenge_tr.jsonl`)

- **What:** 16 short Turkish subtitle lines, one scene each, written for this project and frozen on 2026-12-11 before
  any system translated them. Each item names one fact to preserve (`metadata.fact_to_preserve`) and the phenomenon it
  tests: dramatic reveal at the end of the line (01–04, 16), siz/sen formality (05–07), genderless `o` (08, 09, 15),
  who-did-what-to-whom (10, 11), `-mış` evidentiality (03, 12, 16), ambiguity that needs more context (13, 14).
- **Not all new:** three lines come from course material: 13 (`O içer.`) is the Slide 18 example (Last Translation
  Benchmark v1, item 1627), 14 (`Mührü incelediler.`, seal vs. stamp) follows the lecture's ambiguity example, and 10 is
  modelled on Slide 13. The other 13 lines are unpublished, so no model can have trained on them.
- **Who wrote it:** an AI. The lines, the facts to preserve, the phenomenon tags and the English glosses were drafted by
  the AI coding assistant that built this repository (Claude Opus 5.5, commit `2128bad`), not by a native screenwriter
  or translator. On 2026-12-13, after all runs, the author (native Turkish speaker) read the 16 Turkish lines and judged
  all of them natural; nothing was edited. This is one reviewer's naturalness check, not a check of the facts or tags.
  The slice still tests the phenomena as an LLM chose them, and the lines may be cleaner than real subtitles. One gloss
  is loose: line 03 says *bütün şehri elektriğe boğan arıza*, and the gloss renders it as "blackout". Glosses were
  never shown to any system or fact checker (the checkers see the Turkish line and `fact_to_preserve` only), so this
  does not affect any result. The fact checkers (Gemini, Jev) come from other vendors than the author model.
- **No Georgian reference:** there is no Georgian reader on the project, so no reference was written and none was
  generated by a model. `reference` is empty for all 16. The slice is evaluated without BLEU: the pseudo-Georgian
  detectors (`docs/results.md` §3) and a fact check by Gemini and Jev (`runs/subtitle_phenomena_check_20261211.json`),
  which are LLM judgments with no human check. `english_ref` is an English gloss for readers, not an input to any system.
- **Direction:** Turkish → Georgian only. Each scene is a single line; the slice tests reveal order within a sentence,
  not a reveal split across subtitle lines.
- **License:** CC BY 4.0 for the 13 original lines; lines 10, 13 and 14 follow course material and are included for
  teaching use only.

