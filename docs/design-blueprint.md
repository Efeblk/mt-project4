# Project 4 — Technical Design Blueprint (`mtbench`)

> **Superseded planning document (written before the main runs).** Several plans here changed: the direct route is NLLB-600M (MADLAD-3B became a scale-up system), the open judges are Qwen3-32B / Gemma-3-27B / Phi-4 (not Qwen3-14B), the LoRA rank is 16, the subtitle slice has 16 scenes, and no FLORES-dev calibration was run. What was actually done is in [`README.md`](../README.md) and [`docs/results.md`](results.md).

**Group:** `stray` (İsmet Efe Balık — solo)  
**Course:** NLP Final Project 4 (Machine Translation), İstinye Üniversitesi  
**Status:** Design locked (2026-12-09); **pending class Google Sheet unlock & registration** + **bilingual reviewer confirmation**.

---

## 1. Language Pair & Scarcity Proof (Slide 11 & Slide 19)

- **Primary Pair (Unordered):** **Turkish (`tr_TR`, `tur_Latn`) ↔ Georgian (`ka_GE`, `kat_Geor`)**
  - **Primary direction:** `tr_TR → ka_GE`
  - **Reverse direction (Bonus #1):** `ka_GE → tr_TR`
  - **Backup config-swap pairs** (if the Sheet unlocks with a conflict or reviewer access favors them): `Turkish (tr_TR) ↔ Kazakh (kk_KZ)` (`configs/pair_tr_kk.yaml`), `Turkish (tr_TR) ↔ Halh Mongolian (mn_MN)`.
- **Who needs it? (Slide 19):**
  - Cross-border civic, trade, medical-tourism, and community-media subtitling along the **Artvin/Trabzon–Batumi** corridor between Turkey and Georgia.
- **Quantitative Scarcity Evidence (OPUS Moses catalog, queried 2026-12-09):**
  - `tr–en`: **276,508,922** raw alignments (37 corpora)
  - `ka–en`: **16,075,839** raw alignments (17 corpora)
  - **`tr–ka`:** **1,367,177** raw alignments (14 corpora) — **~202× scarcer than `tr–en`** and **~11.8× scarcer than `ka–en`**. Most of this is noisy web-mined text (`MultiCCAligned`, `MultiHPLT`, `CCMatrix`/`NLLB`); license-traceable human-translated corpora are tiny (`KDE4`: 17,472; `GNOME`: 8,273; `Wikimedia`: 978; `Tatoeba`: 469). *(Note: `OpenSubtitles` 214k and `TED2020` 27.7k are cited as catalog scarcity context only; adapter training uses license-clean corpora.)*
- **Why Direct vs. English Pivot Creates a Compelling Linguistic Story:**
  1. **Zero shared script (Latin vs. Georgian Mkhedruli `U+10A0–U+10FF`):** Makes automated source-copy & target-script verification (Slide 18 `QwenMT` check) mathematically sharp.
  2. **Shared properties destroyed by an English pivot:** Both Turkish and Georgian have **gender-neutral 3rd-person pronouns** (`o` ↔ `ის`), **T-V formality** (`sen/siz` ↔ `შენ/თქვენ`), and **SOV-leaning syntax**. Routing through English (`X → En → Y`) injects mandatory gender (`he`/`she`), collapses T-V formality into `you`, and imposes SVO ordering.
  3. **Built-in directional asymmetry (Slide 12):** `tr → ka` requires generating Georgian's **split-ergative polypersonal verb agreement** (encoding subject, direct/indirect object, and screeve in one verb), whereas `ka → tr` requires generating Turkish **evidentiality** (`-di` witnessed vs. `-miş` reported/inferred) and vowel-harmonic agglutination.

---

## 2. Datasets, Splits, and Leakage Prevention

| Split / Role | Source | Size | Purpose |
| :--- | :--- | :--- | :--- |
| **Benchmark Dev** | `FLORES-200` `dev` (`tur_Latn` ↔ `kat_Geor`) | 997 items | Route checks, LoRA checkpoint selection, judge prompt & `Jev` threshold tuning, 20-item/direction bilingual calibration dev |
| **Benchmark Test (Frozen)** | `FLORES-200` `devtest` (`tur_Latn` ↔ `kat_Geor`) | **1,012** items (all for automatic metrics; **200 shared-ID items/direction** for Judge Council; **40/direction** for blind bilingual test calibration) | Final frozen evaluation (run once) |
| **Adapter Train / Dev** | License-traceable OPUS `tr–ka` (`KDE4`, `GNOME`, `Wikimedia`, `Tatoeba`) | Audited & deduped (~20–25k raw → cleaned) | Bidirectional FARABI-inspired LoRA adapter training (package/document-disjoint splits) |
| **Subtitle Challenge Slice (Bonus #5)** | Freshly authored short community-media subtitle scenes (Turkish & Georgian origin, frozen before inference) | 24–32 scenes | Contamination-free test of participant roles, withheld reveals across word-order shifts, and context-ambiguity flags ("reason to request more context") — reported separately from FLORES |

**Leakage & Contamination Policy:**
- Preserve article/URL/package IDs; deduplicate exact and normalized near-duplicates across **both** language sides (including reversed pairs) against `FLORES-200 devtest` and `dev`, removing any overlapping items from project train/dev.
- Publish exact pre-/post-cleaning counts in `data/CLEANING.md` and claim only **"zero detected project split overlap under the declared checks."**
- Explicitly note pretraining contamination caveats (`NLLB-200` and `MADLAD-400` evaluated on FLORES; hosted LLM pretraining exposure is unknown), which is why the freshly authored unpublished subtitle scenes provide essential contamination-free evidence.

---

## 3. Experimental Matrix (Aligned 100% with Official Blackboard Baseline + Bonuses)

All core comparisons run **bidirectionally (`tr_TR → ka_GE` and `ka_GE → tr_TR`)** on identical frozen test items with pinned revisions and deterministic decoding (**beam search with 4 beams**, `max_new_tokens=256`, logged seed and UTC date).

| System ID | Route | Model / Configuration | What It Tests |
| :--- | :--- | :--- | :--- |
| **`nllb600m-direct`** *(Official Baseline)* | Direct (1 pass) | `facebook/nllb-200-distilled-600M` (`tokenizer.src_lang` + `forced_bos_token_id`: `tur_Latn ↔ kat_Geor`, 4 beams) | Official Blackboard Direct baseline |
| **`nllb600m-pivot`** *(Official Baseline)* | English Pivot (2 pass) | Same `facebook/nllb-200-distilled-600M`: Pass 1 `→ eng_Latn` → Pass 2 `eng_Latn → target` (4 beams, saving English string) | Official Blackboard English-Pivot baseline |
| **`nllb600m-farabi-lora`** *(Bonus #2)* | Adapted Direct (1 pass) | Frozen `facebook/nllb-200-distilled-600M` + shared rank-8 LoRA on `q_proj`/`v_proj`, trained bidirectionally with NLLB source+target tags on license-clean OPUS | Direct apples-to-apples FARABI-style adapter vs. NLLB baseline |
| **`madlad400-3b-direct` & `-pivot`** *(Scale Upgrade)* | Direct & Pivot | `google/madlad400-3b-mt` (`<2ka>` / `<2tr>` / `<2en>`, 4 beams on Colab A100) | Tests whether 5× scaling + T5 target-tag architecture flips the Direct vs. Pivot winner |
| **`facts-graph-mt`** *(Bonus #5)* | Graph-Guided | Two-stage Entity–Relation–Property fact-graph extraction before translation on a role-heavy factual subset | Tests whether structured fact graphs prevent agent/patient role swaps |

---

## 4. Evaluation Stack, 3-Round Judge Council & `Jev`

### A. Automatic Metrics (Baseline Only, Full 1,012 `devtest`)
- **Corpus BLEU:** `sacrebleu`, case-sensitive, `tokenize="flores200"` (pinned signature logged in every manifest).
- **chrF++:** `sacrebleu` (`word_order=2`), capturing subword/agglutinative morphology missed by word-level BLEU.
- **COMET *(supporting neural metric)*:** `Unbabel/wmt22-comet-da` on Colab GPU.
- **Output-Language & Source-Copy Audit (Slide 18):** Unicode script ratio check (`Latin` vs. `Georgian Mkhedruli` `U+10A0–U+10FF`) + exact/high-overlap source-copy flag + empty/length-ratio anomaly flag.

### B. 3-Round Pairwise Judge Protocol (Slide 15, `N = 200` shared FLORES IDs per direction)
Evaluates **`madlad-direct` vs. `madlad-pivot`** (primary route comparison):
1. **Round 1 — Blind:** Source visible, system names hidden, reference hidden; balanced A/B assignment. Judge extracts participants/actions/details and outputs `A`, `B`, `tie`, or `review`.
2. **Round 2 — Fresh Swap:** Fresh session with `A` and `B` swapped. Map both rounds back to canonical `{direct, pivot, tie, review}` to compute **Swap Consistency κ**; keep raw display labels to report **Position-Bias Rate**.
3. **Round 3 — Reveal Reference:** Fresh session showing source + reference + candidates. Judge flags whether reference corroborates the source-based decision, is an acceptable alternative, or introduces a **material conflict**.
4. **Judge-level Vote Rule:** A judge casts a substantive vote (`direct`, `pivot`, or `tie`) **only** when Round 1 == Round 2 (in canonical space) **and** Round 3 raises no material conflict; otherwise its vote becomes `review`.

### C. Multi-Model Judge Council + `Jev` (Bonus #2 & Bonus #3)
- **Core 5-Day Council (3 diverse families):**
  1. **`gemini-3.6-flash`** (Google API — English rubric)
  2. **`Qwen/Qwen3-14B`** (Alibaba open-weight, non-thinking mode via vLLM on Colab Pro A100)
  3. **`jev-1.14.0`** (TypeSafe AI `typesafe-sdk` — English rubric, 4-way `Choice` on R1/R2 + typed material-conflict check on R3, full probability distribution saved, confidence abstention threshold tuned on dev and frozen before test)
- **Optional 4th Judge:** `mistralai/Mistral-Small-3.2-24B-Instruct-2506` (4-bit on Colab A100) if dev throughput & quality checks pass.
- **Council Aggregation:** Strict majority of the scheduled panel casts a substantive verdict; ties/splits map to `review` and are routed for bilingual inspection (while preserving original council output for scoring).

### D. Statistical Rigor & Honest Bilingual Calibration
- **Cohen's κ (mandatory):** Unweighted 4-class `{direct, pivot, tie, review}` Cohen's κ for:
  - each judge's Round 1 vs. Round 2 swap consistency,
  - every pairwise judge combination in the Council (3×3 or 4×4 matrix),
  - each judge, `Jev`, and the Council vs. independent bilingual human decisions.
  - Always report **raw agreement, per-class counts, coverage (non-`review` rate), and explicit `undefined` if a rater is constant**; any mutually-decisive-only κ is labeled secondary.
- **Confidence Intervals:** 10,000-resample **paired bootstrap 95% CIs**, clustered by `article_id` / `scene_id`, for BLEU, chrF++, COMET, route deltas, Judge Council win/loss/tie/review rates, and directional interaction (`Δ_dir1 - Δ_dir2`).
- **Bilingual Calibration (Slide 15):** Target **20 dev + 40 frozen test** blind human labels per direction from an independent Turkish–Georgian bilingual reviewer. If unavailable for one or both directions, document the exact scope transparently (native Turkish fluency checks + English pivot audit) rather than overclaiming bilingual calibration.

---

## 5. Bonus Checklist

- [x] **Bonus #1:** Bidirectional evaluation (`tr_TR → ka_GE` & `ka_GE → tr_TR`, each with its own English pivot baseline)
- [x] **Bonus #2:** Specialized **`Jev`** judge (`jev-1.14.0`) with dev-calibrated confidence abstention
- [x] **Bonus #3:** Diverse **Multi-Model Judge Council** + full pairwise **Cohen's κ** matrix
- [x] **Bonus #4:** T5 target-language-tag backbone (`MADLAD-400-3B-MT`) + **FARABI-style LoRA adapter**
- [x] **Bonus #5:** Freshly authored **subtitle/dialogue diagnostic slice** (reveals, roles, context ambiguity)
- [x] **Bonus #6:** Standalone **Slide-19 reproducible test plan** ready for cross-group exchange (`docs/test-plan-for-partner.md`)
