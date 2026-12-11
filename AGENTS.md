# AGENTS.md

This file holds context for any coding agent (Claude Code, Codex, Antigravity, Cursor, ...) working in this repo. **Read it before re-analysing any course material.** The final lecture recording (`NLP Final Lecture-20261207_095147-Meeting Recording.mp4`, 1:47:33) has already been fully transcribed verbatim and its Project 4 slides have been extracted under `materials/course/`.

## What this repo is

This repo is for **Project 4 (Machine Translation)** of the university NLP course (İstinye Üniversitesi / İSÜ, Instructor: **Yiğit Bekir Kaya**), done **solo** as group **`stray`** (İsmet Efe Balık), following the same experimental rigor and structure as our previous repo (`C:\Users\efeba\asr-project3`). Commit straight to `main`.

The task is to evaluate and compare machine translation on a **rare translation direction with two non-English endpoints (`Source -> Target`)**, contrasting a **direct translation route** (`X -> Y`, 1 pass) against an **English-pivot baseline** (`X -> English -> Y`, 2 passes) on the same held-out test items, evaluated with **corpus BLEU (baseline only) + 3-round LLM-as-a-Judge + Cohen's Kappa + confidence intervals + qualitative error analysis**.

## Status (updated 2026-12-10)

- **Bootstrap + Complete Official Spec + Harness ready:** Repo has the full lecture transcript (`materials/course/lecture-2026-12-07-transcript.md`), slides, **complete verbatim Blackboard announcement** (`materials/course/blackboard-announcement-p4.md`, posted 2026-12-10 01:38), design blueprint (`docs/design-blueprint.md`), partner test plan (`docs/test-plan-for-partner.md`), and tested `mtbench` harness (`src/mtbench/`, 8/8 unit tests passing).
- **Next steps:**
  1. Check the live **Project 4 tab** in the shared class Google Sheet and register source language, target language, dataset, and evaluation criteria immediately before presentation.
  2. Confirm bilingual reviewer access & API keys (`TYPESAFE_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN`), prepare/audit `FLORES-200` + license-clean OPUS splits.
  3. Run the **official NLLB baseline** (`facebook/nllb-200-distilled-600M`, 4 beams, Direct vs. English Pivot saving `eng_Latn`, both directions) + **FARABI-style LoRA adapter on frozen NLLB** (direct bonus comparison!) + optional `MADLAD-400-3B-MT` scale check + **Facts-as-a-Graph** bonus + **Subtitle reveal** bonus + **3-round LLM Judge Council + `Jev`** + **Cohen's κ + bootstrap CIs + qualitative error analysis**, then build the final report & presentation.

## Course Materials Already in Repo

- **Official Blackboard announcement (complete verbatim text + both tables):** `materials/course/blackboard-announcement-p4.md` & `materials/course/blackboard-announcement-p4-part1.png`
- **Requirements & rubric digest:** `docs/project-requirements.md`
- **Design blueprint & partner test plan:** `docs/design-blueprint.md`, `docs/test-plan-for-partner.md`
- **Turkish/English Project 4 checklist:** `materials/course/lecture-2026-12-07-project4-summary.md`
- **Full verbatim lecture transcript (10,416 words, timestamped):** `materials/course/lecture-2026-12-07-transcript.md`
- **Extracted slides (`materials/course/slides/`):**
  - `slide_11_project4_routes.jpg` — Give Project 4 a source and a destination (Direct 1-pass vs. English pivot 2-pass)
  - `slide_12_reversing_languages.jpg` — Reversing the languages changes the winner (WMT26 Ar–Id: `NERDS_NITS` 30.51 BLEU vs. `FARABI` 18.72 BLEU, frozen multilingual Transformer + small controller)
  - `slide_15_llm_as_judge.jpg` — Give the judge evidence it can check (3-round blind / swap / reference protocol + calibration)
  - `slide_17_hymt3.jpg` — `Hy-MT2` vs. `Hy-MT3` Chinese named-entity headline failure (*Xia Yuyu*)
  - `slide_18_o_icer_error_analysis.jpg` — Turkish -> Belgian Dutch (`"O içer"`, Last Translation Benchmark v1 item 1627: `Gemini 3.1 Pro`, `Claude Sonnet 4.5`, `QwenMT` source-copy bug)
  - `slide_19_design_first_test.jpg` — Design the first test for your pair (Who needs it? / What changes? / What counts as success? / Reverse-direction check)

## Official Blackboard Announcement — Baseline Methods & Bonuses (2026-12-10, Complete)

From `materials/course/blackboard-announcement-p4.md` (**"Use these methods unless you have a reason to change them. If you change one, say why in your presentation."**):

- **Google Sheet ("Project 4" tab is now live):** Fill in **source language**, **target language**, **data set** (and optionally **evaluation criteria**) **before presenting** — missing this (or forgetting the dataset) lowers the grade. Each unordered language pair belongs to one group only (`Arabic -> Persian` blocks `Persian -> Arabic`).
- **Official Baseline Methods Table:**
  - **Model:** `facebook/nllb-200-distilled-600M` from Hugging Face — one many-to-many checkpoint runs both routes so **the route is the only thing that changes**.
  - **Language tags:** Use NLLB language-and-script codes. Set the source code on the tokenizer (`tokenizer.src_lang`) and force the target code as the first generated token (`forced_bos_token_id`). Example: `Arabic -> Indonesian` uses `arb_Arab -> ind_Latn` (so `Turkish -> Georgian` uses `tur_Latn -> kat_Geor`).
  - **Direct route:** One call: `source -> target`.
  - **Pivot route:** Two calls with the same checkpoint: `source -> eng_Latn`, then `eng_Latn -> target`. **Save the English string**, so you can see which step made an error.
  - **Decoding:** **Beam search with 4 beams**, the same for both routes. **Record the decoding settings, the seed and the date.**
  - **Test set:** **Freeze the held-out items before you look at any output.** Run both routes on the same items.
  - **Metric:** **Corpus BLEU** on the same items for both routes — the floor that the judge must go beyond.
  - **Judge:** An LLM judge with the three rounds (blind -> fresh swap -> reveal reference). **Write the A/B mapping down and keep it hidden until all judgments are recorded.**
  - **Calibration:** A bilingual reviewer judges a held-out subset without seeing the judge's answers. **Report Cohen's kappa between the reviewer and the judge for each direction.**
  - **Logging:** Use the record tables from the lecture/project brief to log every run.
- **Official 8 Bonus Tracks ("The baselines come first. Each item below adds points on top of them, and the deeper you go, the more you get."):**
  1. **Both directions:** Run the reverse direction with its own English pivot baseline (`Y -> X` and `Y -> eng_Latn -> X`).
  2. **Train your own tagged model:** Fine-tune a many-to-many model on your pair with source and target tags, or train a small adapter on a frozen model (FARABI-style), and **compare it with the NLLB baseline**.
  3. **Jev as the judge:** Try **Jev (TypeSafe AI)** next to your LLM judge (trained to output `"review"` on low confidence; faster/cheaper). **The LLM judge stays the baseline.**
  4. **A council of judges:** Use several judges from **different vendors**, take the most common choice, and report **inter-judge Cohen's kappa** (prefer judges that do not agree too much).
  5. **Facts as a graph:** Turn a factual sentence into a small graph of **entities, relationships, and properties** before translating it.
  6. **Subtitle translation:** Translate subtitles without spoiling the **dramatic reveal** across word-order shifts.
  7. **A hard language:** Choose a language (e.g., Chinese) where names/structure cause many errors — points only if the presentation shows the actual trouble encountered.
  8. **Cross-group test:** Write a reproducible test another group can run on its own pair, and exchange tests (optional).

## Project 4 Hard Rules (check every proposal against these)

Full slide citations and transcript timestamps are in `docs/project-requirements.md`.

1. **Two non-English endpoints (`Source -> Target`):** Pick a **rare translation direction** where neither source nor target is English, and document evidence that parallel data are scarce. Specify exact language varieties/dialects (e.g., `Belgian Dutch` vs. `Netherlands Dutch`; use official dataset names like `Azerbaijani` when searching).
2. **Unordered-pair uniqueness in the class register:** Two groups cannot share the same language pair **even in reversed order** (if another group takes `A -> B`, we cannot take `B -> A`).
3. **Register in the shared Google Sheet before the presentation:** Fill in source language, target language, dataset (and eval criteria column if present) in the Project 4 tab. Missing this before the presentation incurs a **grade penalty**.
4. **Compare Direct vs. English Pivot on identical held-out items:**
   - **Baseline route (2 passes):** `X -> English -> Y`
   - **Direct route (1 pass):** `X -> Y`
   - Also explain **what changes if the translation direction is reversed** (`Y -> X`).
5. **Evaluation stack (mandatory baseline):**
   - **Corpus BLEU** (and METEOR / chrF++ where helpful) is **baseline only** — never rely on BLEU alone, especially for morphologically rich / non-alignable languages or outputs that copy source tokens/entities.
   - **LLM-as-a-Judge is mandatory** using the **3-pass protocol (Slide 15)**:
     1. *Read the source* (system names hidden, reference hidden): mark participants, actions, and details; output an **ordering** (`A`, `B`, `tie`, or `review`), not raw uncalibrated scores.
     2. *Swap A and B* in a **fresh session**: verify whether the same translation still wins (position-bias check / "judging the judge").
     3. *Reveal the reference*: check against the source and flag conflicts for bilingual review.
   - **Calibrate the judge** against independent bilingual decisions on held-out items in each direction; inspect disagreements before trusting scores.
   - **Cohen's Kappa is mandatory** whenever running LLM-as-a-judge.
   - **Confidence intervals:** Report bootstrap CIs cleanly and verify they are updated (instructor explicitly warned against leaving unedited/missing CIs on the 4th presentation).
   - **Output-language & qualitative error analysis (mandatory in repo & presentation):** Check that outputs are actually in the target language (Slide 18 `QwenMT` bug) and include concrete error-analysis tables (`Model | Output | What happened?`) — graded directly under **"technical depth"**.
6. **Slide 19 test-design framing:** Explicitly answer:
   - *Who needs it?* (source variety -> target variety, domain, evidence of scarce parallel data)
   - *What changes?* (two systems/routes translating the same held-out messages)
   - *What counts as success?* (concrete fact to preserve, bilingual reviewer, reason to request more context)
7. **Deadline:** **Presentations are next week** (final lecture was Monday 2026-12-07; final presentations next week conclude the semester). Tell a compelling story about real linguistic/evaluation failures in our pair — do not make the 4th presentation a dry score dump.

## Bonus / Extra-Grade Opportunities (explicitly mentioned by instructor)

- **Bidirectional evaluation (`X -> Y` AND `Y -> X`):** Doing the reverse direction as well (including its own `Y -> English -> X` pivot baseline) counts as an extra task and earns bonus credit.
- **Using `Jev` as a judge:** Standard LLM-as-a-judge is mandatory baseline; trying **`Jev`** (specialized judge calibrated for low-confidence `"review"` abstention; faster/cheaper via API) earns **extra grades**.
- **Multi-model Judge Council + Cohen's Kappa ("bonus upon bonus"):** Combine multiple diverse judge models (e.g., GPT, Claude, Kimi, Astra — instructor noted *not* to use Fable due to cost) that do not trivially agree all the time, aggregate via majority ordering, and report pairwise Cohen's Kappa.
- **Multilingual target-language-tag model / adapter training:** T5-style target-language token prompting (one-to-many / many-to-many) or FARABI-style training of a small controller/LoRA adapter on top of a frozen multilingual Transformer.
- **Challenging language / domain task:** Hard linguistic phenomena (e.g., Chinese named entities, subtitle translation preserving dramatic reveals) with documented evidence of the difficulty.
- **Cross-group test exchange:** Writing a reproducible test plan another group can carry out.

## Engineering & Reproducibility Conventions (carried over from `asr-project3`)

- **Strict split discipline:** Keep `train` / `dev` / `test` disjoint (document- or sentence-disjoint, verified with zero leakage). Tune prompts, decoding parameters (beam `K`), adapters, and judge rubrics strictly on **dev**. Freeze test configs (`frozen: true`) and run test once.
- **Raw predictions first:** Save raw system outputs (`predictions.jsonl`) and raw judge transcripts/verdicts keyed by item ID **before** any normalization or scoring.
- **Declared scoring & tokenization policy:** Pin exact `sacrebleu` signature/tokenizer (e.g., `13a`, `intl`, `zh`, `flores200` / `spm`), Unicode normalization, and script checks identically across all systems.
- **Pin everything:** Log exact model IDs & Hugging Face commit revisions (or API model IDs & dates), decoding settings (greedy vs. beam `K`), prompts, seeds, hardware, precision, and package versions in each run manifest.
- **Directory conventions:** `data/` and `checkpoints/` are gitignored (commit lightweight `data/manifests/`, `data/README.md`, `data/CLEANING.md`). Real runs in `runs/<name>_<ts>/` are committed; scratch/smoke runs in `runs/_*/` are gitignored.

## Local Environment

- **OS / Shell:** Windows 11, PowerShell (`;`, not `&&`).
- **GPU:** NVIDIA GeForce RTX 4070 SUPER (12 GB VRAM).
- **Tooling:** `uv` (`uv 0.9.29`), Python 3.13, `git`, `gh` CLI (authenticated as `Efeblk`), `ffmpeg`.
- **Previous project reference:** `C:\Users\efeba\asr-project3` (reusable patterns for `pyproject.toml`, `runs/` layout, bootstrap CI scripts, and `docs/` reporting).
