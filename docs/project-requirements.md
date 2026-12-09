# Project 4 — Requirements, Evaluation Rubric & Bonus Opportunities

Distilled from the **NLP Final Lecture (Machine Translation – Part 2)** by **Yiğit Bekir Kaya** (İstinye Üniversitesi / İSÜ), recorded **2026-12-07**.

- Full verbatim transcript: [`materials/course/lecture-2026-12-07-transcript.md`](../materials/course/lecture-2026-12-07-transcript.md)
- Turkish quick checklist: [`materials/course/lecture-2026-12-07-project4-summary.md`](../materials/course/lecture-2026-12-07-project4-summary.md)
- Extracted slides: [`materials/course/slides/`](../materials/course/slides/)

> **Notice on official written instructions (`01:42:40`):** The instructor stated that a Blackboard announcement will follow, potentially ~4 days late due to midterm grading, and explicitly told students to **rely on the lecture presentation first**. Any subsequent Blackboard announcement or register screenshot should be saved under `materials/course/`.

---

## 1. Administrative Rules & Schedule

1. **Presentation deadline (`01:45:15`):** Next week (final session of the semester; no separate final exam mentioned).
2. **Class Register / Google Sheet (`01:43:45–01:44:45`):**
   - A **Project 4 tab** will be added to the same shared Google Sheet used for Project 3 (ASR).
   - Columns: **source language**, **target language**, **dataset**, and possibly **evaluation criteria**.
   - **Grade penalty:** Must be filled **before the presentation**; failing to do so results in **lower grades**.
3. **Unordered-Pair Uniqueness (`01:44:45–01:45:10`):**
   - No two groups may pick the same language pair as an **unordered tuple** (`{A, B}`).
   - Example given: if Group 1 picks `Arabic -> Persian`, Group 2 **cannot** pick `Persian -> Arabic`.

---

## 2. Core Mandatory Requirements (Baseline)

### 2.1 Language Pair & Problem Definition (Slide 11, Slide 19, `01:03:20`, `01:36:40`, `01:41:25`)
- Choose a **rare translation direction** written as an arrow (`Source -> Target`) with **two non-English endpoints** (English may appear *only* as the intermediate pivot, never as source or target).
- Specify exact **language varieties/dialects** (e.g., Belgian Dutch vs. Netherlands Dutch vs. Afrikaans; look up official dataset labels such as `Azerbaijani`).
- Provide a concrete **domain & real-world need** ("Who needs it?") plus **evidence that parallel data are scarce** (Slide 19).
- Select an appropriate **parallel dataset** for the chosen pair (analogous to Project 3 ASR).

### 2.2 Required System Comparison: Direct vs. English Pivot (Slide 11, `01:04:00`, `01:08:50`)
Evaluate and compare **both** routes on the **same held-out messages**:
1. **English-Pivot Baseline (2 passes):** `Source -> English -> Target` (the second translator reads the English output of the first).
2. **Direct Translation (1 pass):** `Source -> Target` (reads the source directly once).

Also analyze **directionality (Slide 12 & Slide 19)**:
- Reversing source and target creates a different task and can change the winning system (Slide 12 WMT26 Arabic–Indonesian news example: `Ar -> Id` winner `NERDS_NITS` 30.51 BLEU vs. `Id -> Ar` winner `FARABI` 18.72 BLEU).
- Explicitly explain **what would change if the direction were reversed**.

### 2.3 Evaluation Stack & Metrics (`01:06:15`, `01:21:00–01:29:00`, `01:35:45`, `01:40:20`, `01:41:50`)
1. **Corpus BLEU (baseline only):**
   - Mentioned alongside METEOR as classic MT metrics, but explicitly flagged as insufficient on morphologically rich or non-alignable languages and unable to catch role-reversals (*"Müze tabloyu belediyeye..."*) or source-copy failures with overlapping named entities.
2. **LLM-as-a-Judge (mandatory baseline — Slide 15, `01:24:00`):**
   - Must follow the **3-round evidence-based pairwise ordering protocol**:
     - **Pass 1 — Read the source:** Hide system names and reference; keep original source visible. Mark participants, actions, and details. Output **`A`, `B`, `tie`, or `review`** (low confidence -> human review). Use **ordering**, not raw uncalibrated scoring.
     - **Pass 2 — Swap A and B:** Repeat in a **fresh session** with `A` and `B` swapped. Check whether the same translation still wins (eliminates position bias; *"judging the judge"*).
     - **Pass 3 — Reveal the reference:** Check against the source; flag conflicts for **bilingual review**.
   - **Calibration (Slide 15):** Calibrate the judge against independent bilingual decisions on held-out items in each direction; inspect disagreements before trusting judge scores.
3. **Cohen's Kappa (mandatory with LLM-as-a-judge — `01:27:00`):**
   - Required disagreement/agreement metric whenever running LLM-as-a-judge (for swap consistency, judge-vs-bilingual calibration, and/or multi-judge agreement).
4. **Confidence Intervals (`01:35:45`):**
   - Must compute and properly present confidence intervals (instructor specifically warned against presenting unedited/missing CIs on the 4th presentation).
5. **Output-Language Check & Qualitative Error Analysis (Slide 18, `01:40:20`):**
   - Verify the output is actually in the target language (Slide 18 `QwenMT` copied Turkish `"O içer"` verbatim into Belgian Dutch and the benchmark's checker accepted it).
   - Include concrete qualitative error-analysis tables (`Model | Output | What happened?`) **at least in the repo** and highlight key cases in the presentation. Directly feeds the instructor's **"technical depth"** grading criterion.

### 2.4 Slide 19 Test-Design Checklist (`01:41:25`)
| Prompt | Required Documentation |
| :--- | :--- |
| **Who needs it?** | Source variety -> target variety, domain, and evidence that parallel data are scarce. |
| **What changes?** | Two systems or routes translating the same held-out messages. |
| **What counts as success?** | One concrete fact to preserve, a bilingual reviewer, and a reason to request more context (ambiguity / disambiguation, e.g., `"seal"` or `"O içer"`). |
| **Direction reversal** | What could change the choice of system if the direction were reversed? |

---

## 3. Bonus / Extra-Grade Opportunities

| Bonus Track | Lecture Timestamp / Slide | What It Requires |
| :--- | :--- | :--- |
| **1. Bidirectional Evaluation (`X -> Y` & `Y -> X`)** | `01:08:30–01:09:30`, `01:44:50` | Evaluate both directions, including the reversed English-pivot baseline (`Y -> En -> X`). |
| **2. `Jev` as Specialized Judge** | `01:23:30–01:24:45` | Try **`Jev`** (calibrated to output `"review"` on low confidence) in addition to standard LLM-as-a-judge. |
| **3. Multi-Model Judge Council + Kappa** | `01:27:00–01:29:00` | *"Bonus upon bonus"*: combine diverse judge models (e.g., GPT, Claude, Kimi, Astra; avoid expensive Fable), aggregate orderings, and report inter-judge Cohen's Kappa (prefer models that don't trivially agree all the time). |
| **4. Multilingual Tag / Adapter Approach** | `01:03:20`, `01:07:50` (Slide 12) | T5-style target-language token prompting (one-to-many / many-to-many) or FARABI-style LoRA/controller tuning on a frozen multilingual Transformer. |
| **5. Hard Language / Subtitle Translation** | `01:15:10`, `01:35:20` (Slide 17) | Tackling a notoriously tricky language (e.g., Chinese named entities) or subtitle translation (preserving dramatic reveals across SOV/SVO shifts) and proving the difficulty with concrete analysis. |
| **6. Cross-Group Test Exchange** | `01:41:30` (Slide 19) | Writing a reproducible test plan another group can execute and exchanging plans. |

---

## 4. Presentation Expectations ("Leave the Semester with a Bang")

- **Tell a story, don't just read numbers (`01:35:30`):** Explain the specific linguistic phenomena of the pair (pronoun gender ambiguity, morphology/agglutination, word-order shifts, named-entity literalism, semantic role swaps, target-language copying) using concrete examples.
- **Demonstrate technical depth (`01:40:40`, `01:28:40`):** Go beyond surface BLEU scores with calibrated 3-round LLM-as-a-judge evaluation, Cohen's Kappa, CIs, and structured error analysis.
