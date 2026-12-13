# Turkish ↔ Georgian machine translation: direct route vs. English pivot

COE025 Natural Language Processing, Project 4 (İstinye Üniversitesi, instructor Yiğit Bekir Kaya). Solo group **`stray`** (İsmet Efe Balık).

We translate between **Turkish (`tur_Latn`, Türkiye Turkish)** and **Georgian (`kat_Geor`, Mkhedruli script)** in both directions and compare two routes on the same frozen test items:

- **Direct** (1 pass): `tur_Latn → kat_Geor`
- **English pivot** (2 passes, the baseline): `tur_Latn → eng_Latn → kat_Geor`, with the English string saved for every item

The official baseline model is `facebook/nllb-200-distilled-600M`, beam 4, for both routes, so the route is the only thing that changes.

## Who needs this, and why it is a rare direction

Türkiye and Georgia share a land border, heavy trade and tourism traffic, and a Georgian minority in Türkiye; Turkish↔Georgian text (signage, public-service notices, news, subtitles) is usually produced through English or not at all. Parallel data are scarce: on OPUS (queried 2026-12-09) `tr–ka` has 1,367,177 raw alignment pairs, against 276,508,922 for `tr–en` and 16,075,839 for `ka–en`, and almost all of the `tr–ka` pairs are noisy web-mined text. Details: [`data/README.md`](data/README.md).

**What counts as success:** a translation that keeps the participants, actions, numbers and named entities of the source, is written in the target language and script, and keeps what Turkish marks and English does not (siz/sen formality, the evidential `-mış`, gender-neutral `o`).

## Data

| Set | Size | Use |
|---|---|---|
| FLORES-200 `devtest` | 1,012 sentences per direction, 281 source articles | Frozen test set. All headline numbers. |
| FLORES-200 `dev` | 997 sentences | Harness sanity checks only (adapter checkpoints were chosen on the OPUS adapter dev split) |
| Judge sample | 200 devtest items (same IDs both directions, seed 20261209) | 3-round LLM judges |
| Human calibration | 40 judged items per direction | Cohen's κ, reviewer vs. judges |
| OPUS `tr–ka` adapter data | 27,192 raw pairs (KDE4, GNOME, Wikimedia, Tatoeba; license-traceable) → 14,145 train / 596 dev cleaned pairs = 28,290 / 1,192 bidirectional examples | LoRA adapter and full fine-tune. 0 overlap with FLORES dev or devtest. 89% KDE4 UI strings; 14% have no Georgian letters on the Georgian side (audit and a script-filtered retrain: [`data/CLEANING.md`](data/CLEANING.md) §4). |
| Subtitle slice | 16 Turkish one-line scenes (written by an AI assistant for this project, 3 adapted from lecture examples; all 16 judged natural by the native-Turkish author), each with one fact to preserve; English glosses; **no Georgian reference** | Dramatic-reveal / phenomenon check, judged by fact preservation, not BLEU |

`data/` is gitignored; manifests, item IDs and the overlap audit are committed under [`data/manifests/`](data/manifests/).

## Main results (all numbers: [`docs/results.md`](docs/results.md))

FLORES-200 devtest, N = 1,012, beam 4. Brackets: 95% article-clustered paired-bootstrap CIs (10,000 resamples). `*` = the CI of the difference excludes 0.

| Model | Direction | Direct BLEU | Pivot BLEU | Δ BLEU (D−P) | Δ chrF++ (D−P) |
|---|---|---|---|---|---|
| NLLB-600M (official baseline) | tr→ka | 24.57 | 25.92 | −1.35 [−1.95, −0.76] * | −1.10 [−1.66, −0.55] * |
| NLLB-600M (official baseline) | ka→tr | 18.69 | 19.84 | −1.15 [−1.76, −0.53] * | −0.80 [−1.32, −0.29] * |
| NLLB-3.3B | tr→ka | 29.54 | 28.57 | +0.97 [+0.21, +1.75] * | +1.61 [+0.89, +2.38] * |
| NLLB-3.3B | ka→tr | 23.49 | 24.86 | −1.36 [−2.09, −0.64] * | −1.28 [−1.87, −0.70] * |

What we found:

1. **The English pivot writes Bulgarian in Georgian letters.** In pass 2 (English→Georgian) NLLB sometimes produces Bulgarian Cyrillic mapped letter-by-letter onto the Georgian alphabet, including archaic letters (ჱ ჲ) that modern Georgian does not use. A Unicode-script check passes these outputs. NLLB-600M pivot: 7/1012 FLORES items and 8/16 subtitle scenes; NLLB-3.3B pivot: 39/1012. The direct route and our adapters: 0. Feeding the human English into pass 2 (oracle pivot) still triggers it (600M 4/1012, 3.3B 34/1012), so the bug is in English→Georgian itself, not in pass-1 errors. Banning archaic-letter tokens hides the tell but 3.3B still writes Bulgarian in 22/1012 outputs. A Russian pivot removes it entirely. Evidence and decoded examples: [`docs/error_analysis.md`](docs/error_analysis.md) §A.
2. **The BLEU winner depends on model size and direction.** At 600M the pivot wins both directions by about 1.2 BLEU; at 3.3B the direct route wins tr→ka (BLEU and COMET) while the pivot still wins ka→tr. The 600M gap is stable across beam 1, 4 and 8.
3. **Judges see no significant route difference at 600M.** Main judge gemini-3.8-flash, 3 rounds (blind, fresh-session swap, reference reveal) on 200 items: net direct − pivot −0.065 [−0.164, +0.036] (tr→ka) and −0.070 [−0.160, +0.020] (ka→tr); swap κ 0.73 / 0.71; it picks the first-shown candidate 54% of the time [52–56%], and the swap rule sends those inconsistent items to `review`. Open-weight judges (Qwen3-32B, Gemma-3-27B, Phi-4) are unreliable on Georgian (swap κ −0.11 to 0.19, first position picked 55–77% of the time).
4. **On subtitles the pivot loses the fact.** The direct route keeps the scene's key fact in 12–13 of 16 scenes, the pivot in 5 of 16 (Gemini as fact checker; exact McNemar p = 0.016 at 600M, 0.008 at 3.3B; with Jev as checker the gap is smaller and not significant). Most of the pivot's misses are scenes where it did not write Georgian at all (pseudo-Georgian); among scenes where both routes wrote Georgian the difference is not significant. The English step also loses siz/sen formality and gender neutrality; both routes lose `-mış`. The fact checks are LLM judgments with no human check.
5. **Training our own adapter helps a little; full fine-tuning does not.** A FARABI-style LoRA adapter (r = 16, 0.38% of parameters) on frozen NLLB-600M: +0.58 BLEU tr→ka (significant), +0.30 ka→tr (not significant). Full fine-tuning on the same data is significantly worse than the adapter in BLEU in both directions. Retraining the adapter on only the pairs whose Georgian side is actually Georgian (7,442 of 14,145) adds another +0.38 BLEU tr→ka (significant; COMET also up) and leaves ka→tr unchanged.

## Evaluation protocol

- **BLEU** (sacrebleu `tok:flores200`) and **chrF++** as the floor; **COMET** (`Unbabel/wmt22-comet-da`) as a learned metric. Scoring policy: [`configs/scoring.yaml`](configs/scoring.yaml).
- **Output-language audit**: script share, source copy, English leak, and the pseudo-Georgian detectors (archaic letters + decoded-Bulgarian function-word share).
- **LLM judge, 3 rounds** (Slide 15): blind A/B, fresh-session swap, then reference reveal; answers are `A`, `B`, `tie` or `review`. The A/B key was hidden (gitignored, SHA-256 committed in `runs/calibration_nllb600m_20261211/ab_mapping_SHA256.txt`) until every LLM judgment was recorded. Caveats in [`docs/results.md`](docs/results.md) (human calibration): the judge round files carry the mapping, and the two directions share one key, which was opened for the tr→ka import before the ka→tr labels were given.
- **Council** (bonus 4): Gemini + three open-weight models from different vendors, strict majority, pairwise κ. **Jev** (bonus 3, TypeSafe `jev-1.14.0`) is reported next to the main judge.
- **Human calibration, a declared deviation.** No Turkish–Georgian bilingual reviewer was available. The author (native Turkish, no Georgian) labelled 40 blind items per direction: tr→ka with literal Turkish back-translations of the Georgian candidates, ka→tr against the professional Turkish reference with the Georgian hidden. This calibrates the judge's meaning judgments, not its reading of Georgian. Cohen's κ vs. the main judge (article-clustered 95% CI): 0.25 [0.09, 0.40] / 0.20 [0.08, 0.34] over all four labels, 0.48 [0.18, 0.77] / 0.67 [0.33, 1.00] on items both decided (n = 23 / 17); all 40 items are Wikinews; most disagreement is the judge abstaining. Disagreements are read item by item in [`docs/error_analysis.md`](docs/error_analysis.md) §F.

## Bonus tracks

| # | Track | Where |
|---|---|---|
| 1 | Both directions, each with its own English pivot | `docs/results.md` §1 |
| 2 | Own tagged model: LoRA adapter on frozen NLLB-600M and 3.3B; full fine-tune | §2, §9 |
| 3 | Jev next to the LLM judge | §5, §10 |
| 4 | Judge council with inter-judge κ | §5 |
| 5 | Facts as a graph (Qwen3-32B, 50 items) | §6 |
| 6 | Subtitle slice with dramatic reveals | `docs/error_analysis.md`, `runs/subtitle_phenomena_check_20261211.json` |
| 7 | Hard language: the pseudo-Georgian failure, entity spelling | §3, §7, §8; `docs/error_analysis.md` |
| 8 | Cross-group test another group can run | [`cross_group_test/`](cross_group_test/) |

## Reproduce

```powershell
uv sync
uv run pytest -q
uv run mtbench prepare-data --pair-config configs/pair_tr_ka.yaml
uv run mtbench translate --pair-config configs/pair_tr_ka.yaml --input-jsonl data/processed/flores_test_tr-ka.jsonl --direction tr-ka --route direct --system-id nllb600m-direct --output-dir runs/_repro_direct_tr-ka --frozen
uv run mtbench translate --pair-config configs/pair_tr_ka.yaml --input-jsonl data/processed/flores_test_tr-ka.jsonl --direction tr-ka --route pivot --system-id nllb600m-pivot --output-dir runs/_repro_pivot_tr-ka --frozen
uv run mtbench score --pair-config configs/pair_tr_ka.yaml --direction tr-ka --system-a runs/_repro_direct_tr-ka/predictions.jsonl --system-b runs/_repro_pivot_tr-ka/predictions.jsonl --output-json runs/_repro_score_tr-ka.json
uv run python scripts/build_results.py
uv run python scripts/build_error_analysis.py
```

Every run directory under `runs/` holds the raw `predictions.jsonl` (pivot runs also store the English string) and a `manifest.json` with the checkpoint, decoding settings, date and hardware. Beam decoding is deterministic, so translation runs have no sampling seed; seed 20261209 fixes the judge sample, the A/B order and the bootstrap. The Hugging Face commit is recorded for local runs; Colab runs record the model ID only, and a few early run directories have no manifest. Judge runs store every round's raw verdict in `judge_rounds.jsonl`. Re-scoring needs only the committed files; translation needs a GPU, judging needs API keys in a gitignored `.env`.

## Repository layout

- `src/mtbench/` — harness: data preparation, translation routes, LoRA training, scoring with clustered bootstrap, judges and κ.
- `configs/` — pair, scoring and judge configurations (`pair_tr_kk.yaml` is an unused backup pair).
- `scripts/` — ablations, audits, COMET, calibration import, report builders, Colab drivers.
- `runs/` — frozen outputs, scores and judge transcripts.
- `docs/` — [`results.md`](docs/results.md), [`error_analysis.md`](docs/error_analysis.md), [`project-requirements.md`](docs/project-requirements.md), [`design-blueprint.md`](docs/design-blueprint.md).
- `recipes/calibration_page/` — the blind A/B labelling page used for human calibration.
- `cross_group_test/` — standalone route test for other groups.
- `materials/course/` — lecture transcript, slides and the Project 4 announcement.
