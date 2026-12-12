# Cross-group route test (Project 4, bonus 8)

From group **stray** (Turkish ↔ Georgian). One script, one command, any NLLB pair. It checks the three
things that went wrong for us and that BLEU did not show:

1. **Is the winner real?** Direct vs English pivot with *article-clustered* paired bootstrap CIs
   (FLORES sentences from the same article are not independent; clustering widens the CI).
2. **Which pivot step failed?** The script saves the English string, scores it against the human
   FLORES English, and re-runs pass 2 from the human English ("oracle pivot"). If the oracle pivot is
   still bad, the English→target model is the problem, not pass 1.
3. **Is the output really the target language?** (Slide 18.) Four checks that need no language-ID model:
   - *script share*: share of letters in the main script of the target references;
   - *unseen characters*: characters that occur in **no** target reference of the whole split
     (our case: NLLB wrote **Bulgarian in Georgian letters**; the archaic letters ჱ ჲ never occur in
     modern Georgian references, so this check found it while BLEU and script share looked fine);
   - *source copy*: the output is closer to the source than to the reference (sentence chrF++ ≥ 60);
   - *English leak*: the pivot output is a copy of the English intermediate.

## Run it

```bash
pip install torch transformers sentencepiece sacrebleu
# official FLORES-200 tarball: https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz
python route_test.py --flores-dir flores200_dataset --src <your X code> --tgt <your Y code> --n 200
```

Codes are NLLB codes (e.g. `arb_Arab`, `ind_Latn`, `azj_Latn`, `pes_Arab`). The test runs both directions
(`X→Y` and `Y→X`). The model, beam size and seed are fixed: `facebook/nllb-200-distilled-600M`, beam 4, seed `20261213`.
`--n 200` takes about 5 minutes on a 12 GB GPU. It writes `route_test_out/report.md`, `report.json` (with
every flagged item) and `outputs.json` (all outputs, including the English strings).

## What to send back

`report.md`, plus one line per flagged item that you read by hand. Use the Slide 18 format:
`Model | Output | What happened?`. Treat a flag as a reason to read the item, not as a verdict. Names and
numbers can legitimately produce unseen characters.

## Our own result (Turkish ↔ Georgian, n = 200)

See `runs/cross_group_test_tr-ka_n200_20261213/report.md`. The full-size study (N = 1,012) is in
`docs/results.md`.
