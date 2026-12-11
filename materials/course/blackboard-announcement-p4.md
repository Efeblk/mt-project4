# Blackboard Announcement — Project 4: baselines and bonus points

- **Posted:** `2026-12-10 01:38` (İstinye Üniversitesi Blackboard, Course `_39062_1`, Announcement `_80982_1`)
- **Screenshot (Part 1):** [`blackboard-announcement-p4-part1.png`](blackboard-announcement-p4-part1.png)
- **Full text & tables extracted verbatim from Blackboard on `2026-12-10`.**

---

## Verbatim Announcement

**Title:** Project 4: baselines and bonus points

Dear students,

Last week was our last lecture. Next week you present Project 4, and the semester ends.

The lecture slides hold the full instructions. Read them first. This announcement lists what I promised in class: what every group must do (the baselines), and what earns extra points (the bonuses).

### Before you start: fill the sheet

I added a Project 4 tab to the same sheet we used before. Write your source language, target language, and data set. You can also add your evaluation criteria, so groups can learn from each other.

- Fill the sheet before you present. A group that doesn't fill it out gets a lower grade. Last time, one group forgot to add its data set.
- Each language pair belongs to one group only. The pair counts in both orders. If one group takes Arabic → Persian, no other group can take Persian → Arabic.

### Baselines: every group must do these

1. **Pick a rare direction with two non-English endpoints.** Start from a problem: who needs this translation? Do not pick a random pair.
2. **Compare two approaches on the same inputs.**
   - a. **Pivot:** translate the source into English, then translate the English into the target. Example: Arabic → English → Indonesian.
   - b. **Direct:** one model translates the source straight into the target. Example: Arabic → Indonesian.
3. **Treat BLEU as the floor.** Report it, then go beyond it. BLEU fails on morphologically rich languages and on pairs that do not align word by word.
4. **Use an LLM as a judge.** Run each comparison in three rounds:
   - a. **Round 1:** hide the system names and show the source. The judge answers `A`, `B`, `tie`, or `"review"` (low confidence, so a human must check).
   - b. **Round 2:** in a fresh session, swap `A` and `B`. If the judge keeps its choice, it shows no position bias.
   - c. **Round 3:** reveal the reference and judge again. Flag every conflict for bilingual review.
5. **Calibrate the judge.** Compare its decisions with independent bilingual decisions on held-out items, separately for each direction. Report Cohen's kappa, and read the disagreements before you trust the score.
6. **Tell the story in your presentation.** Show the problems you hit and how you dealt with them. A table of scores alone is not enough.

### Baseline methods: how to run the baselines

*Use these methods unless you have a reason to change them. If you change one, say why in your presentation.*

| Part | Baseline method |
| :--- | :--- |
| **Model** | `facebook/nllb-200-distilled-600M` from Hugging Face. One many-to-many checkpoint runs both routes, so the route is the only thing that changes. |
| **Language tags** | Use NLLB language-and-script codes. Set the source code on the tokenizer and force the target code as the first generated token (`forced_bos_token_id`). Example: Arabic → Indonesian uses `arb_Arab` → `ind_Latn`. |
| **Direct route** | One call: `source → target`. |
| **Pivot route** | Two calls with the same checkpoint: `source → eng_Latn`, then `eng_Latn → target`. Save the English string, so you can see which step made an error. |
| **Decoding** | Beam search with 4 beams, the same for both routes. Record the decoding settings, the seed and the date. |
| **Test set** | Freeze the held-out items before you look at any output. Run both routes on the same items. |
| **Metric** | Corpus BLEU on the same items for both routes. This is the floor that the judge must go beyond. |
| **Judge** | An LLM judge with the three rounds above. Write the A/B mapping down and keep it hidden until all judgments are recorded. |
| **Calibration** | A bilingual reviewer judges a held-out subset without seeing the judge's answers. Report Cohen's kappa between the reviewer and the judge for each direction. |

*The 90-minute lecture slides show this setup step by step: the pivot and direct routes, the forced target tag and the record tables. Use the record tables in the project brief to log every run.*

### Bonus points

*The baselines come first. Each item below adds points on top of them, and the deeper you go, the more you get.*

| Bonus | What you do |
| :--- | :--- |
| **Both directions** | Also run the reverse direction, with its own pivot baseline. If you did Arabic → Indonesian, add Indonesian → Arabic and Indonesian → English → Arabic. A reversed direction is a different task. |
| **Train your own tagged model** | Fine-tune a many-to-many model on your pair with source and target tags, or train a small adapter on a frozen model (as the FARABI team did for Arabic), and compare it with the NLLB baseline. It is much harder. |
| **Jev as the judge** | Try Jev (TypeSafe AI) as a judge next to your LLM judge. It is trained to say `"review"` when its confidence is low, and it is often faster and cheaper. The LLM judge stays the baseline. |
| **A council of judges** | Use several judges from different vendors and take the most common choice. Report kappa between the judges. Pick judges that do not agree with each other too much: if two judges always agree, you do not need the second one. |
| **Facts as a graph** | Turn a factual sentence into a small graph of entities, relationships and properties before you translate it. |
| **Subtitle translation** | Translate subtitles without spoiling the dramatic reveal. Word order differs between languages, so a line-by-line translation can move the reveal to the start. |
| **A hard language** | Choose a language such as Chinese, where names alone cause many errors. You get the points only if your presentation shows the trouble you had. |
| **Cross-group test** | Write a test that another group can run on its own pair, and exchange tests. This is optional. |

Please follow Blackboard for more announcements. See you at the presentations.
