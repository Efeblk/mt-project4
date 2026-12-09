# NLP Final Lecture — Full Verbatim Transcript

- **Course:** NLP (Final Lecture — Machine Translation, Part 2)
- **Instructor:** Yiğit Bekir Kaya (İstinye Üniversitesi / İSÜ)
- **Date:** 2026-12-07
- **Duration:** 01:47:33
- **Source Video:** `C:\Users\efeba\Downloads\NLP Final Lecture-20261207_095147-Meeting Recording.mp4`
- **Project 4 Guide & Checklist:** [lecture-2026-12-07-project4-summary.md](lecture-2026-12-07-project4-summary.md) | [docs/project-requirements.md](../../docs/project-requirements.md)

## Lecture Timeline (with Project 4 Highlights)

| Time | Topics | Project 4 / Grading Relevance |
| :--- | :--- | :--- |
| `00:00:00 - 00:10:00` | Dutch-German false friends, word-by-word failures, phrase-based Statistical MT, Arabic->Turkish intro | Background theory |
| `00:10:00 - 00:20:00` | Word-order differences, LSTM encoder-decoder, teacher forcing vs. exposure bias, Bahdanau attention | Brief note at `~00:19:55` on using Bahdanau attention |
| `00:20:00 - 00:30:00` | ASR (CTC & Whisper) vs. MT, Encoder-Decoder Transformer walkthrough (self/masked/cross-attention), `<EOS>` loops | Background theory |
| `00:30:00 - 00:52:45` | Transformer runaway generation (`00:30-00:31`), followed by **20-minute break (silence)** | None |
| `00:52:45 - 01:00:00` | Greedy decoding vs. Beam Search (`K`), multilingual models sharing parameters, target-language tags (T5) | Background theory |
| `01:00:00 - 01:10:00` | Target-language tags as prompting, **Project 4 routes (Direct vs. English Pivot)**, **WMT26 directionality (`NERDS_NITS` vs `FARABI`)**, BLEU limits, LLM-as-judge & expert distillation | **CORE PROJECT 4 SPEC (`01:03:20 - 01:09:30`)** + multilingual & bidirectional bonuses |
| `01:10:00 - 01:20:00` | Complex Turkish->English example (*Müze tabloyu belediyeye...*), knowledge graphs, SOV word order, subtitle translation, why BLEU picks the wrong translation | Subtitle translation **bonus** (`~01:15:10`); why BLEU alone fails |
| `01:20:00 - 01:30:00` | **3-round LLM-as-judge protocol** (blind -> swap A/B -> reveal reference), **`Jev` judge**, calibration, **Cohen's Kappa**, multi-model **Judge Council** | **MANDATORY LLM-as-judge + Cohen's Kappa**, **`Jev` extra grade**, **Judge Council bonus** (`01:23:30 - 01:29:00`) |
| `01:30:00 - 01:40:00` | Ambiguity & context (`seal` -> *mühür* vs *fok*), `Hy-MT2` vs `Hy-MT3` (*Xia Yuyu*), dialects/variants, Turkish->Belgian Dutch (`O içer`) | **Presentation storytelling & confidence intervals** (`01:35:20`), hard-language bonus |
| `01:40:00 - 01:47:33` | `QwenMT` error analysis, **"technical depth" metric**, **Slide 19 Project 4 test design**, **Student Q&A** (instructions, datasets, Google Sheet, uniqueness, next week's presentations) | **PROJECT 4 Q&A, SHEET RULES, DEADLINE & PENALTY (`01:40:00 - 01:45:35`)** |

---

## Verbatim Transcript

### [00:00:00 - 00:10:00] (chunk_00)

Yeah. I guess we start. All right.

So again, this is our last lecture of this semester, okay? All right. So let's proceed with the last lecture about machine translation, which is the second part actually, because the first part was what? About the problem presentation. Because we always start with understanding what the actual problem is, what we are trying to achieve, and then we proceed with the methods, okay?

So let's look at the Dutch examples about the weather this time, right? Last week we focused only on Turkish, a little bit Dutch maybe, etc., but today we will discuss more languages, okay?

So a Dutch weather reporter needs a German translation this time, okay? And Dutch and German are called "false friends." So that means they are like fake friends. Why? Because most of the words are very similar, but when we have phrasal verbs—or phrasal phrases actually, longer sequences—then it might change between languages, and if we translate them word by word, we will make mistakes, okay? And let's see about what can go wrong with these examples, okay? But before that, let me—okay.

"Het water kookt." Okay? So when we translate it to German, for example: "Das Wasser kocht." Okay? So this is actually, if you translate it word by word to English, of course, you might guess it: it is "the water cooks," okay? Because here, how Germans think about water is: we use boiling water for cooking, so it is cooking, okay? So here you see, even the verb is sometimes a little bit interesting, okay? But it means "the water boils" actually, okay? "Kochen" or "koken" is not cooking this time, but boiling. Okay, there is no separate word for boiling in German, okay? So each Dutch word has a German partner. So here, there is no problem.

How about this: "Het regent pijpenstelen." Okay? So again, this is some phrase, okay? So now we translate it word by word to German, and we say: "Es regnet Pfeifenstiele." Okay? "Pfeifenstiele" is "pipe stems," okay? So if you translate it word by word, also it is not a phrase in German; it's a phrase in Dutch, okay? Okay, you can, as you see, translate it word by word, okay? But it will be completely wrong in German too, okay? Also, "it is raining pipe stems," but actually it means "it is raining a lot," right? Actually.

So let's see what the problem is, right? So now we are venturing into statistical machine translation, okay? So this is the first step, okay? Then we will proceed with the neural machine translation, but first let's look at the statistical one, okay?

So keep the Dutch rain expression together. A phrase table from translated text supplies possible German renderings—renderings are translations here, okay? So we can think like, right, if we have phrases, we can keep a database, right? Simple lookup table. Table, database—the same thing. So if we detect a phrase, we can just use the translation from the other language, right? So it will be really easy, and let's look at those, for example.

"Het regent pijpenstelen." Okay? So we rank the candidates: which fits the Dutch and sounds German, okay? Again, "sounding German"—sounding German means basically that we have a language model in German and we have a sentence, and sounding in a language means the likelihood of that sentence appearing in that language is high, okay? So it is like P(x) here, okay? x is our target sentence, and P(x) is the likelihood of that sentence appearing in that language, okay? So German is our target language, and it's actually P(y)—because of that it's P(y), okay?

And the source language is Dutch, and for example "Het regent pijpenstelen" is the P(x), for example, right? The probability of having this sentence in Dutch is P(x), and what we are trying to achieve is actually finding P(y | x), right? So this is our x, this is our y; we are trying to find the probability of having this German translation given the Dutch input, right? And to do that, of course, we need the probability in the target language—actually in the source language—and then a translation model, okay?

So okay, we rank the candidates, and what we want to choose is not word-by-word translation, but "Es regnet in Strömen." Okay? This is what we are trying to get actually. This is another phrase in German, and again "it is pouring" is again the English phrase for it in German, okay? Because "Strömen" is like streams, okay? It is also not word-by-word translation into English, you see? So phrases are a little bit tricky.

And the statistics—if we just use word-by-word statistics, it also won't help us; this is what it's trying to explain basically. We need a table-based approach, okay? And how do we even create those tables, right? So at the beginning, of course, people created this by hand, okay? Because if you think about it, people thought that it is possible to map out all the common phrases at least, right? And it's not a bad approach actually. If you think about it, there are so many known phrases in English and also in German, so you might create a table, but it required a lot of human work. Also, how about the Gen Z language, right? So now it's a completely different table, right? So the tables are constantly changing, and some of the phrases are getting out of date—for example, you are not using some of the phrases actually in the modern language, but they are still on the table, so you might pick them, okay? The probability of a sentence appearing in a modern language also changes constantly, right?

So a decoder searches combinations of stored phrases, okay? An unfamiliar expression may leave it piecing words together again, sure, right? So that means if your expression, your sentence, is not appearing in a table, then of course you will still end up stitching pieces together, okay? So it only works if you have a common phrase of course, okay?

So Arabic, okay? So "Ghadan faqat" ("gadan fakat"), okay? Means "only tomorrow." Okay, most of you know it already, right? And if you think about it in the Turkish order, it is like "yalnızca yarın." Literally—

---

### [00:10:00 - 00:20:00] (chunk_01)

only tomorrow. Okay? This is the literal one-by-one translation. Only... okay. "Yalnızca" or "yalnız", okay, both of them are correct for "only" by the way, okay? But here "yalnızca", okay? "Yarın" is tomorrow, there is no different word for it, okay? Literally, "only tomorrow". But the Arabic is a little bit different, right? So, "ghadan" is again, after the "ghadan" comes "faqat". And again it is "tomorrow only" this time. Not "only tomorrow", right? The phrase is upside down, or the order changed.

So what happens? We now update the memory with this. We keep a summary after each of the word. And now decoder writes it: write "yalnızca yarın". Like this. This is what we want to have, right? "Only" and "tomorrow". Even if we have "tomorrow" and "only". We need to have a model that updates the memory with this order.

So we have LSTMs, right? Learns what to keep or forget, if you remember, right? With the sequence. In this design, the decoder receives just the final source summary. So that means we don't receive word by word, but the whole summary of the sentence in the last token, right? If you remember the LSTMs, right? We have, for each of the places, some gates, they are in a sequence, and at the end, what do we get? We get an embedding that is about the whole sentence as a summary. So it is very useful for us, right? Because if we check the orders, then we will try— need to translate it something like "tomorrow only". But instead, we, with the encoder, we turn this sentence into a representation in the embedding space, and from that embedding space we decode the target language one by one. Okay?

So for that we don't even need transformers yet, LSTM works fine. But LSTM, of course, had shortcomings, if you remember, right? We cannot use it for longer sequences. Yeah?

And another interesting method here, okay? Very clever method, by the way, called teacher forcing. Okay? The teacher forcing changes the next input. Okay? It's a technique, it's a clever technique, it's like a shortcut, okay?

So German, in German we say "Sie singt". Okay? "Sie", in German, can be "she" or "we". Okay? Both of them possible. But the moment we say "Sie singt", it is impossible to— "Sie" to be "we", because "Sie"... "they" actually, "Sie" is "they", not "we". "Sie" can be— if they say "Sie singen", then we understand "they sing". Okay? But when we say "Sie singt", then it is definitely "she sings". Okay?

And it has a Dutch reference: "zij zingt". Okay? This is the correct one. Okay? And let's say if the decoder guesses "wij" instead of "zij", and of course it means "we", eh, it is wrong, right? So the— our first prediction was "wij", but it was actually "zij". Yeah? Because the "Sie" can be actually "they", but our decoder decided— maybe it is in the beginning of the training, right?— that it is "wij". So it's an error, because the reference says "zij".

So what happens? During the training time, we feed the reference word, "zij", instead of the predicted word, "wij". Right? So instead of feeding the model with the wrong prediction during the training time, we feed the reference word, so that we keep the error in a balance during the training, and it becomes stable instead of going crazy, right? Because just imagine, if we have an error in the first token, rest of it will depend on that first token, right? And the second token will be— if the first token is wrong, second token will be more wrong. And the third one? Even wronger! It will be crazy. So instead of— instead, we still— we already know what the correct token is. At each time, we let the decoder predict something, but for the next step, we intercept and we put the actual reference word, and we replace it, then let the other decoding step run. Okay? So it's actually very clever.

And then we calculate the next target, and it is "zingt". Okay? Because since we feed it already "zij", it can predict "zingt". Okay? Otherwise, what happens?

So during the generation time, of course, we won't have any references, right? Because it's generation this time. It is not training. So we don't have labels, we don't have data— the reference anymore in generation. So we need to feed the model's own word instead. So what happens? If during the generation time it outputs "wij", now it will generate the next token based on the previous generation. So what happens? It becomes "wij zingen". Why? Because we picked "wij". So "wij" means "we". If "we", "we sing". So the plural form of the word is now much more likely. So what happens? By just making a mistake in the first token, we screwed up, basically, right? After this point, the error will compound with every token we generate. So in order to prevent it at least during the training time, we force the teacher. Yeah?

So during the teacher forcing, the learner practices the next word after the reference prefix. So that— in short, that means we put the reference instead of the predicted one. During generation, an early mistake can steer the rest of the sentence. Right?

So again, now we have another thing called Bahdanau attention, okay? Bahdanau or something, okay? Lets decoder look back this time. Now we can also look in other direction in the attention, okay? So add a name to Arabic message this time: "ghadan faqat ya Sami". Okay? So "only tomorrow, Sami", okay? So where is the date? So let's see.

Again, we keep each position this time: "ghadan faqat ya Sami". But after Turkish word "yalnızca", right? Now we need to compare the decoder with each of the position. So this is the Bahdanau attention. We are looking back, not just the front, but also to back, to understand what should come after this. So now we can predict the date, give "ghadan" the most weight to get the time information, and we get the "yarın", meaning "tomorrow". Okay?

So it— at each target step, attention— the attention mechanism— mixes the source positions with fresh weights. Okay? When generating the name, it can now shift toward "Sami", because "Sami" is a name, right? This is what we want. So that means when we are generating an entity, okay? Then we need to find the related position in the target language first, okay? To do that, we need to look back, because it might not appear in the same position. So each time we need to look back. And we call this Bahdanau attention, and you will use it in your projects.

### [00:20:00 - 00:30:00] (chunk_02)

Okay?

And now some Persian. So what carries over from speech recognition? If you remember the previous cycle, let's see the relationship between the automatic speech recognition and machine translation, because these are actually both translations, right? This— the automatic speech recognition is actually a translation from a modality to another one. Okay? But still a translation, actually. Okay? Transformation, translation, the same. Let's see how they are parallel. Okay?

So Persian: "man chay minusham". Okay? That means "I drink tea". Okay? So the Persian words occur in the order, if we again translate one by one: "I tea drink". Okay? So it is again the same problem, right? It— this is definitely wrong if we order it like this. So if you remember the week nine's CTC, right? So read speech frames in time order, merge adjacent repeated labels, and remove blanks to recover the transcript. Because if you remember, what do we have? We— whenever we are reading speech, it will create lots of repeated characters, right? So what did we do? We combined them, we squeezed them together, we merged them. Okay? So how do we use it?

Let's say we are translating from Persian to German. Okay? "Ich trinke Tee" is the thing we are trying to actually get, right? "I drink tea". So you see the order with— is the same with the English, of course. But for "trinke" ("drink"), use the last Persian word instead. Okay? For "Tee", look back to the middle. So we are looking in the middle. And "chay" is the word we are looking for. Right?

So Whisper offers a closer ASR parallel. Okay? So encode the audio, then generate text using attention. Okay? Here, the encoder reads the Persian text. Again, we need to read the whole Persian text, and then after that we can decide the translation. Okay? The same.

Again: "cheragh roshan ast". That means "the light is on". Okay? So now we follow the word through a transformer this time. Okay? Because the pinnacle of translation is basically transformers, right? This is why the transformers are invented in the first place.

So again, "roshan" is the light, actually, here again, right? The German now begins with "Das Licht ist". Okay? So that means now we are here. Okay? If you remember the transformer structure, this is also an input, right, to our system. In the right, we have the decoder part, and this is the input so far to this decoder. Okay? What happens if it is decoder-only? It was the GPT, if you remember. And now it is encoder-decoder, the complete transformer. Okay? Also, we have the input— the whole Persian sentence— here. So you see we have two inputs at the same time, right?

Because it works like this: we first get the whole input in the source language, then we generate one by one in the target language, and every time we generate a new token, we get that and we append it to our input to our decoder. Yeah? So we already generated "Das Licht ist". Okay? This is the point.

And encoder self-attention is: the source words read one another. So we have the self-attention; that means we have an attention in the Persian sentence. Okay? This is what self-attention means. So it's like we are trying to understand the relationships— oh, the snow is heavier, nice. So we are trying to understand the relation in the Persian sentence first, right? This is the self-attention. So what happens here in the Persian sentence, and we have the German sentence. Now let's see what happens.

So we have the decoder cross-attention this time, right? Reads source states and focus on "roshan". So "roshan" means "it is lit". So the— so it is— there's a light on it. Okay? And with this "roshan" word, okay, we are trying to understand the German word's relationship with this specific word, and this means it's cross-attention this time. Okay? So it is the attention between German and Persian this time. Okay?

But to understand this cross-attention, we need masked self-attention. Okay? This is how models learn. We need to cover some of the tokens to learn those tokens, right? So read only the target words available so far. So what do we do? We only read the "Das Licht ist". We don't read the rest of it, because we have the rest of it in the reference, right? But we don't read that. Okay, this is what it's talking about. And we only are hiding the next token with this. Yeah?

So what happens here? The decoder cross-attention layer says next-word scores— for example, "an". "An" in German means "on", if you are thinking about the light, of course. Okay? "Das Licht ist an". Okay, this is what we are trying to get here. And then— this is the— because we again calculated from the next-word scores— and then we extend the prefix. So this is the "Das Licht ist" is the prefix. Append an "an" for the next decoding step. So what do we do? We get this "an" and we feed it to this. This is what it's talking about. Okay? And then we have a loop. Right, we like— we like loops. And so we generate token by token— what?— the translation. Okay?

So this is how it works with the transformer inside. Okay? The encoder connects source positions directly. Source positions are those, right, this is the source language. The decoder combines the German prefix— prefix means everything we generated so far, this is the prefix— with Persian evidence. So that means whenever we are trying to generate the next token, we are looking at the Persian evidence too, not just the tokens we generated so far, right? We look at them both whenever we are deciding on the rest of the tokens. Until where? It chooses to generate the end token.

So how do we even decide the translation is over, right? We are not like generating one word for word, right? It's not like, okay, we generated a word for this, then that, then if there are four tokens in the source then we have four tokens in the target. No, it does not work that way, right? So instead we are relying on the system to generate, at this step exactly, an ending token. Okay? It's a special token, okay? When we generate it, we stop. Okay? This is what it says, basically. So this is how transformer works.

What happens if it does not generate the end token? Right? We know already what happens with the— if you ever— who, I don't know if ever someone used some local LLM before. Who used a local LLM before? Anyone?

[Student]: I think I did before.

Okay. And if you use the stupid one, the very small one, okay? And if you give it a very complex text— task to perform, you will see that it will go into a loop, repeating the same thing over and over, and does not answer your question at all. Why? Because

---

### [00:30:00 - 00:40:00] (chunk_03)

[00:30:00] It couldn't generate the end token. Okay? This is why. If it could generate the ending token, at least it will stop and give you something, okay? But if it cannot generate an ending token successfully, then you get silly results. So this is the generative nature of the transformers, okay? You won't get this stupid thing in, uh, easy machine learning models, right? But with the most complex one, you get the funniest and most dumb result. Because the other more old—much older, uh, solutions won't make such mistake, because they are not relying on an end token. They are, for example, relying on ordering words, right? You cannot make that much mistake, right, if you think about it. At most you can add couple of tokens, maybe reduce some tokens. Not much token difference will be made, but with transformers, you can go up to the limit. Okay?

[00:31:08] All right, let's give a break for 20 minutes, okay? And see you at—not, not more than 20 minutes—let's see you at 10:45. Okay?

[00:31:25] Boom.

[00:31:27 - 00:40:00] [Silence — 20-minute lecture break; mic muted, no spoken audio.]


### [00:40:00 - 00:50:00] (chunk_04)

[00:40:00 - 00:50:00] [Silence — entire 10-minute chunk is complete digital silence (-91.0 dB max volume) during the 20-minute lecture break; no spoken audio.]

---

### [00:50:00 - 01:00:00] (chunk_05)

[Break / silence until ~00:52:45]

All right, we are back.

So we just followed one word through a Transformer, right? And that was enough to understand inner workings of the whole Transformer.

So let's continue.

And if you remember the greedy decoding, right? And its alternative, the beam search, right?

So, German: "Still." Okay? So that means "be quiet", okay? In this setting, of course.

Now, in Turkish, it offers actually two versions for the same thing. It's like "sus" or "sessiz ol", right?

So both—the "sessiz ol" is literally like "be quiet", okay? Or something like "quiet be", or if you look at the word order or something, okay?

So now we are trying to translate this "Still" into Turkish this time. Okay, what happens? Let's see.

Two possible starts, right? We have either "sus" or "sessiz". Now, one of them is a one-token sentence, another one is a two-token sentence, right?

So we don't know how to start yet. We have these two options.

If we keep the greedy decoding, so that means we always pick the most probable in each step, so we mostly keep the "sus" because it is enough, right? Because on itself, it is just a single token and it is the end of it. So it will have much higher probability, so we will get the "sus" here, and we always get the shorter sentence, and we finish the first path directly, and we get the "sus" as the "be quiet", okay?

But what happens if we keep our options open? Right? This is the beam search approach, and if you remember, we have the K parameter, right? This will tell us how many options we keep at each step, okay?

If, let's say, we—we have at least K equals 2, we keep them both at the same time, and we keep both starts for another step, and we branch from it. If we branch from "sus", what do we get? End token directly, right?

But from the "sessiz", we get the "sessiz ol". We get the "ol" token.

So we can have both of them together, and we will keep the higher score one. So that means, the thing is, the score will change based on the surrounding context, right?

But if we just use the greedy decoding, we will never get the second option.

So we need to keep our options open so that we can benefit from seeing the next context, so that we can get back and with that larger context get the actual option that we are looking for as a tree search, okay?

But this will be richer if we have a surrounding context, of course. Yeah?

So beam search can cover a promising phrase that greedy decoding just dropped, okay?

A model's preferred wording still needs a meaning check. So of course, model learns to prefer some type of wording, but sometimes that wording might break the meaning. So we need to have a mechanism to capture meaning too, right?

So what happens if we have multilingual model destination, right? We get a single word from Persian, for example: "barf". And then we want to get two output this time at the same time: German and Dutch, okay?

A multilingual translation model shares parameters across languages this time, right? There is also this option.

So that means instead of just having one-to-one model, now we need some kind of intermediate representation, right? So that we can do the multilingual translation at the same time. So a multilingual translation model shares parameters across languages. So that means now the German and Dutch translation models share some parameters at the same time, okay? It is not just one-to-one, but one-to-many model this time. It is interesting, right?

So the word "berf", it is the snow. It does—also there is a common name, Berfin, this is also a version of the snow, right?

And change only the target language tag. So we already have those models. How—and how do we—also the, I guess Google has one, with the T5—we just add a token at the beginning, okay? And we give this token as the target language, okay? And then it will turn the source language into the language we give the first token to. So we are

### [01:00:00 - 01:10:00] (chunk_06)

teaching the model at the same time.

Okay? So, how does it work? We have a dataset with—that we have, for example, the sentence "berf", and we have, for the same input, we have the Deutsch "DE" tag, and for the Dutch, Netherlands, right? "NL".

We have those tags, and it is actually the precursor to prompting, okay?

If you think about it. Before prompting, we had this one, okay? So that means it is called instruction tuning, okay?

So it is like this. If you—nowadays, what do we do with the LLMs? We might say things like—we don't use LLMs anymore, by the way, right? We directly use agents. But just for the moment, think like you are translated—you are teleported to 2023 or something, or two, okay?

And you are just giving it instruction prompts. Instruction prompts work like this: you have a instruction prefix, okay? And then you have your input data, okay? And this is how you teach an LLM to follow instructions.

And this is the most basic form of it, okay?

So what does it do? It is like this. It is as if we have a dataset that says, "Now translate this sentence to German." And this one, "Translate this sentence to Dutch." Okay?

And this tag, just this tag, is basically this prompt, okay? But instead of this prompt, we will have a specific tag, a token instead. It works just fine, right?

And then we create a dataset and we train for it. And how does this dataset look like? We have the input as the Persian, and we have the output as the German, for example—starts with this tag and the rest of it, okay?

And the moment we want to translate it to any language that we cover, we just provide the tag here in the decoder as an input, as a prompt, right? And then it will keep generating in that language.

So we don't have it in the input—in the target input, right? But the—in the source input, but the target input this time. So it is like this: whenever we want to generate a Dutch translation, what do we have in the Transformer? Here we have the Persian, here we have the "DE" token, for example, okay? Then it will keep generating in German.

So it is very useful, right? Instead of having just a one-to-one model, we can keep a one-to-many, or many-to-many models even, right? So what happens if we put a token to here, right? Persian token here, then German token there, then it becomes many-to-many translation, okay?

This is how it works, right?

In German, it is "Schnee". In Dutch, it's "sneeuw". This—it is the—you know, the Dutch is something like English-German amalgamation something. Even the English is derived from German, but Dutch is a little bit weird, okay?

And the source tells the model what was said. Okay, this is what was said.

The tag tells it where to translate—basically prompting, okay?

For Project 4, write the two languages as an arrow. So it is your—for your fourth project, right?

Maybe some of you might pick this approach, I don't know. Extra points, right? Because it's much harder.

All right. We already had our break. So, for your fourth project, you need to do both of them, right? What is this?

For example, we have the Arabic source, and we have the Indonesian target. "El katiru meta hara... hari" or something like this, you know it better, okay?

So we translate it to Indonesian: "Kereta terlambat", or so—how do you even read it, right? I have no idea.

But the thing is, you will have two approaches. One of them is translating Arabic to English first as a pivot, if you remember from the last lecture, then translate from English to Indonesian, right? And you also need a model that translates from Arabic to Indonesian directly, and you need to compare them, okay?

This is when you use the English pivot. That's why we don't use the English in the target or source, right?

All right.

So you choose a rare translation direction with two non-English endpoints. This is your fourth project, yeah?

So, reversing the languages changes the winner. So if you remember, the direction—just changing the direction of the translation task is basically a completely different task, right? If you remember.

For example, we have the WMT benchmark compare translation systems on held-out Arabic-Indonesian news, okay?

The organizers ranked each direction by corpus BLEU score, you know.

And of course, I didn't—I guess I didn't include all of the metrics for machine translation, but if you remember from the last week, we talked about BLEU, we talked about METEOR, okay?

But we said what? We said that those metrics are not that good for the morphologically rich languages, like Arabic, of course. And also if the two languages are not alignable, right? For example, the English and Arabic are not alignable. So these—because they have extra words for a single word, etc. So what happens? Then BLEU scores just screw up, okay?

So what do you need instead? We will cover some of it. You will at least need a LLM-as-judge, okay? Because this time, it actually requires an human judgment, okay? But since we cannot scale the humans, we cannot make you read the languages you don't even know, right? And tell that, okay, this translation is better than the other, etc., instead, what do we do? We are using a expensive, rather expensive model—even a 1 billion parameter model is still expensive, okay?—to score the translations. It's actually using something more expensive to train something cheaper. It is something like a distillation, okay?

It is called the... what? Expert distillation this time, okay? Because we are actually distilling the judgment of the LLM here. We are not distilling the LLM's token generation, okay, but the judgment this time. So that means it makes sense to use an LLM this time, only in the training time, right? But whenever we are actually using a system, we will be using the cheap one, right? This is the whole logic.

So for Indonesian to Arabic, Farabi tuned a multilingual Transformer, froze its weights, then trained a small controller to adjust its internal features, like the LoRA adapter, right?

So you see, the Arabic-Indonesian part actually had this model, NERDS_NITS, with this score, but when it's the opposite, FARABI is better.

So this is interesting. So you see, and the BLEU scores are completely irrelevant here, because these are not related to each other, because we changed the source and destination, even if they are the same pair, okay?

So you might—if you are actually trying both of the directions, note that it will be another task, so I will give you bonus, okay? So it is not like—you can, for example, just give an example, you pick the Arabic-Indonesian, that's okay, okay?

But you need to at least do Arabic-English, English-Indonesian too as a baseline, okay?

But if you also do the Indonesian-Arabic, that's extra, okay? Then you also need to do Indonesian-English, English-Arabic here, okay? Keep that in mind.

So, let's turn back to Turkish again, right? So now a little bit complex sentence. So we have a notice in a Turkish museum, okay? What does

---

### [01:10:00 - 01:20:00] (chunk_07)

Okay? Müze tabloyu belediyeye iki yıllığına ödünç verdi. Okay? Now it's a complex sentence even for Turkish people. Why? Because the thing is, it is not about the grammar anymore, but it is parsing what is being talked about. It is like a entity recognition here. But not like the named entities, but the—we are trying to understand the relationship here, right? It's like creating a knowledge graph almost, from a single sentence, because just from a single sentence here, okay, we can build a graph. Okay? That's very powerful, okay? And from that graph basically, if you can build that graph, we can also build a language translation to any actually language here. Okay?

Here, these are the candidates, okay? Even the Turkish people might have hard time. You know, we have a Turkish-English exam called YDS or something, okay? And in that exam, actually, we have such questions, okay? And I find those funny because it does not make sense in real world to have those questions, but still, that's okay. The thing is, you have a Turkish sentence like this and you have five options to pick from to tell which one is nearer to the actual thing that is said in Turkish, for example. And vice versa, of course. Okay? But it's—and it's a hard question, okay? Because you have time pressure, etc., and they all look the same. Very similar. Because the words are the same, the order might be similar. You know, you can put a lot of tricks here.

And your LLM or your transformer will also have the same problem as you, right? Because it is not sure if I should weigh the order more, or the specific words more, phrases more. What should I weigh so that the translation—translation is much more accurate? Okay? But if you have something like this, it's like a fact. Okay? If it's a factual sentence, then it's better to build a graph out of the fact. But that's extra, of course. Okay? It's not the topic of today, but know that if you want to translate or understand something, first you need to turn a factual sentence into a graph. Okay? Entities and relationships. And properties. Okay?

Why properties? For example, the museum is lending... Bak, you see, lending is at the end, right? This is a Turkish mindset. We have the verb at the end. Okay? So you don't know what's going on until the end. If you're parsing token by token, then you are screwed, right? If you try to understand Turkish, then your verb might not even come until the end. So what happens, if you watch—even watch some films with subtitles, right? There are so many funny things going on there. Because the thing is, for example, in English, someone wants to do a dramatic thing, right? And how does it happen? So he or she says a dramatic part of the sentence, stops, and then reveals what's going on in the second part, right? But if you translated the part of it to Turkish one by one, what happens? You already put the reveal before, right? This can also happen vice versa. You might have your big reveal at the end in Turkish, but whenever you want to translate it to English, then you might give the reveal at the beginning because of the change of the word order.

So whenever you are doing subtitle translation task, for example—I did that, I know it by the way; three years ago I developed an LLM-based subtitle translator—and I had this problem, right? Because if LLM does your translation, it does not care about your dramatic reveal, right? It will just do the task at hand. And even if the model is super smart, something like ChatGPT or something, it will still not understand that there's a dramatic reveal in that scene. So what does it do? It will spoil the reveal, right? So what do you do instead? Now, you need to be much smarter than that, of course, whenever you are doing a subtitle translation. This might be also a nice task for you, right? Of course, it's bonus. Because subtitle translation is a much, much harder task. Okay?

Here, back to our example, we have the again candidates, okay? What does it say, the first one? "For two years." Okay? "Two years," iki yıllığına. "For two years." Yeah. "The municipal government," belediye. Okay? "Borrowed." Now it says "borrowed." This one is lending, opposite, right? "The artwork." The artwork is not tablo; tablo is a specific artwork. Tablo, so it's like the painting, right? But it's also an artwork, so it might be not exact, but we still—we keep our options open, okay? "From the"—from the—"museum." Right? We can, of course, change the meaning—whenever we change the lending with borrowing, now we can change the subject and object, right? So it can be true. We don't know it yet.

And the second one is much shorter, as you see. "The city." The city also means belediye. City means şehir, for example, but it also might mean belediye, okay? The municipal government, etc. So you see, this is crazy, you know, sometimes. "Lent." Lent is one-to-one ödünç vermek. Ödünç verdi. Okay? Lent, past tense. Okay? Lent what? "The painting." The painting, tablo. Okay? "To the museum." Now it says müzeye, "to museum." But we don't see a müzeye here, right? We just see müze. "For two years." For two years, for two years, the same. İki yıllığına. Okay? The same.

Now, which one is correct? I don't know. Let's see, right? So now we need to turn this into a graph to understand what is going on here, right? We have a loan going on, okay? Borrowing, loaning—the—these are—lending, these are the actually opposite verbs that are serving the same purpose, but it changes the object with the subject, right? So, we map lend and borrow to the same event. There's an event going on. And we are trying to parse it. Parsing means breaking down into parts so that we can process it, right?

So our reference is: "The museum lent the painting for the city for two years"—"to the city for two years," okay? BLEU favors B. Why? Because B shares longer strings of words with this reference. However, what happens? A preserves every role, right? This is the whole problem. BLEU is not a good metric. If you use an LLM as judge, it will pick A already. But if you use just a deterministic metric like BLEU, then you will pick the B, and it will be wrong. It is the opposite. Okay? But even if it is the opposite, so many words are matching one-to-one that BLEU will favor B, and you will have a wrong translation. Okay?

Instead, we need to look at it now as a graph, and there's a loan going on over a painting. From who? A lender, which is the museum. To who? To whom, actually. The borrower, and borrower is the city this time, or belediye in Turkish, okay? And for how long is actually answered correctly in both of the sentences.

### [01:20:00 - 01:30:00] (chunk_08)

but in different places, right? For two years. So, but when we get back to this, here, "for two years," no problem. "The municipal government borrowed." Here, actually this sentence is putting the museum as a subject and saying that it is lending to whom? Municipal government. But here it reversed the subject and object and said, "municipal government is borrowing."

So, is it a translation? Actually, it is not an one-to-one translation, right? So it is—you might even say this—it—this is a wrong translation. But our goal is to pick A or B, not saying that, okay, this is the correct translation. We are just trying to pick what is more accurate. This one is accurate in the sense that they're talking about the same event, but it is not a correct translation still, okay? Because it had to be, "For two years, museum lent the artwork to the municipal government." That's the actual translation, right?

But these are our options, just like in the YDS exam, okay? You need to pick from, for example, five options. Then A becomes the option we need to pick. But how do we even do it, right? Because we cannot do it with the BLEU score, right? So LLM-as-judge might help you with that, okay?

So, give the judge evidence it can check. Now we are talking about evidences, because now we are investigating the event, right? It's an investigation. So let's look at our sources.

So, an LLM as judge. So what does it mean, LLM as judge? We are trying to mimic the judgment of an actual human with LLM. By the way, this is my—one of my research areas, okay? An LLM-as-judge can compare two translations. Now again, we are trying to compare translations, okay? When it can read both languages, hide the system names and keep the original source visible, okay?

So we—now we are reading the source, mark the participants, actions, and details. Choose A, B, or tie, or review. So what does it mean? You might chose an option A, or choose B, or just say they are the same likelihood, so I call it a tie, or I just say review. That means I have low confidence in my judgment, so a human must intercept and review.

So, you know I talked about models like Jev, if you remember, right? Jev here also can be used as a judge, and it will be cheaper if you are using API, okay? But if you are using your subscription, go ahead and use the—your subscription, but I want you to give it a try with the Jev, because Jev is just cut out for this job, okay? You will see that it will be much faster, cheaper, and sometimes even more accurate, okay? So if you give the Jev a try, you will get extra grades. Okay? Again. But you need to include LLM-as-judge; that's a baseline, okay? But if you do it with the Jev, you will get extra grades.

So, all right. Now we pick the A or B or tie or just review, and the Jev is specifically trained to say, "I have low confidence, so a human should review," okay? LLM is not trained for that, not calibrated for that. So what does it mean? It can't give you a reliable confidence score out of the box, okay? You need to calibrate it. So what happens? It will spit out a confidence score, but it means nothing, okay?

And now, in order to eliminate the bias, what do we do? In a fresh session, we change the places of A and B. Or if we have five options, what do we do? We change their places; we shuffle them, okay? And if this LLM still gives the same ordering—this is called ordering, by the way, because we are not giving scores anymore; we are ordering things, okay? A or B. It's an ordering, this is not scoring, okay?—and if they agree with each other, then we have a reliable judge. So we are judging the judge, by the way, right? When we are swapping A and B, we are removing the bias. If it says A is better than B, and when we skip it—when we swap it—it says B is better than A, then we are good to go, right? Because now it means it has no bias at all. We proved it.

And then we reveal the reference, then check it again against the source, flag a conflict for bilingual review. Now we can reveal the reference to the model, then it can see what was the actual reference, now it can do another judgment. Okay, this is—one of them is without revealing the reference, the second round is with revealing the reference. So you have three rounds for each of the judgment, okay? Nice. Very good, by the way. This approach does not appear in a book, okay? This is the modern way of doing things, by the way, okay?

So, calibrate the judge against independent bilingual decisions on held-out items—again, never-seen items—in each direction. Again, each direction. Inspect disagreements before trusting its scores. So, we have a disagreement metric called Kappa, okay? Cohen's Kappa. You also need to include it whenever you are doing an LLM-as-judge. Because you might even go crazy with that, okay? You might even, for example, pick a ChatGPT model, okay? A GPT something. And a Claude model, right? Kimi model, I don't know, go crazy, and they might create a council, and they—all of them are basically rating A or B, A or B, and you might pick the most common ordering, right? For example, Astra says A is better than B, Claude says A is better than B, Kimi says A is better than B, you say it is confident that A is better than B. Good. But sometimes they might have disagreement, and you need to give a metric about their disagreement, and this is again what we call a Kappa score, okay?

If Astra is agreeing most of the time with the, let's say, Fable, okay? Don't use Fable of course, it will be so expensive. And then if they're agreeing too much, then I don't need the second judge at all, right? They are already agreeing with each other, so why do I even need the second judge? So you might—it might be better if you use multiple models that are not agreeing too much with each other and create a council from them. But again, these, I say, are bonus upon bonus, okay? These are not the things you are ought to do; these are, again, I say, how deep can you go in your presentations. I want to see that, because it will be your final presentation, right? We want to leave the semester with a bang if we can, okay?

So, another example. Synonyms, right? Which Turkish word does "seal" mean? So "seal" might mean the animal seal, or the thing we press as a seal, okay? As a stamp. So English to Turkish: "They examined the seal." Okay. On its own, it's an ambiguous sentence again, right? All of our purposes from the beginning was removing the ambiguity, right? We call this disambiguation, okay? So a reference gives: "Mührü incelediler." So this time we—

---

### [01:30:00 - 01:40:00] (chunk_09)

...choose the stamp meaning of the seal, okay? So it's the official seal. It's like the seal you put on a letter, for example. Okay?

Another candidate now says, "Foku incelediler." "Fok" is the animal seal. Okay?

So which one is correct? You cannot decide based on a single sentence alone, right? We already talked about this. You need a surrounding context. So the sentence stands alone, both senses fit. Now we need to mark it for review. If you have a sophisticated judge, it will just say, "I'm not sure, mark it for review."

This is also an accurate output of the judge, right? Because we also need to score our judges, and if your judge is—put the label "review" for this—then we say that our judge is accurate. Because it needs to be a review thing, because it's ambiguous. So.

But now we add the sentence, "The veterinarian arrived." So now we are probably, more probably, talking about the animal, right? Again, it's still a probability. Maybe, even if the veterinarian arrived, it is still about the official mark reading, right? Why not? It's possible.

Now, because we need to talk about the probabilities here, right? An event, an observed event should change the prior probability of an event, right? Because the prior probability must be 50-50 between those A and B. But when a new observation is made, the balance must be broken to the other side. Okay? This is what it's talking about.

But if you cannot detect that there is a balance going on, or ambiguity going on, again, then your evaluation method is not correct. So you also need to think about your evaluation methods. Okay? Or we call this evals. Keep that in mind. In the industry, it's called evals. Okay?

A Turkish reference makes one sense explicit. The English source and its context determine whether the choice has support or not, right? This is a support.

HY-MT3 is the model name, okay? It's a Chinese to English model—version two, version three. A Chinese sports headline names Xia Yuyu, okay? Which opening will tell a reader a person is the subject? Xia Yuyu, if you translated literally, it is "the summer rains touch the hearts" or something, okay? So if you use the prior model called HY-MT2—if you know about Chinese names, by the way, they always mean something, okay? It's like a sentence. I had a friend called Guang Yuanshi, okay? And he said something like, "It is a light coming from the history something," okay? You know, the meaning—even your name might be a sentence in Chinese. It is very cool, I guess. Xia Yuyu, right? A very nice name.

But what we wanted was, actually, detecting that this is not "the summer rains touch the hearts," but it is indeed a name, right? So whenever they trained the next model, the Tencent—you know, the trillion-dollar company, something like a trillion-dollar company in China—whenever they published their second model, you see it's very recent, right? Just, I don't know how many days ago, right? Two weeks ago or something? Now it can understand it's a name, right? But before that, it just translated the name literally. You see how quick the understanding changes. It is very hard, right? Chinese is very complicated, even when it comes to, for example, names. "Xia Yuyu moved countless Chinese people," etc. You see, there is a problem.

So if someone picks Chinese, they might want to torture themselves, right? But they might get extra grades, of course. And you need to prove that you had trouble, okay, in your presentation. You need to say that, "I picked Chinese, and you see, we have a big problem with the names," etc., okay? You need to give us a story about your problem. Otherwise, I will just treat it like, "Okay, these are the scores. You didn't edit your confidence interval for the fourth time." And it won't be very nice, right? It will be boring, and we don't want to get bored at the fourth presentation, right?

Now, another one we covered this, right? They/them. [chuckles] So in Turkish we already support they/them, right? From the beginning.

Now the Turkish sentence: "O içer." Who is "o"? We don't know. He, she, it. No idea. Even "it," not just he/she. Because it could be an animal, right? No problem.

So again, we now translate it from Turkish to Belgian Dutch. Now, Dutch also has lots of dialects, and one of them is Belgian, because you speak Dutch where? In Netherlands, in Belgium, and also in South Africa, right? And South Africa Dutch is actually called—do you know what it's called?

Afrikaans. Okay? So there is a language called Afrikaans, but it's actually Dutch. But a different type of Dutch, okay? So whenever you are telling "I am translating to Dutch," you don't just say Dutch: Netherlands Dutch, or Belgian Dutch, or Afrikaans, for example. Okay?

But for Turkish, we only have one Turkish, okay? So it's not like—okay, but on that, you might say things like Azerbaijan Turkish, Uzbekistan Turkish, you can go crazy with that, but you can just say it's another language, okay? So, you know, the lines are a little bit political, but if you are thinking about the language itself, there are lots of Turkish languages. We tend to—you know, Wikipedia tends to call them Turkic languages, okay? But we don't call them Turkic, we call them Turkish, okay? That's also a point. But again, we also have something Turkish, but you won't see them in official datasets; you will see them with different names, like Azerbaijani, okay? Azerbaijani is not a different language, it's actually Azerbaijan Turkish, just like Belgian Dutch, okay? Keep that in mind. But whenever you are searching for an official dataset, of course you need to look for Azerbaijani, for example. Okay?

In this benchmark item, for example, okay? "İçer" means drinks. Right, that's simple. But the Turkish "o" leaves gender open. We are open-minded about it, right? So read the published outputs then.

Gemini says: "Hij drinkt." Okay, he drinks. It just leaves out the option of it can be a she, right? Why? Makes sense, because most of the time sentences start with male pronoun, okay? No problem with that. Probability going on, okay?

How about Claude? Now Claude is a little bit smarter—you might call it smarter, I don't know. It says "hij or zij" [hij/zij]. He or she. Better, actually. But it's not a correct sentence at all, right? Because "he/she" is not a—it's not a correct sentence actually, okay? It is either he or she. There is no he/she. Or "they," right? They might say "they drinks"—maybe in the future we see "they drinks." It's possible, yeah. It's all about the training data.

But the very funny thing is, with...

### [01:40:00 - 01:47:33] (chunk_10)

...Qwen-MT, it just copied the Turkish text one-to-one as Dutch. So it is completely nonsense, right? Why? Because it cannot decide he or she, it is then broken. It's a Chinese model, right?

Yeah, you see, you might have those funny results too. Then you need to do an error analysis, and you need to have tables like this, okay? At least in your repo, okay? And you need to, for example, show examples like this and say why a model performed worse. If you get something like this, then you might just say that, "Okay, Qwen is nonsense; we don't even include it in our benchmarks," etc. Because after this point, does it make sense to keep a BLEU score or some score? No. It might score something randomly the same because of the words being the same thing, for example, right? If we have a named entity, for example, then it will be the same in any language usually, right? Then you might have a score, a BLEU score for example, larger than zero. But it does not make sense still, right? So you need to explain the details. That's why I have the metric "technical depth," right? You need to have depth. All right.

Again, whenever you are designing your first test for your pair, right? Design the first test for your pair: you need to work with your partner, choose a rare direction—again, you need to pick a rare direction, okay?—with two non-English endpoints, write a test another group could carry out. So, of course, that's extra; if you want to work with multiple groups with each other, you might test your examples, but that's optional.

But the thing is, you need to first decide who needs it, right? We also—it would be better if you have a problem that you are trying to solve, not just picking random pairs. Again, what changes when you change the order is very important; you need to explain what changes. And how do we even count a success, right? So BLEU score is a baseline for your evaluations. You need to go above that. One of them is, as we call, LLM-as-judge, and this LLM-as-judge can be—it's a term that you can build on it, right? It's like a sandbox. You can have a simple LLM-as-judge or a system of LLM-as-judge. So how deep you go will make you get more scores. Okay?

That's it for this week. Do you have any questions other than that?

Student: Uh, teacher, I have a question about the fourth project. Will you—
Professor: First project?
Student: Yes. Uh, will you share with us like specific instructions for the fourth project, or no?
Professor: You mean fourth, not first.
Student: Yes. No, no, I'm saying fourth.
Professor: Okay. Uh, yeah, I will make an announcement, okay? But you also have all of the details in the presentation, right? I haven't uploaded it yet; I will upload it. You need to also check the presentation for your instructions first, and then, of course, I will also make an announcement, but that announcement might come late, okay? It might come whenever you are already four days in, okay? Because I'm still also working on your midterms. I will announce it soon, okay? So you need to rely on the presentation first. Any other question?

Student: Will we have datasets for the fourth project?
Professor: Sure, just like the ASR, right?
Student: Yes.
Professor: In the ASR, what have you done? You picked a single dataset, a single language, which was not English. Now you will pick two languages that are not English.
Student: Okay.
Professor: And I will also provide you with a table that you will fill: target language—source language, target language, and the dataset, etc. And maybe your evaluation criteria might be another column. And you might actually learn from each other there. Okay? Any other question?

No. Then watch Blackboard for announcements, and also I will also add the fourth project sheet—the tab—in the same sheet, okay? Now, actually. And you will start filling it. And also, if you don't fill it by the—before the presentation, you will get, of course, lower grades, okay? The last time a group—just a single group—forgot to add the dataset they will pick, because why? Because none of you two will pick the same pairs, right? Again.

So whenever you are picking a pair, actually you are picking both sides, okay? So that means you will switch source and target; you will do both. But that's actually a bonus, it's optional. But it does not work like this: for example, someone picked Arabic-Persian, okay? And another group picked Persian-Arabic. It does not work, okay? So both target and source languages, as a tuple—not an ordered tuple [unordered tuple]—will be unique, not the specific order will be unique. Okay?

All right, I guess that's it for this course. So it was the last lecture, okay? So, yeah, you will present next week, and we will finish the semester. Okay? Then see you next week.

Student 1: Thank you so much.
Student 2: Thank you, professor. Goodbye.

[End of speech; remaining ~2 minutes of audio is silence.]
