# Progress report: LLM match scores for sense classification

SemEval-2027 Task 3, Subtask 2 (Swedish data). Status as of December 6, 2026.
Everything described here is on the `claude-scores` branch.

## Summary

- We ask a large language model (Claude) one question per sentence: "on a scale from 0 to 100, does this definition apply to the marked word?" We answer 1 if the score is 50 or more.
- On the nine training words, tested one unseen word at a time, this gets a macro-F1 of **0.782**. Our earlier baselines were around 0.40 to 0.51.
- On the held-out word *kvinna*, which we looked at only once after the system was fixed, it gets **0.834**.
- Almost all of the improvement comes from the quality of the score. Logistic regression on top of the score, extra features, and time information did not add anything we can trust.
- Showing the model a few labelled examples from *other* words was the one prompt change that clearly helped.

## 1. Task and data

Each item is a sentence with one target word, plus a definition of one sense of that word. The label is 1 if the word is used in that sense and 0 if not. The score is macro-F1 computed per word and then averaged over words. The words in the official test set are not in the training data, so a system has to work on words it has never seen.

The Swedish data we used:

| | |
|---|---|
| Sentences | 1,983 |
| Target words | 10, each with one definition |
| Label 1 | 35.6% overall, but from 5.7% (*fröken*) to 94.6% (*exportera*) per word |
| Old sentences (1880 to 1915) | 768 |
| Modern sentences (2006 to 2023) | 1,215 |

The label balance is very different from word to word. This matters a lot later: any method that assumes "about the same share of 1s for every word" breaks.

## 2. How we evaluated

**Leave-one-word-out.** We set aside *kvinna* (290 sentences) as the test word and did not use it while developing. For the other nine words (1,693 sentences), we trained on eight and tested on the ninth, nine times, and averaged the nine macro-F1 scores. This copies the real task, where test words are new.

**AUC.** We also report AUC per word. It tells us how well a score ranks label-1 sentences above label-0 sentences, without picking a cutoff. It helps separate "the score is bad" from "the cutoff is in the wrong place".

One thing to keep in mind when reading the numbers: there are only nine training words, so in a sense we have nine data points. Differences of 0.01 or 0.02 in the average are not meaningful.

## 3. Methods

### 3.1 Baselines

- **Always 1 / always 0.** Always 1 gives 0.24 on the training words.
- **TF-IDF similarity.** Similarity between the sentence and the definition, with a cutoff.
- **Small local LLM.** Qwen2.5-3B run locally. We ask a yes/no question in Swedish and use log P("Ja") − log P("Nej") as the score.
- **Logistic regression on the Qwen score.** Features: the score's z-score within the word, its rank within the word, the era, and the TF-IDF similarity.

### 3.2 Claude match score

For every sentence we send Claude (`claude-opus-5-5`) the sentence with the target word in [square brackets] and the definition, and ask for a whole number from 0 to 100. We tried five versions of the instructions:

| Prompt | What it says |
|---|---|
| a | Is the word used in *exactly* the defined sense? |
| b | Does the defined sense *apply*, even if another sense fits too? Also gives the year of the sentence. |
| c | Same as b, plus solved examples from the other training words, with the annotators' answers. |
| d | Same as c, but all examples come from the same era (old or modern) as the sentence being scored. Small pilot only. |
| e | Same as c, plus one opening sentence asking the model to imagine being a newspaper reporter from the era of the sentence. Small pilot only. |

Prompt b came from looking at the labels: a sentence can have several gold senses at once, and prompt a was too strict for those cases.

For prompt c, the examples are one label-1 and one label-0 sentence from each *other* training word. That is 16 examples when scoring a training word and 18 when scoring the test word. For label 1 we prefer a sentence that has several gold senses, because those are the borderline cases. The word being scored never appears in its own examples, so no labels leak.

### 3.3 Logistic regression on the Claude scores

We also trained logistic regression on the Claude scores, alone and combined with each other and with the era, using the same leave-one-word-out setup. With a single score as input, this is the same as learning a cutoff instead of fixing it at 50.

## 4. Results on the nine training words

Mean macro-F1, leave-one-word-out:

| System | macro-F1 |
|---|---|
| Always 1 | 0.240 |
| TF-IDF similarity to the definition | 0.397 |
| Qwen score, cutoff | 0.423 |
| Qwen: regression on z-score, rank, era | 0.485 |
| Qwen: regression on z-score, rank, TF-IDF (best Qwen model) | 0.513 |
| Claude prompt a, cutoff 50 | 0.735 |
| Claude prompt b, cutoff 50 | 0.757 |
| **Claude prompt c, cutoff 50** | **0.782** |
| Claude prompt a: regression on z-score and rank within word | 0.695 |
| Regression on prompt a score | 0.738 |
| Regression on prompt c score | 0.783 |
| Regression on prompt a + b + c scores | 0.781 |
| Regression on prompt a + b + c scores + era | 0.787 |

Per word, cutoff 50:

| Word | Sentences | Label 1 | F1 a | F1 b | F1 c | AUC c |
|---|---|---|---|---|---|---|
| dumpa | 145 | 31.0% | 0.542 | 0.512 | 0.557 | 0.810 |
| exportera | 149 | 94.6% | 0.850 | 0.850 | 0.934 | 0.996 |
| fru | 274 | 89.4% | 0.564 | 0.644 | 0.634 | 0.847 |
| fröken | 174 | 5.7% | 0.456 | 0.605 | 0.619 | 0.846 |
| förort | 150 | 49.3% | 0.840 | 0.846 | 0.886 | 0.964 |
| herre | 283 | 7.1% | 0.702 | 0.724 | 0.737 | 0.929 |
| motiv | 291 | 18.2% | 0.961 | 0.961 | 0.966 | 0.999 |
| skär | 98 | 27.6% | 0.739 | 0.720 | 0.759 | 0.853 |
| suga | 129 | 18.6% | 0.961 | 0.947 | 0.945 | 0.999 |
| **Mean** | | | **0.735** | **0.757** | **0.782** | |

What we take from this:

1. **The score is what matters.** Going from a 3B local model to Claude moved us from about 0.42 to 0.74 with the same simple cutoff.
2. **Prompt wording helped a little, examples helped more.** a → b is +0.02, b → c is another +0.025. Prompt c is better than prompt a on eight of the nine words.
3. **Regression on top did not help.** Learning the cutoff gives 0.783 against 0.782 for a fixed cutoff of 50. Combining the three prompts gives 0.781. The three scores are almost the same information (they correlate at 0.95 to 0.99), so there is nothing to combine.
4. **Era did not help.** Adding it gives 0.787, which is inside the noise, and the weight the model puts on it is small.

## 5. Things we tried that did not work

We think these are worth reporting, because several of them looked like good ideas in advance.

- **Normalising the score within each word (z-score, rank).** This helped the weak Qwen score a bit, but hurt the Claude score (0.695 against 0.735). The reason is the label balance: a z-score assumes each word has a similar share of 1s, and the real share goes from 6% to 95%. The raw Claude score already means the same thing for every word, so normalising throws information away.
- **Combining prompts in a regression.** No gain, see above.
- **A more flexible model.** Gradient boosting on the same features got 0.907 on the data it was trained on and 0.711 on unseen words. With nine words it just memorises.
- **Era-matched examples (prompt d).** We tested this on a sample of 291 sentences from the seven word-and-era groups where prompt c makes the most mistakes. Prompt d made 85 errors against 88 for prompt c. It traded false alarms for misses (false alarms 74 → 62, misses 14 → 23), and AUC went down in five of the six groups where it could be computed. We did not run it on the full data.
- **An era role sentence (prompt e).** Same as prompt c, but the instructions start with "Imagine you are a Swedish newspaper reporter working in the 1880s-1910s..." for old sentences, and the same sentence with "2000s-2020s" for modern ones. On the same 291 sentences it made 85 errors against 88 for prompt c. It fixed 11 sentences and broke 8, which is not a real difference. Modern sentences did not change at all (36 errors both ways). Old sentences went from 52 to 49 errors, but unevenly: *fru* got better (24 → 18) and *skär* got worse (9 → 14). The scores are almost the same as prompt c's (correlation 0.98). We did not run it on the full data.
- **Time as a feature, tested within words.** A teammate's direction asks whether time information helps beyond text features. We ran a quick check with 5-fold splits inside each word. With TF-IDF features, adding time went from 0.600 to 0.620, but not consistently across words. On top of the Claude score it went from 0.787 to 0.782. So time adds a little to weak features and nothing to a strong score. Note that this setup lets the model see other sentences of the same word, so its numbers cannot be compared with the leave-one-word-out numbers. This check was run by hand and is not yet a script in the repo.

We also got one thing wrong along the way. After scoring prompts b and c on only four words, it looked like the wording change gave the whole gain and the examples added nothing. With all nine words it was the other way round. We now do not draw conclusions from a subset of words.

## 6. Result on the held-out word

Before looking at *kvinna* we fixed the system: prompt c, answer 1 if the score is 50 or more. Then we ran it once.

| System | macro-F1 on *kvinna* |
|---|---|
| Always 0 | 0.436 |
| Always 1 | 0.185 |
| Claude prompt a, cutoff 50 | 0.759 |
| **Claude prompt c, cutoff 50 (final system)** | **0.834** |
| Regression on prompt c score (learned cutoff 61) | 0.782 |

- A bootstrap 95% interval for the final system is 0.775 to 0.886. It is one word with 290 sentences, so the interval is wide.
- Prompt c beats prompt a by 0.075, with a bootstrap interval of +0.023 to +0.131. This agrees with what we saw on the training words.
- AUC is 0.962, so the ranking is very good. The errors are mostly misses: 41 correct 1s, 25 missed 1s, 5 false alarms, 219 correct 0s.
- The regression did worse here because it learned a cutoff of 61, which misses even more. A cutoff of 25 would have given 0.872, but we only know that after seeing the labels, so we do not claim it.

Two honesty notes. First, *kvinna* has now been used, so it cannot be used again to choose between systems. Second, early in the project one summary table included the Qwen AUC for *kvinna*. No decision was based on it, and no Claude result for *kvinna* was seen before the system was fixed.

## 7. Where the system still fails

On the training words prompt c makes 171 false alarms and only 34 misses, so on those words it says "yes" too easily. (On *kvinna* it was the opposite, which is one more sign that a single cutoff does not fit every word.)

The errors are concentrated in a few places:

| Word and era | Sentences | Error rate |
|---|---|---|
| dumpa, modern | 145 | 44% |
| fröken, modern | 47 | 40% |
| fru, old | 124 | 28% |
| skär, old | 98 | 22% |
| herre, old | 134 | 18% |
| everything else | | 0% to 11% |

From reading the errors:

- **dumpa**: the model cannot reliably tell the "dump waste" sense from the other uses.
- **fröken**: modern uses meaning "teacher" are labelled 0 even though the definition seems to fit them literally.
- **fru**: there are very few label-0 sentences, and in old sentences the score barely separates the two classes (AUC close to 0.5).

Some of this looks like a disagreement about where the annotators drew the line, not something a better prompt can easily fix. We have not checked this with a Swedish speaker.

## 8. Comparison with another group

Another group in the class fine-tuned an open model (Gemma, 31B, LoRA adapters, five runs averaged) on Russian and English data and applied it to the Swedish words. The numbers below are from their repository; we did not rerun their system.

| | Their system | Ours (prompt c) |
|---|---|---|
| Nine training words, mean | 0.780 | 0.782 |
| kvinna | 0.754 | 0.834 |

On the nine words the two are equal. The two systems are weak on the same words (*dumpa*, *fru*, *fröken*), which supports the idea that these words are hard because of the labels and not because of one particular model. The difference on *kvinna* is one word, so we would not read much into it.

Their approach uses open weights only. Ours depends on a paid API, see below.

## 9. Limitations and open questions

- **Paid API.** Our system calls a commercial model. We have not confirmed that the shared task or the course allows this. The other group's notes say open weights only, which we have not verified ourselves. If it is not allowed, our results still stand as an upper-bound comparison, but not as a submission.
- **Nine words.** All conclusions about "what helps" rest on nine words plus one test word.
- **Swedish only.** The prompts say "Swedish" and the examples are Swedish. The official test set is reported to cover six languages. We have not tested any other language.
- **Our regression adds nothing.** The plan was a logistic regression over LLM features. We built it and it works, but the honest result is that a fixed cutoff does just as well.
- **Not reproducible for free.** The scores are saved in the repo, so all tables can be rebuilt without calling the API. Re-scoring would cost money and could give slightly different numbers.
- **Cost.** All Claude runs together cost about $21. Prompt c is long because of the examples, so we cache the instructions per word, which brought it to roughly $0.003 to $0.004 per sentence.

## 10. How to reproduce

From the project folder, with the virtual environment set up from `requirements.txt`:

| Step | Command |
|---|---|
| Score sentences with Claude (needs `ANTHROPIC_API_KEY`; already done, results are in the repo) | `python src/claude_scores.py --prompt c` |
| Build the feature table for the training words | `python src/build_train_features.py` |
| Leave-one-word-out comparison of all models (section 4) | `python src/llm_lr_models.py` |
| Held-out word (section 6) | `python src/evaluate_test_word.py` |

Score files are in `data/processed/`: `sv_claude_scores.csv` (prompt a), `sv_claude_scores_b.csv`, `sv_claude_scores_c.csv`, and `sv_claude_scores_d.csv` and `sv_claude_scores_e.csv` (pilot sample only). ROC plots are in `results/`.

## 11. What is left

- Agree with the team how this fits with the time-feature direction on `main`. The branch was made before `main` was restructured, so merging needs some manual work.
- Find out whether a paid API is allowed.
- Make the prompt work for the other languages.
- Write the script that produces a submission file.

## Appendix: prompt text

**Prompt a (instructions)**

> You are an expert in Swedish lexical semantics, including historical Swedish from the 1880s-1910s. The sentences come from scanned newspapers, so older ones contain spelling and scanning errors.
>
> You get a sentence with one target word marked in [square brackets], and a definition of one particular sense of that word. Judge whether the target word is used in that sense in the sentence.
>
> Answer with a single whole number from 0 to 100 and nothing else:
> 0 = the word is clearly used in a different sense
> 100 = the word is clearly used in exactly the defined sense
> Use the numbers in between when the sentence is ambiguous or the sense only partly matches.

**Prompts b, c and d (instructions)**

> You are an expert in Swedish lexical semantics, including historical Swedish from the 1880s-1910s. The sentences come from scanned newspapers, so older ones contain spelling and scanning errors.
>
> You get a sentence with one target word marked in [square brackets], the year the sentence was written, and a definition of one particular sense of that word. Judge whether the defined sense applies to the target word in this sentence.
>
> A single use of a word can fit more than one sense at the same time. Count the defined sense as applying whenever it is a reasonable reading of the word in this sentence, even if another sense (for example a broader one, or a use as a title) fits as well. The defined sense does not have to be the only reading or the best one.
>
> Answer with a single whole number from 0 to 100 and nothing else, with no explanation:
> 0 = the defined sense clearly does not apply
> 100 = the defined sense clearly applies
> Use the numbers in between when you are unsure.

**Added for prompts c and d, followed by the examples**

> Below are examples for other words, with the judgment of the human annotators. Use them to learn how the annotators decide, especially in borderline cases. They are about different words, so do not copy their answers.

Each example gives the target word, the year, about 150 characters of the sentence on each side of the target word, the definition, and "Annotators: the defined sense applies" or "does not apply".
