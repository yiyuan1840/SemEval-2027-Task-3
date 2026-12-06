"""
Compute a Claude score for every sentence, to use as a feature.

This is the same idea as llm_scores.py, but with a much stronger model
that we reach over the internet (the Claude API) instead of running a
small model on the laptop.

For each sentence we send Claude the sentence (with the target word in
[brackets]) and the definition, and ask for a number from 0 to 100:
    0   = the word clearly does NOT have this meaning here
    100 = the word clearly DOES have this meaning here

There are three versions of the question ("prompts"). Each one saves its
scores to its own file, so they can be compared and used together:
    a   the first version: "is the word used in exactly this sense?"
        No labels are sent or used.
    b   "does this sense apply, even if another sense fits too?", and
        Claude is also told the year of the sentence. No labels are used.
    c   the same as b, plus a few solved examples taken from the OTHER
        training words (never from the word being scored, and never from
        the test word). This one does use training labels.
    d   the same as c, but the examples are all from the same era (old or
        modern) as the sentence that is being scored.
    e   the same as c, but the instructions start with one extra sentence
        that asks Claude to imagine being a newspaper reporter from the
        era of the sentence (1880s-1910s, or today).

Input:  data/interim/sv_master.csv, data/interim/sv_splits.csv
Output: data/processed/sv_claude_scores.csv    (prompt a: claude_score)
        data/processed/sv_claude_scores_b.csv  (prompt b: claude_score_b)
        data/processed/sv_claude_scores_c.csv  (prompt c: claude_score_c)
        data/processed/sv_claude_scores_d.csv  (prompt d: claude_score_d)
        data/processed/sv_claude_scores_e.csv  (prompt e: claude_score_e)

Before running, set your API key in the terminal (it costs API credit):
    PowerShell:   $env:ANTHROPIC_API_KEY = "sk-ant-..."
    Mac / Linux:  export ANTHROPIC_API_KEY="sk-ant-..."

How to run (from the project folder):
    python src/claude_scores.py --limit 20     try 20 sentences only
    python src/claude_scores.py                score everything, prompt a
    python src/claude_scores.py --prompt b     score everything, prompt b
    python src/claude_scores.py --prompt c --words fru,herre
                                               only these words, prompt c

The file is saved as it goes. If the run stops halfway, just run it again:
sentences that already have a score are skipped.
"""

import argparse
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
import pandas as pd

MODEL_NAME = "claude-opus-5-5"

# How hard the model thinks before answering: "low", "medium" or "high".
# Higher = slower and more expensive, possibly more accurate.
EFFORT = "medium"

# How many sentences are sent at the same time
WORKERS = 4

# Price in dollars per 1 million tokens, only used to print the cost
PRICE_INPUT = 4.00
PRICE_OUTPUT = 20.00

PROJECT_DIR = Path(__file__).resolve().parent.parent
MASTER_FILE = PROJECT_DIR / "data" / "interim" / "sv_master.csv"
SPLITS_FILE = PROJECT_DIR / "data" / "interim" / "sv_splits.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

# For prompt c: how many characters of the sentence to show on each side
# of the target word in an example (keeps the examples short)
EXAMPLE_WINDOW = 150

# For prompt d: how many examples with label 1, and how many with label 0
EXAMPLES_PER_LABEL = 8


def output_file(prompt):
    """The file that the scores of this prompt version are saved in."""
    if prompt == "a":
        return OUTPUT_DIR / "sv_claude_scores.csv"
    return OUTPUT_DIR / f"sv_claude_scores_{prompt}.csv"


def score_column(prompt):
    """The name of the score column for this prompt version."""
    if prompt == "a":
        return "claude_score"
    return "claude_score_" + prompt


# Prompt a
INSTRUCTIONS = (
    "You are an expert in Swedish lexical semantics, including historical "
    "Swedish from the 1880s-1910s. The sentences come from scanned "
    "newspapers, so older ones contain spelling and scanning errors.\n\n"
    "You get a sentence with one target word marked in [square brackets], "
    "and a definition of one particular sense of that word. Judge whether "
    "the target word is used in that sense in the sentence.\n\n"
    "Answer with a single whole number from 0 to 100 and nothing else:\n"
    "0 = the word is clearly used in a different sense\n"
    "100 = the word is clearly used in exactly the defined sense\n"
    "Use the numbers in between when the sentence is ambiguous or the "
    "sense only partly matches."
)

# Prompts b and c
INSTRUCTIONS_B = (
    "You are an expert in Swedish lexical semantics, including historical "
    "Swedish from the 1880s-1910s. The sentences come from scanned "
    "newspapers, so older ones contain spelling and scanning errors.\n\n"
    "You get a sentence with one target word marked in [square brackets], "
    "the year the sentence was written, and a definition of one particular "
    "sense of that word. Judge whether the defined sense applies to the "
    "target word in this sentence.\n\n"
    "A single use of a word can fit more than one sense at the same time. "
    "Count the defined sense as applying whenever it is a reasonable "
    "reading of the word in this sentence, even if another sense (for "
    "example a broader one, or a use as a title) fits as well. The defined "
    "sense does not have to be the only reading or the best one.\n\n"
    "Answer with a single whole number from 0 to 100 and nothing else, "
    "with no explanation:\n"
    "0 = the defined sense clearly does not apply\n"
    "100 = the defined sense clearly applies\n"
    "Use the numbers in between when you are unsure."
)

# Prompt e: one extra sentence at the very start, chosen by the era of the
# sentence that is being scored
ROLE_BY_ERA = {
    "old": (
        "Imagine you are a Swedish newspaper reporter working in the "
        "1880s-1910s. You read and write newspaper text like this every "
        "day, and you understand each word the way readers of that time "
        "did.\n\n"
    ),
    "modern": (
        "Imagine you are a Swedish newspaper reporter working in the "
        "2000s-2020s. You read and write newspaper text like this every "
        "day, and you understand each word the way readers of today "
        "do.\n\n"
    ),
}

EXAMPLES_INTRO = (
    "\n\nBelow are examples for other words, with the judgment of the "
    "human annotators. Use them to learn how the annotators decide, "
    "especially in borderline cases. They are about different words, so "
    "do not copy their answers.\n"
)


def mark_target(row):
    """The sentence with the target word in [brackets]."""
    text = row["text"]
    start = row["start"]
    end = row["end"]
    return text[:start] + "[" + text[start:end] + "]" + text[end:]


def format_example(row):
    """The text of one solved example."""
    # Only show the part of the sentence around the target word
    marked = mark_target(row)
    left = max(0, row["start"] - EXAMPLE_WINDOW)
    right = row["end"] + 2 + EXAMPLE_WINDOW  # +2 for the brackets
    snippet = marked[left:right]

    if row["label"] == 1:
        judgment = "the defined sense applies"
    else:
        judgment = "the defined sense does not apply"

    return (
        f"\nTarget word: {row['word']}\n"
        f"Year: {row['year']}\n"
        f"Sentence: ... {snippet} ...\n"
        f"Definition: {row['definition']}\n"
        f"Annotators: {judgment}\n"
    )


def make_examples(master, train_words, scored_word):
    """
    For prompt c: pick solved examples from the other training words.

    From every training word except the one being scored we take one
    sentence with label 1 and one with label 0. For label 1 we prefer a
    sentence that the annotators gave several senses at once (gold_senses
    like "1;5"), because those are the cases that are easy to get wrong.
    The choice is random but fixed, so it is the same in every run.
    """
    parts = []
    for word in train_words:
        if word == scored_word:
            continue
        word_rows = master[master["word"] == word]

        positives = word_rows[word_rows["label"] == 1]
        several_senses = positives[positives["gold_senses"].str.contains(";")]
        if len(several_senses) > 0:
            positives = several_senses
        negatives = word_rows[word_rows["label"] == 0]

        chosen = [positives.sample(1, random_state=0).iloc[0],
                  negatives.sample(1, random_state=0).iloc[0]]

        for row in chosen:
            parts.append(format_example(row))
    return EXAMPLES_INTRO + "".join(parts)


def make_examples_same_era(master, train_words, scored_word, era):
    """
    For prompt d: like make_examples, but every example comes from the
    same era ("old" or "modern") as the sentence that is being scored.

    The idea: old newspaper sentences are judged with the help of other old
    sentences, and modern ones with modern ones.

    We still want 16 examples, 8 with label 1 and 8 with label 0. Not every
    word has sentences in both eras, so we go around the other training
    words in turn, taking one sentence from each, until we have 8.
    """
    same_era = master[(master["era"] == era)
                      & (master["word"].isin(train_words))
                      & (master["word"] != scored_word)]

    chosen = []
    for label in [1, 0]:
        # For every word: its sentences with this label, in a fixed random
        # order. For label 1, the ones with several senses come first.
        queues = []
        for word in sorted(same_era["word"].unique()):
            rows = same_era[(same_era["word"] == word)
                            & (same_era["label"] == label)]
            rows = rows.sample(frac=1, random_state=0)
            if label == 1:
                several = rows["gold_senses"].str.contains(";")
                rows = pd.concat([rows[several], rows[~several]])
            if len(rows) > 0:
                queues.append([row for _, row in rows.iterrows()])

        # Take one sentence from each word in turn until we have 8
        picked = []
        while len(picked) < EXAMPLES_PER_LABEL and len(queues) > 0:
            for queue in queues:
                if len(picked) < EXAMPLES_PER_LABEL and len(queue) > 0:
                    picked.append(queue.pop(0))
            queues = [queue for queue in queues if len(queue) > 0]
        chosen = chosen + picked

    # Show the examples word by word, like in prompt c
    chosen.sort(key=lambda row: (row["word"], -row["label"]))
    return EXAMPLES_INTRO + "".join(format_example(row) for row in chosen)


def make_instructions(prompt, master, train_words, scored_word, era=None):
    """
    The instructions (system prompt) for one prompt version and word.
    Prompts d and e also need the era of the sentences that will be scored.
    """
    if prompt == "a":
        return INSTRUCTIONS
    if prompt == "b":
        return INSTRUCTIONS_B
    if prompt == "c":
        return INSTRUCTIONS_B + make_examples(master, train_words, scored_word)
    if prompt == "e":
        return (ROLE_BY_ERA[era] + INSTRUCTIONS_B
                + make_examples(master, train_words, scored_word))
    return INSTRUCTIONS_B + make_examples_same_era(
        master, train_words, scored_word, era
    )


def make_prompt(row, prompt="a"):
    """Build the question for one sentence, with the target word in brackets."""
    marked = mark_target(row)

    if prompt == "a":
        return (
            f"Target word (dictionary form): {row['word']}\n\n"
            f"Sentence: {marked}\n\n"
            f"Definition: {row['definition']}"
        )

    # Prompts b, c and d also give the year
    return (
        f"Target word (dictionary form): {row['word']}\n\n"
        f"Year: {row['year']}\n\n"
        f"Sentence: {marked}\n\n"
        f"Definition: {row['definition']}"
    )


def score_one(client, row, prompt="a", instructions=INSTRUCTIONS):
    """
    Ask Claude about one sentence.

    Returns (score, input_tokens, output_tokens). The score is None if
    something went wrong; that sentence is then tried again on the next run.
    """
    try:
        response = client.beta.messages.create(
            model=MODEL_NAME,
            max_tokens=16000,
            output_config={"effort": EFFORT},
            # If the model declines a request, let the API retry it on
            # another Claude model instead of returning nothing
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            # The instructions are the same for every sentence of a word.
            # "cache_control" lets the API remember them, so that long
            # instructions (prompt c) are much cheaper after the first time.
            system=[{
                "type": "text",
                "text": instructions,
                "cache_control": {"type": "ephemeral"},
            }],
            messages=[{"role": "user", "content": make_prompt(row, prompt)}],
        )
    except anthropic.AuthenticationError:
        raise  # a wrong API key will fail for every sentence: stop the run
    except anthropic.RateLimitError:
        print("  rate limited, skipping", row["sentence_id"])
        return None, 0, 0
    except anthropic.APIStatusError as error:
        if "credit balance" in str(error.message):
            # The account has run out of credit: every sentence will fail
            raise
        print("  API error", error.status_code, "on", row["sentence_id"],
              "-", str(error.message)[:100])
        return None, 0, 0
    except anthropic.APIConnectionError:
        print("  network error on", row["sentence_id"])
        return None, 0, 0

    # Input tokens, counted the way they are billed: tokens written to the
    # cache cost 1.25 times the normal price, tokens read from it 0.05 times
    usage = response.usage
    input_tokens = round(
        usage.input_tokens
        + 1.25 * (usage.cache_creation_input_tokens or 0)
        + 0.05 * (usage.cache_read_input_tokens or 0)
    )
    output_tokens = response.usage.output_tokens

    if response.stop_reason == "refusal":
        print("  model declined", row["sentence_id"])
        return None, input_tokens, output_tokens

    # The answer is in the text part of the response (the response can
    # also contain "thinking" parts, which we ignore)
    answer = ""
    for block in response.content:
        if block.type == "text":
            answer = answer + block.text

    # The answer should be just a number like "85" (sometimes written
    # in bold, like "**85**")
    # Sometimes Claude writes a short explanation first and puts the number
    # on the last line. Then we only look at the last line.
    lines = answer.strip().splitlines()
    last_line = lines[-1] if len(lines) > 0 else ""
    match = re.fullmatch(r"[\s*]*(\d{1,3})[\s*]*", last_line)
    if match is None or int(match.group(1)) > 100:
        print("  unexpected answer", repr(answer[:60]), "on", row["sentence_id"])
        return None, input_tokens, output_tokens

    return int(match.group(1)), input_tokens, output_tokens


def save(done, file):
    """Save the scores collected so far."""
    file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(done).to_csv(file, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="a", choices=["a", "b", "c", "d", "e"],
                        help="which version of the question to use")
    parser.add_argument("--words", default="",
                        help="only score these words, separated by commas")
    parser.add_argument("--limit", type=int, default=0,
                        help="only score this many sentences (for a trial)")
    args = parser.parse_args()

    file = output_file(args.prompt)
    column = score_column(args.prompt)

    master = pd.read_csv(MASTER_FILE, dtype={"gold_senses": str})
    splits = pd.read_csv(SPLITS_FILE)
    train_words = sorted(splits[splits["split"] == "train"]["word"])

    # Sentences that were already scored in an earlier run
    done = []
    if file.exists():
        done = pd.read_csv(file).to_dict("records")
    done_ids = set((d["word"], d["sentence_id"]) for d in done)

    wanted_words = [w for w in args.words.split(",") if w != ""]
    for word in wanted_words:
        if word not in set(master["word"]):
            print("Error: the word", word, "is not in the data.")
            raise SystemExit(1)

    todo = []
    for i in range(len(master)):
        row = master.iloc[i]
        if len(wanted_words) > 0 and row["word"] not in wanted_words:
            continue
        if (row["word"], row["sentence_id"]) not in done_ids:
            todo.append(row)

    if args.limit > 0:
        todo = todo[: args.limit]

    print("Prompt:", args.prompt, " Output column:", column)
    print("Already scored:", len(done), " To score now:", len(todo))
    if len(todo) == 0:
        return

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Error: ANTHROPIC_API_KEY is not set.")
        print("See the top of this file for how to set it.")
        raise SystemExit(1)

    # The instructions are the same for all sentences of a word
    # (for prompt d: for all sentences of a word from the same era)
    instructions = {}
    for row in todo:
        key = (row["word"], row["era"])
        if key not in instructions:
            instructions[key] = make_instructions(
                args.prompt, master, train_words, row["word"], row["era"]
            )

    client = anthropic.Anthropic(max_retries=5)

    total_input = 0
    total_output = 0
    failed = 0

    def score_row(row):
        key = (row["word"], row["era"])
        return score_one(client, row, args.prompt, instructions[key])

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = pool.map(score_row, todo)

        for count, (row, result) in enumerate(zip(todo, results), start=1):
            score, input_tokens, output_tokens = result
            total_input = total_input + input_tokens
            total_output = total_output + output_tokens

            if score is None:
                failed = failed + 1
            else:
                done.append({
                    "word": row["word"],
                    "sentence_id": row["sentence_id"],
                    column: score,
                })

            if count % 25 == 0 or count == len(todo):
                save(done, file)
                print(f"  {count}/{len(todo)}  {row['word']}  score = {score}",
                      flush=True)

    cost = total_input / 1e6 * PRICE_INPUT + total_output / 1e6 * PRICE_OUTPUT
    print()
    print("Scored:", len(todo) - failed, " Failed:", failed)
    print(f"Tokens: {total_input} in, {total_output} out  (about ${cost:.2f})")
    if failed < len(todo):
        per_sentence = cost / (len(todo) - failed)
        print(f"About ${per_sentence:.4f} per sentence")
    if failed > 0:
        print("Run the script again to retry the failed sentences.")
    print("Saved", file)


if __name__ == "__main__":
    main()
