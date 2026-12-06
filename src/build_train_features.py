"""
Build the feature table for the 9 training words.

One row per sentence of every training word. The test word (kvinna) is
left out completely: it has no rows here.

Columns added to the master table:
    tfidf_sim    cosine similarity between the sentence and its definition
                 (TF-IDF fit on that word's own sentences + definition, no labels)
    llm_score    log P("Ja") - log P("Nej") from llm_scores.py
    tfidf_sim_z  tfidf_sim as a z-score within its word
    llm_score_z  llm_score as a z-score within its word
    llm_score_rank  where llm_score ranks within its word, from 0 to 1
    claude_score, claude_score_z, claude_score_rank
                 the same three, for the 0-100 score from claude_scores.py
                 (only added if that script has been run)
    claude_score_b, claude_score_c
                 the 0-100 scores from the two other versions of the
                 Claude question (claude_scores.py --prompt b / c), if run

The z-score columns put every word on the same scale (mean 0, std 1 within
each word). The z-scores and the rank are computed without labels, so the
same thing can be done for a test word at prediction time.

Input:  data/interim/sv_master.csv, data/interim/sv_splits.csv
        data/processed/sv_llm_scores.csv   (made by llm_scores.py)
        data/processed/sv_claude_scores.csv, sv_claude_scores_b.csv,
        sv_claude_scores_c.csv   (made by claude_scores.py, optional)
Output: data/processed/sv_train_features.csv

How to run (from the project folder):
    python src/build_train_features.py
"""

from pathlib import Path

import pandas as pd

from make_splits import load_split
from tfidf_models import make_vectorizer, definition_similarity

PROJECT_DIR = Path(__file__).resolve().parent.parent
LLM_FILE = PROJECT_DIR / "data" / "processed" / "sv_llm_scores.csv"
CLAUDE_FILE = PROJECT_DIR / "data" / "processed" / "sv_claude_scores.csv"
OUTPUT_FILE = PROJECT_DIR / "data" / "processed" / "sv_train_features.csv"


def add_tfidf_sim(train):
    """Add a tfidf_sim column, computed one word at a time."""
    train["tfidf_sim"] = 0.0
    for word in train["word"].unique():
        rows = train["word"] == word
        word_df = train[rows]

        vectorizer = make_vectorizer()
        vectorizer.fit(list(word_df["text"]) + list(word_df["definition"].unique()))

        similarities = definition_similarity(vectorizer, word_df)
        train.loc[rows, "tfidf_sim"] = [s[0] for s in similarities]
    return train


def add_z_score(train, column):
    """Add <column>_z: the column as a z-score within each word."""
    word_mean = train.groupby("word")[column].transform("mean")
    word_std = train.groupby("word")[column].transform("std")
    train[column + "_z"] = (train[column] - word_mean) / word_std
    return train


def add_rank(train, column):
    """
    Add <column>_rank: where the sentence ranks among the sentences of the
    same word, from 0 to 1 (close to 0 = lowest score for that word,
    1 = highest score for that word).
    """
    train[column + "_rank"] = train.groupby("word")[column].rank(pct=True)
    return train


def main():
    if not LLM_FILE.exists():
        print("Error:", LLM_FILE, "does not exist. Run src/llm_scores.py first.")
        raise SystemExit(1)

    # Only the training words; the test word is not in here
    train, test = load_split()
    print("Training words:", sorted(train["word"].unique()))
    print("Left out (test):", sorted(test["word"].unique()))

    # Add the LLM score for each sentence
    llm = pd.read_csv(LLM_FILE)
    train = train.merge(llm[["word", "sentence_id", "llm_score"]],
                        on=["word", "sentence_id"], how="left")
    missing = train["llm_score"].isna().sum()
    if missing > 0:
        print("Warning:", missing, "sentences have no LLM score")

    # Add the TF-IDF similarity
    train = add_tfidf_sim(train)

    # Within-word z-scores
    train = add_z_score(train, "tfidf_sim")
    train = add_z_score(train, "llm_score")

    # Within-word rank of the LLM score (0 to 1)
    train = add_rank(train, "llm_score")

    # The Claude score (optional: only if claude_scores.py has been run).
    # It gets the same z-score and rank columns as the LLM score.
    if CLAUDE_FILE.exists():
        claude = pd.read_csv(CLAUDE_FILE)
        train = train.merge(claude[["word", "sentence_id", "claude_score"]],
                            on=["word", "sentence_id"], how="left")
        missing = train["claude_score"].isna().sum()
        if missing > 0:
            print("Warning:", missing, "sentences have no Claude score")
        train = add_z_score(train, "claude_score")
        train = add_rank(train, "claude_score")
    else:
        print("No Claude scores found (run src/claude_scores.py to add them)")

    # The scores from the other two versions of the Claude question
    # (prompts b and c in claude_scores.py), if they have been run.
    # No z-score or rank for these: on this data those made things worse.
    for prompt in ["b", "c"]:
        file = PROJECT_DIR / "data" / "processed" / f"sv_claude_scores_{prompt}.csv"
        column = "claude_score_" + prompt
        if file.exists():
            scores = pd.read_csv(file)
            train = train.merge(scores[["word", "sentence_id", column]],
                                on=["word", "sentence_id"], how="left")
            missing = train[column].isna().sum()
            if missing > 0:
                print("Warning:", missing, "sentences have no", column)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUTPUT_FILE, index=False)

    print("Rows:", len(train), " Words:", train["word"].nunique())
    print("Saved", OUTPUT_FILE)


if __name__ == "__main__":
    main()
