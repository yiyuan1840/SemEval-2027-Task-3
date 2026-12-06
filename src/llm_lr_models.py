"""
Step 3: logistic regression on the LLM score features, evaluated with
leave-one-word-out CV.

Each sentence is described by a few numbers (no text at all):
    llm_score       the raw LLM score, log P("Ja") - log P("Nej")
    llm_score_z     how far the score is above/below its word's average
    llm_score_rank  where the score ranks within its word (0 to 1)
    era_old         1 if the sentence is from 1880-1915, 0 if from 2006-2023
    tfidf_sim_z     how similar the sentence is to the definition (TF-IDF),
                    compared to its word's average

Logistic regression learns one weight per number plus an offset:
    total = w1 * llm_score_z + w2 * llm_score_rank + w3 * era_old + offset
and answers 1 when the total is high enough.

It is trained on 8 words and tested on the 9th. Because the features are
not about any particular word, what it learns can carry over to a word it
has never seen.

We compare a few versions that differ only in which features they use:
    llm_only          no training: just "is the LLM score above 0?"
    lr_z_rank_era     the planned model
    lr_z_rank         the same without era
    lr_raw_z_rank_era the same plus the raw LLM score
    lr_z_rank_tfidf   lr_z_rank plus the TF-IDF similarity (tfidf_sim_z)

If claude_scores.py and build_train_features.py have been run, we also
compare models that use the Claude scores (0-100) instead. There are three
versions of the Claude question: a, b and c (see claude_scores.py).
    claude_a_only     no training: "is the score of prompt a 50 or more?"
    claude_b_only     the same for prompt b
    claude_c_only     the same for prompt c
    claude_a_z_rank   regression on the z-score and rank of prompt a
                      (kept to show that this makes things worse)
    lr_claude_a       regression on the raw score of prompt a
    lr_claude_c       regression on the raw score of prompt c
    lr_claude_abc     regression on the raw scores of all three prompts
    lr_claude_abc_era the same plus era

Input:  data/processed/sv_train_features.csv  (made by build_train_features.py)
Output: results/roc_llm_lr.png, and the scores printed on screen

How to run (from the project folder):
    python src/llm_lr_models.py
"""

import math
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluate_cv import run_cv, plot_roc
from tfidf_models import tfidf_definition_sim

PROJECT_DIR = Path(__file__).resolve().parent.parent
FEATURES_FILE = PROJECT_DIR / "data" / "processed" / "sv_train_features.csv"

FEATURE_COLUMNS = ["llm_score", "llm_score_z", "llm_score_rank", "tfidf_sim_z"]
CLAUDE_COLUMNS = ["claude_score", "claude_score_z", "claude_score_rank",
                  "claude_score_b", "claude_score_c"]


def add_features(part):
    """
    Look up the feature columns for these sentences.

    run_cv gives us sentences from the master table, which has no LLM
    columns. We find them in the feature table by (word, sentence_id).
    """
    features = pd.read_csv(FEATURES_FILE)

    # The Claude columns are only there if claude_scores.py has been run
    columns = FEATURE_COLUMNS + [
        column for column in CLAUDE_COLUMNS if column in features.columns
    ]
    features = features[["word", "sentence_id"] + columns]

    part = part.merge(features, on=["word", "sentence_id"], how="left")
    if part[columns].isna().any().any():
        print("Error: some sentences have no features.")
        print("Run src/build_train_features.py first.")
        raise SystemExit(1)

    # era is text ("old" / "modern"); the model needs a number
    part["era_old"] = (part["era"] == "old").astype(int)
    return part


def make_lr_model(columns, balanced=True, scale=False):
    """
    Build a model function that trains logistic regression on the given
    feature columns. The result can be passed straight to run_cv.

    balanced=True  label 1 is rare for most words, and the metric (macro-F1)
                   counts both labels equally, so mistakes on the rare label
                   are made to cost as much as mistakes on the common one.
                   We turn this off for the Claude scores: they already put
                   the line between 0 and 1 in a good place, and balancing
                   moves it.
    scale=True     first put every feature on the same scale (mean 0,
                   std 1 over the training sentences). Useful for the
                   0-100 Claude scores, which are much larger numbers than
                   the other features.
    """
    def model(train_part, val_part):
        train_part = add_features(train_part)
        val_part = add_features(val_part)

        train_x = train_part[columns]
        val_x = val_part[columns]
        if scale:
            scaler = StandardScaler().fit(train_x)
            train_x = scaler.transform(train_x)
            val_x = scaler.transform(val_x)

        class_weight = "balanced" if balanced else None
        lr = LogisticRegression(class_weight=class_weight, max_iter=1000)
        lr.fit(train_x, train_part["label"])

        # Show the formula that was learned in this round
        weights = ", ".join(
            f"{column} {weight:+.2f}" for column, weight in zip(columns, lr.coef_[0])
        )
        print(f"    weights: {weights}, offset {lr.intercept_[0]:+.2f}")

        return list(lr.predict_proba(val_x)[:, 1])

    return model


def llm_only(train_part, val_part):
    """
    No training. Turn the raw LLM score into a number between 0 and 1,
    so that a score above 0 (the LLM leans "Ja") becomes above 0.5.
    """
    val_part = add_features(val_part)
    return [1 / (1 + math.exp(-score)) for score in val_part["llm_score"]]


def make_claude_only(column):
    """
    No training. Use one Claude score (0-100) directly, so that a score of
    50 or more counts as label 1.
    """
    def model(train_part, val_part):
        val_part = add_features(val_part)
        return [score / 100 for score in val_part[column]]

    return model


if __name__ == "__main__":
    lr_z_rank_era = make_lr_model(["llm_score_z", "llm_score_rank", "era_old"])
    lr_z_rank = make_lr_model(["llm_score_z", "llm_score_rank"])
    lr_raw_z_rank_era = make_lr_model(
        ["llm_score", "llm_score_z", "llm_score_rank", "era_old"]
    )
    lr_z_rank_tfidf = make_lr_model(
        ["llm_score_z", "llm_score_rank", "tfidf_sim_z"]
    )

    results = [
        run_cv(tfidf_definition_sim, "tfidf_definition_sim"),
        run_cv(llm_only, "llm_only"),
        run_cv(lr_z_rank_era, "lr_z_rank_era"),
        run_cv(lr_z_rank, "lr_z_rank"),
        run_cv(lr_raw_z_rank_era, "lr_raw_z_rank_era"),
        run_cv(lr_z_rank_tfidf, "lr_z_rank_tfidf"),
    ]

    # The models with the Claude scores, if claude_scores.py has been run
    # for all three prompts
    feature_columns = pd.read_csv(FEATURES_FILE, nrows=1).columns
    if all(column in feature_columns for column in CLAUDE_COLUMNS):
        all_three = ["claude_score", "claude_score_b", "claude_score_c"]

        claude_a_z_rank = make_lr_model(["claude_score_z", "claude_score_rank"])
        lr_claude_a = make_lr_model(["claude_score"], balanced=False, scale=True)
        lr_claude_c = make_lr_model(["claude_score_c"], balanced=False, scale=True)
        lr_claude_abc = make_lr_model(all_three, balanced=False, scale=True)
        lr_claude_abc_era = make_lr_model(
            all_three + ["era_old"], balanced=False, scale=True
        )

        claude_results = [
            run_cv(make_claude_only("claude_score"), "claude_a_only"),
            run_cv(make_claude_only("claude_score_b"), "claude_b_only"),
            run_cv(make_claude_only("claude_score_c"), "claude_c_only"),
            run_cv(claude_a_z_rank, "claude_a_z_rank"),
            run_cv(lr_claude_a, "lr_claude_a"),
            run_cv(lr_claude_c, "lr_claude_c"),
            run_cv(lr_claude_abc, "lr_claude_abc"),
            run_cv(lr_claude_abc_era, "lr_claude_abc_era"),
        ]
        results = results + claude_results

        # A second, less crowded plot with only the main models
        plot_roc(
            [results[1], results[5]] + claude_results[:3] + claude_results[6:7],
            filename="roc_claude.png",
        )
    else:
        print("Not all Claude scores are in the feature table,")
        print("skipping the Claude models.")
        print()

    plot_roc(results, filename="roc_llm_lr.png")

    print()
    print("Summary (mean macro-F1 over the 9 validation words):")
    for result in results:
        print(f"  {result['name']:22s} {result['mean_f1']:.3f}")
