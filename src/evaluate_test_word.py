"""
Final check on the held-out test word (kvinna).

The system was fixed BEFORE this was run for the first time:
    score = the Claude score from prompt c (see claude_scores.py)
    answer 1 if the score is 50 or more, otherwise 0

The test word was never used to choose the prompt or the cutoff, so this
is the honest estimate of how well the system does on a word it has not
seen. Do not use this script to try out new ideas: once you pick a
system because it does well here, the number is no longer honest.

For comparison it also prints:
    always 0 / always 1   the two trivial baselines
    prompt a              the first version of the Claude question
    regression            logistic regression on the prompt c score,
                          trained on the 9 training words

Input:  data/interim/sv_master.csv, data/interim/sv_splits.csv
        data/processed/sv_claude_scores.csv    (prompt a)
        data/processed/sv_claude_scores_c.csv  (prompt c)

How to run (from the project folder):
    python src/evaluate_test_word.py
"""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from make_splits import load_split

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

CUTOFF = 50


def macro_f1(true_labels, predictions):
    return f1_score(true_labels, predictions, average="macro", zero_division=0)


def main():
    train, test = load_split()

    # Add the Claude scores of prompts a and c to both tables
    for file in ["sv_claude_scores.csv", "sv_claude_scores_c.csv"]:
        scores = pd.read_csv(PROCESSED_DIR / file)
        train = train.merge(scores, on=["word", "sentence_id"], how="left")
        test = test.merge(scores, on=["word", "sentence_id"], how="left")

    if test["claude_score_c"].isna().any():
        print("Error: some test sentences have no prompt c score.")
        print("Run: python src/claude_scores.py --prompt c")
        raise SystemExit(1)

    true_labels = test["label"]
    print("Test word:", ", ".join(test["word"].unique()))
    print("Sentences:", len(test), " Share of label 1:",
          round(true_labels.mean(), 3))
    print()

    print("macro-F1")
    print(f"  always 0              {macro_f1(true_labels, [0] * len(test)):.3f}")
    print(f"  always 1              {macro_f1(true_labels, [1] * len(test)):.3f}")

    predictions_a = (test["claude_score"] >= CUTOFF).astype(int)
    print(f"  prompt a, cutoff {CUTOFF}   {macro_f1(true_labels, predictions_a):.3f}")

    predictions_c = (test["claude_score_c"] >= CUTOFF).astype(int)
    print(f"  prompt c, cutoff {CUTOFF}   {macro_f1(true_labels, predictions_c):.3f}"
          "   <- the final system")

    # Logistic regression on the prompt c score, trained on the 9 training
    # words. It learns its own cutoff instead of using 50.
    lr = LogisticRegression(max_iter=1000)
    lr.fit(train[["claude_score_c"]], train["label"])
    predictions_lr = lr.predict(test[["claude_score_c"]])
    learned_cutoff = -lr.intercept_[0] / lr.coef_[0][0]
    print(f"  prompt c, regression  {macro_f1(true_labels, predictions_lr):.3f}"
          f"   (it learned a cutoff of {learned_cutoff:.0f})")

    print()
    print("AUC (how well the score ranks the sentences, no cutoff needed)")
    print(f"  prompt a   {roc_auc_score(true_labels, test['claude_score']):.3f}")
    print(f"  prompt c   {roc_auc_score(true_labels, test['claude_score_c']):.3f}")

    print()
    print("Final system, counts of right and wrong answers:")
    correct_1 = ((predictions_c == 1) & (true_labels == 1)).sum()
    missed_1 = ((predictions_c == 0) & (true_labels == 1)).sum()
    wrong_1 = ((predictions_c == 1) & (true_labels == 0)).sum()
    correct_0 = ((predictions_c == 0) & (true_labels == 0)).sum()
    print("  label 1, answered 1:", correct_1)
    print("  label 1, answered 0:", missed_1, " (missed)")
    print("  label 0, answered 1:", wrong_1, " (false alarm)")
    print("  label 0, answered 0:", correct_0)


if __name__ == "__main__":
    main()
