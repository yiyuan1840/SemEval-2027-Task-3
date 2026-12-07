"""Paired permutation tests for comparing out-of-fold model predictions."""

import numpy as np
import pandas as pd
from itertools import product
from sklearn.metrics import f1_score


def paired_lemma_permutation_test(
    df: pd.DataFrame,
    folds: list,
    predict_a,
    predict_b,
) -> dict:
    """Compare predictors with an exact paired, lemma-level permutation test.

    Inputs:
        df: DataFrame containing `word` and `label`, plus the feature columns
            required by both predictors.
        folds: Shared train/validation index pairs, such as those returned by
            within_cv. Both predictors use these exact same folds.
        predict_a: Predictor taking (train_rows, validation_rows) and
            returning one hard prediction per validation row.
        predict_b: The other predictor, with the same input and output format.
    Output:
        A dictionary containing each model's mean per-lemma macro-F1, their
        observed difference (B minus A), the exact two-sided p-value,
        and the total number of exact permutations.

    Each permutation swaps model A and model B's predictions for a whole
    lemma. This preserves the pairing and keeps each lemma's predictions
    together.
    """
    # Collect paired out-of-fold predictions for every row.
    prediction_rows = []

    for train_indices, validation_indices in folds:
        train_rows = df.loc[train_indices]
        validation_rows = df.loc[validation_indices]

        predictions_a = list(predict_a(train_rows, validation_rows))
        predictions_b = list(predict_b(train_rows, validation_rows))

        if len(predictions_a) != len(validation_rows):
            raise ValueError("predict_a returned the wrong number of predictions.")
        if len(predictions_b) != len(validation_rows):
            raise ValueError("predict_b returned the wrong number of predictions.")

        for word, label, prediction_a, prediction_b in zip(
            validation_rows["word"],
            validation_rows["label"],
            predictions_a,
            predictions_b,
        ):
            prediction_rows.append({
                "word": word,
                "label": label,
                "prediction_a": prediction_a,
                "prediction_b": prediction_b,
            })

    predictions = pd.DataFrame(prediction_rows)

    # Compute macro-F1 separately for each lemma.
    lemma_scores = []
    for word, word_rows in predictions.groupby("word", sort=False):
        labels = word_rows["label"].tolist()
        score_a = f1_score(
            labels,
            word_rows["prediction_a"].tolist(),
            average="macro",
            zero_division=0,
        )
        score_b = f1_score(
            labels,
            word_rows["prediction_b"].tolist(),
            average="macro",
            zero_division=0,
        )
        lemma_scores.append((word, score_a, score_b))

    scores = pd.DataFrame(
        lemma_scores,
        columns=["word", "score_a", "score_b"],
    )
    observed_difference = (scores["score_b"] - scores["score_a"]).mean()

    # Enumerate every possible assignment of paired scores to model A or B.
    # There are 2^n_lemmas assignments, including the observed assignment.
    lemma_differences = (scores["score_b"] - scores["score_a"]).to_numpy()
    permutation_differences = (
        np.mean(lemma_differences * np.asarray(signs))
        for signs in product([-1, 1], repeat=len(lemma_differences))
    )
    total_permutations = 2 ** len(lemma_differences)
    extreme_count = np.sum(
        [
            abs(permuted_difference) >= abs(observed_difference)
            for permuted_difference in permutation_differences
        ]
    )
    p_value = extreme_count / total_permutations

    return {
        "model_a_mean_macro_f1": scores["score_a"].mean(),
        "model_b_mean_macro_f1": scores["score_b"].mean(),
        "difference_b_minus_a": observed_difference,
        "p_value_two_sided": p_value,
        "n_lemmas": len(scores),
        "n_permutations": total_permutations,
    }
