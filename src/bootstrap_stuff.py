"""Lemma-level bootstrap confidence intervals for paired model macro-F1."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def paired_lemma_bootstrap(
    df: pd.DataFrame,
    folds: list,
    predict_text,
    predict_temporal,
    n_bootstrap: int = 10_000,
    random_state: int = 67,
) -> dict:
    """Estimate a paired bootstrap interval for temporal minus text macro-F1.

    Inputs:
        df: DataFrame containing `word` and `label`, plus the feature columns
            required by both predictors.
        folds: Shared train/validation index pairs, such as those from
            within_cv. Both predictors use the same folds.
        predict_text: Predictor taking (train_rows, validation_rows) and
            returning one hard prediction per validation row.
        predict_temporal: Temporal predictor with the same input and output
            format.
        n_bootstrap: Number of lemma-level bootstrap samples.
        random_state: Seed for reproducible sampling.

    Output:
        A dictionary containing each model's mean per-lemma macro-F1,
        the observed temporal-minus-text difference, the 95% percentile
        bootstrap interval, and the number of lemmas and samples.

    Each bootstrap draw samples lemmas with replacement and includes all
    out-of-fold observations for each sampled lemma. If a lemma is sampled
    more than once, its observations count more than once in that draw.
    """
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least 1.")

    # Collect paired out-of-fold predictions for the same rows.
    prediction_rows = []

    for train_indices, validation_indices in folds:
        train_rows = df.loc[train_indices]
        validation_rows = df.loc[validation_indices]

        text_predictions = list(predict_text(train_rows, validation_rows))
        temporal_predictions = list(
            predict_temporal(train_rows, validation_rows)
        )

        if len(text_predictions) != len(validation_rows):
            raise ValueError(
                "predict_text returned the wrong number of predictions."
            )
        if len(temporal_predictions) != len(validation_rows):
            raise ValueError(
                "predict_temporal returned the wrong number of predictions."
            )

        for word, label, text_prediction, temporal_prediction in zip(
            validation_rows["word"],
            validation_rows["label"],
            text_predictions,
            temporal_predictions,
        ):
            prediction_rows.append({
                "word": word,
                "label": label,
                "text_prediction": text_prediction,
                "temporal_prediction": temporal_prediction,
            })

    predictions = pd.DataFrame(prediction_rows)

    # Store both models' macro-F1 for every lemma.
    lemma_scores = {}
    for word, word_rows in predictions.groupby("word", sort=False):
        labels = word_rows["label"].tolist()
        lemma_scores[word] = (
            f1_score(
                labels,
                word_rows["text_prediction"].tolist(),
                average="macro",
                zero_division=0,
            ),
            f1_score(
                labels,
                word_rows["temporal_prediction"].tolist(),
                average="macro",
                zero_division=0,
            ),
        )

    lemmas = list(lemma_scores)
    n_lemmas = len(lemmas)
    if n_lemmas == 0:
        raise ValueError("No lemmas with out-of-fold predictions were found.")

    text_scores = np.array([lemma_scores[word][0] for word in lemmas])
    temporal_scores = np.array([lemma_scores[word][1] for word in lemmas])

    observed_text_macro_f1 = text_scores.mean()
    observed_temporal_macro_f1 = temporal_scores.mean()
    observed_delta = observed_temporal_macro_f1 - observed_text_macro_f1

    # Sample lemmas with replacement. Use each sampled lemma's paired scores.
    rng = np.random.default_rng(random_state)
    bootstrap_deltas = np.empty(n_bootstrap)

    for bootstrap_number in range(n_bootstrap):
        sampled_positions = rng.integers(0, n_lemmas, size=n_lemmas)

        sampled_text_score = text_scores[sampled_positions].mean()
        sampled_temporal_score = temporal_scores[sampled_positions].mean()

        bootstrap_deltas[bootstrap_number] = (
            sampled_temporal_score - sampled_text_score
        )

    lower_bound, upper_bound = np.percentile(
        bootstrap_deltas,
        [2.5, 97.5],
    )

    return {
        "text_mean_macro_f1": observed_text_macro_f1,
        "temporal_mean_macro_f1": observed_temporal_macro_f1,
        "observed_delta_temporal_minus_text": observed_delta,
        "bootstrap_95_ci_lower": lower_bound,
        "bootstrap_95_ci_upper": upper_bound,
        "n_lemmas": n_lemmas,
        "n_bootstrap": n_bootstrap,
    }