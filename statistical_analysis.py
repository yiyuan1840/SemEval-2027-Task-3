"""Run statistical analyses for the text and temporal model comparisons."""

from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

from src.bootstrap_stuff import paired_lemma_bootstrap
from src.cv import within_cv
from src.interpretableModels import (
    fit_similarity_era_logistic,
    fit_similarity_period_logistic,
)
from src.permutaton_test import paired_lemma_permutation_test
from src.prep_df import relevent_cols
from src.tempModels import (
    predict_temporal_similarity_lr,
    predict_temporal_tfidf_lr,
    predict_temporal_similarity_svm,
    predict_temporal_tfidf_svm,
    predict_temporal_tfidf_nb,
)
from src.textFeatures import add_definition_similarity
from src.textModels import (
    predict_similarity_lr,
    predict_tfidf_similarity_lr,
    predict_similarity_svm,
    predict_tfidf_similarity_svm,
    predict_tfidf_similarity_nb,
)


# Save analysis tables and model summaries here.
output_dir = Path("results/statistical_analysis")
output_dir.mkdir(parents=True, exist_ok=True)

# Prepare the same data and held-out lemma as the model pipeline.
raw_df = pd.read_csv("data/interim/sv_master.csv")
analysis_df = relevent_cols(raw_df)

# relevent_cols does not include era, so retain it for the era coefficient model.
analysis_df["era"] = raw_df["era"].to_numpy()
analysis_df = add_definition_similarity(analysis_df)

train_rows = (
    analysis_df[analysis_df["word"] != "kvinna"]
    .reset_index(drop=True)
)

if train_rows.empty:
    raise ValueError("No training rows remain after holding out 'kvinna'.")

# Use the same folds for all paired model comparisons.
folds = within_cv(k=5, df=train_rows, SEED=67)

text_models = {
    "Logistic regression — definition similarity":
        predict_similarity_lr,
    "Logistic regression — TF-IDF + definition similarity":
        predict_tfidf_similarity_lr,
    "Linear SVM — definition similarity":
        predict_similarity_svm,
    "Linear SVM — TF-IDF + definition similarity":
        predict_tfidf_similarity_svm,
    "Naive Bayes — TF-IDF + definition similarity":
        predict_tfidf_similarity_nb,
}

temporal_models = {
    "Logistic regression — definition similarity + year + period":
        predict_temporal_similarity_lr,
    "Logistic regression — TF-IDF + definition similarity + year + period":
        predict_temporal_tfidf_lr,
    "Linear SVM — definition similarity + year + period":
        predict_temporal_similarity_svm,
    "Linear SVM — TF-IDF + definition similarity + year + period":
        predict_temporal_tfidf_svm,
    "Naive Bayes — TF-IDF + definition similarity + year + period":
        predict_temporal_tfidf_nb,
}

# Pair each text-only model with its matching temporal version.
model_pairs = [
    (
        "Logistic regression — definition similarity",
        "Logistic regression — definition similarity + year + period",
    ),
    (
        "Logistic regression — TF-IDF + definition similarity",
        "Logistic regression — TF-IDF + definition similarity + year + period",
    ),
    (
        "Linear SVM — definition similarity",
        "Linear SVM — definition similarity + year + period",
    ),
    (
        "Linear SVM — TF-IDF + definition similarity",
        "Linear SVM — TF-IDF + definition similarity + year + period",
    ),
    (
        "Naive Bayes — TF-IDF + definition similarity",
        "Naive Bayes — TF-IDF + definition similarity + year + period",
    ),
]

permutation_rows = []
bootstrap_rows = []

for text_name, temporal_name in model_pairs:
    print(f"Testing: {text_name} vs. {temporal_name}")

    # Exact two-sided test that swaps paired predictions at the lemma level.
    permutation_result = paired_lemma_permutation_test(
        df=train_rows,
        folds=folds,
        predict_a=text_models[text_name],
        predict_b=temporal_models[temporal_name],
    )
    permutation_result["text_model"] = text_name
    permutation_result["temporal_model"] = temporal_name
    permutation_rows.append(permutation_result)

    # Paired bootstrap interval by resampling lemmas with replacement.
    bootstrap_result = paired_lemma_bootstrap(
        df=train_rows,
        folds=folds,
        predict_text=text_models[text_name],
        predict_temporal=temporal_models[temporal_name],
        n_bootstrap=10_000,
        random_state=67,
    )
    bootstrap_result["text_model"] = text_name
    bootstrap_result["temporal_model"] = temporal_name
    bootstrap_rows.append(bootstrap_result)

permutation_results = pd.DataFrame(permutation_rows)
bootstrap_results = pd.DataFrame(bootstrap_rows)

# Correct the five permutation-test p-values for multiple comparisons.
reject, p_values_holm, _, _ = multipletests(
    permutation_results["p_value_two_sided"].to_numpy(),
    alpha=0.05,
    method="holm",
)
permutation_results["p_value_holm"] = p_values_holm
permutation_results["significant_holm_0_05"] = reject

permutation_results.to_csv(
    output_dir / "permutation_results_holm.csv",
    index=False,
)
bootstrap_results.to_csv(
    output_dir / "bootstrap_results.csv",
    index=False,
)

# Fit coefficient models on the non-held-out lemmas.
# Their summaries include lemma-clustered standard errors and p-values.
period_model = fit_similarity_period_logistic(train_rows)
era_model = fit_similarity_era_logistic(train_rows)

with open(output_dir / "period_model_summary.txt", "w") as output_file:
    output_file.write(period_model.summary().as_text())

with open(output_dir / "era_model_summary.txt", "w") as output_file:
    output_file.write(era_model.summary().as_text())

# Also save model coefficients, standard errors, p-values, and confidence intervals
# in a single table for easier inspection.
coefficient_rows = []

for model_name, fitted_model in [
    ("similarity + period", period_model),
    ("similarity + era", era_model),
]:
    confidence_intervals = fitted_model.conf_int()

    for term in fitted_model.params.index:
        coefficient_rows.append({
            "model": model_name,
            "term": term,
            "coefficient": fitted_model.params[term],
            "standard_error": fitted_model.bse[term],
            "p_value": fitted_model.pvalues[term],
            "ci_95_lower": confidence_intervals.loc[term, 0],
            "ci_95_upper": confidence_intervals.loc[term, 1],
        })

coefficient_results = pd.DataFrame(coefficient_rows)
coefficient_results.to_csv(
    output_dir / "coefficient_results.csv",
    index=False,
)

print("\nHolm-adjusted exact permutation results:")
print(permutation_results.to_string(index=False))

print("\nPaired lemma bootstrap intervals:")
print(bootstrap_results.to_string(index=False))

print(f"\nSaved statistical results to {output_dir}")