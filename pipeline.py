"""Run model comparisons and save CV and held-out test results."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.cv import evaluate_within_cv, within_cv, compare_model_macro_f1
from src.prep_df import relevent_cols
from src.textFeatures import add_definition_similarity
from src.textModels import (
    predict_similarity_lr,
    predict_tfidf_similarity_lr,
    predict_similarity_svm,
    predict_tfidf_similarity_svm,
    predict_tfidf_similarity_nb,
)
from src.tempModels import (
    predict_temporal_similarity_lr,
    predict_temporal_tfidf_lr,
    predict_temporal_similarity_svm,
    predict_temporal_tfidf_svm,
    predict_temporal_tfidf_nb,
)


# Inputs:
#   Raw dataset: data/interim/sv_master.csv
#   Target lemma reserved for final testing: "kvinna"
#
# Outputs:
#   CV scores, paired model summary, test scores, and test predictions
#   in results/models/.
output_dir = Path("results/models")
output_dir.mkdir(parents=True, exist_ok=True)

# Load and prepare the dataset. Definition similarity is computed per row;
# model-specific vectorizers and scalers are fitted within each CV fold.
raw_df = pd.read_csv("data/interim/sv_master.csv")
model_df = relevent_cols(raw_df)
model_df = add_definition_similarity(model_df)

train_rows = (
    model_df[model_df["word"] != "kvinna"]
    .reset_index(drop=True)
)
test_rows = (
    model_df[model_df["word"] == "kvinna"]
    .reset_index(drop=True)
)

if train_rows.empty or test_rows.empty:
    raise ValueError("The train or kvinna test split is empty.")

# Save the prepared training features for the interpretable logistic model.
# This includes `era` from relevent_cols and `definition_similarity` from
# add_definition_similarity.
train_rows.to_csv("data/train.csv", index=False)

print(f"Training examples: {len(train_rows)}")
print(f"kvinna test examples: {len(test_rows)}")

# Text-only model predictors.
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

# Matching predictors that add year and period.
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

# Use the same five within-word CV folds for every model.
folds = within_cv(k=5, df=train_rows, SEED=67)

# Evaluate each model on the same folds and save all fold and lemma scores.
text_cv_results = {}
temporal_cv_results = {}
all_cv_rows = []

for model_name, predict_fn in text_models.items():
    scores = pd.DataFrame(
        evaluate_within_cv(
            df=train_rows,
            folds=folds,
            predict_fn=predict_fn,
        )
    )
    text_cv_results[model_name] = scores
    scores["model"] = model_name
    scores["model_type"] = "text"
    all_cv_rows.append(scores)

for model_name, predict_fn in temporal_models.items():
    scores = pd.DataFrame(
        evaluate_within_cv(
            df=train_rows,
            folds=folds,
            predict_fn=predict_fn,
        )
    )
    temporal_cv_results[model_name] = scores
    scores["model"] = model_name
    scores["model_type"] = "temporal"
    all_cv_rows.append(scores)

cv_scores = pd.concat(all_cv_rows, ignore_index=True)
cv_scores.to_csv(output_dir / "cv_scores_by_fold_and_lemma.csv", index=False)

paired_cv_summary = compare_model_macro_f1(
    text_cv_results,
    temporal_cv_results,
)
paired_cv_summary.to_csv(output_dir / "cv_paired_model_summary.csv", index=False)

print("\nPaired CV summary:")
print(paired_cv_summary.to_string(index=False))

# Evaluate matched text and temporal predictors on the same held-out examples.
model_pairs = [
    (
        "Logistic regression — definition similarity",
        predict_similarity_lr,
        predict_temporal_similarity_lr,
    ),
    (
        "Logistic regression — TF-IDF + definition similarity",
        predict_tfidf_similarity_lr,
        predict_temporal_tfidf_lr,
    ),
    (
        "Linear SVM — definition similarity",
        predict_similarity_svm,
        predict_temporal_similarity_svm,
    ),
    (
        "Linear SVM — TF-IDF + definition similarity",
        predict_tfidf_similarity_svm,
        predict_temporal_tfidf_svm,
    ),
    (
        "Naive Bayes — TF-IDF + definition similarity",
        predict_tfidf_similarity_nb,
        predict_temporal_tfidf_nb,
    ),
]

true_labels = test_rows["label"].tolist()
test_score_rows = []
test_prediction_rows = []

for model_name, text_predictor, temporal_predictor in model_pairs:
    text_predictions = text_predictor(train_rows, test_rows)
    temporal_predictions = temporal_predictor(train_rows, test_rows)

    text_macro_f1 = f1_score(
        true_labels,
        text_predictions,
        average="macro",
        zero_division=0,
    )
    temporal_macro_f1 = f1_score(
        true_labels,
        temporal_predictions,
        average="macro",
        zero_division=0,
    )

    test_score_rows.append({
        "model": model_name,
        "text_macro_f1": text_macro_f1,
        "temporal_macro_f1": temporal_macro_f1,
        "temporal_minus_text_macro_f1": temporal_macro_f1 - text_macro_f1,
        "text_accuracy": accuracy_score(true_labels, text_predictions),
        "temporal_accuracy": accuracy_score(true_labels, temporal_predictions),
    })

    for row_number, (_, row) in enumerate(test_rows.iterrows()):
        test_prediction_rows.append({
            "model": model_name,
            "word": row["word"],
            "sentence_id": row["sentence_id"],
            "label": row["label"],
            "text_prediction": text_predictions[row_number],
            "temporal_prediction": temporal_predictions[row_number],
        })

kvinna_test_scores = pd.DataFrame(test_score_rows)
kvinna_test_predictions = pd.DataFrame(test_prediction_rows)

kvinna_test_scores.to_csv(
    output_dir / "kvinna_test_scores.csv",
    index=False,
)
kvinna_test_predictions.to_csv(
    output_dir / "kvinna_test_predictions.csv",
    index=False,
)

print("\nHeld-out kvinna scores:")
print(kvinna_test_scores.to_string(index=False))
print(f"\nSaved model results to {output_dir}")
