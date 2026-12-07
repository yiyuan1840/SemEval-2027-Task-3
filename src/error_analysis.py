"""Summarize lemma and era patterns in saved model predictions.

Run from the repository root with:
    python3 src/error_analysis.py

Inputs:
    results/models/cv_scores_by_fold_and_lemma.csv: saved cross-validation scores.
    results/models/kvinna_test_predictions.csv: held-out predictions for kvinna.
    data/interim/sv_master.csv: sentence text and time metadata.

Outputs:
    results/models/error_analysis/lemma_macro_f1_deltas.pdf: paired lemma plot.
    results/models/error_analysis/kvinna_error_rate_by_era.pdf: error rate plot.
    results/models/error_analysis/era_summary.csv: scores grouped by era.
    results/models/error_analysis/period_summary.csv: scores grouped by period.
    results/models/error_analysis/paired_error_counts.csv: paired outcomes.
    results/models/error_analysis/disagreement_examples.csv: qualitative examples.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


RESULTS_DIR = Path("results/models")
OUTPUT_DIR = RESULTS_DIR / "error_analysis"
MODEL_PAIRS = [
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


def grouped_error_summary(rows, group_column):
    """Compute counts, macro-F1, and error rates for each model and group.

    Inputs:
        rows: Joined held-out prediction rows with true labels, predictions,
            correctness columns, and metadata.
        group_column: Metadata column to group by, such as "era" or "period_label".

    Output:
        A DataFrame with one row per model and group value.
    """
    summary_rows = []
    for (model, group_value), group in rows.groupby(
        ["model", group_column], sort=True
    ):
        summary_rows.append({
            "model": model,
            group_column: group_value,
            "n_examples": len(group),
            "text_macro_f1": f1_score(
                group["label"], group["text_prediction"],
                average="macro", zero_division=0,
            ),
            "temporal_macro_f1": f1_score(
                group["label"], group["temporal_prediction"],
                average="macro", zero_division=0,
            ),
            "text_error_rate": 1 - group["text_correct"].mean(),
            "temporal_error_rate": 1 - group["temporal_correct"].mean(),
        })
    return pd.DataFrame(summary_rows)


def plot_lemma_deltas(cv_scores, output_path):
    """Save text-versus-temporal macro-F1 changes by lemma in black and white.

    Inputs:
        cv_scores: DataFrame of saved fold-level and mean CV macro-F1 scores.
        output_path: PDF path for the figure.

    Output:
        Writes a black-and-white horizontal bar chart to output_path.
    """
    figure, axes = plt.subplots(
        nrows=len(MODEL_PAIRS), ncols=1,
        figsize=(6.9, 2.1 * len(MODEL_PAIRS)), sharex=True,
    )
    axes = np.atleast_1d(axes)
    for ax, (text_name, temporal_name) in zip(axes, MODEL_PAIRS):
        text_rows = cv_scores[
            (cv_scores["model"] == text_name)
            & (cv_scores["fold"] == "mean")
            & (cv_scores["word"] != "ALL")
        ][["word", "macro_f1"]].rename(
            columns={"macro_f1": "text_macro_f1"}
        )
        temporal_rows = cv_scores[
            (cv_scores["model"] == temporal_name)
            & (cv_scores["fold"] == "mean")
            & (cv_scores["word"] != "ALL")
        ][["word", "macro_f1"]].rename(
            columns={"macro_f1": "temporal_macro_f1"}
        )
        paired = text_rows.merge(
            temporal_rows, on="word", validate="one_to_one"
        )
        paired["delta"] = paired["temporal_macro_f1"] - paired["text_macro_f1"]
        paired = paired.sort_values("delta")
        positive = paired["delta"] >= 0
        ax.barh(
            paired.loc[~positive, "word"], paired.loc[~positive, "delta"],
            color="white", edgecolor="black", linewidth=0.7, hatch="\\\\",
            label="Decrease",
        )
        ax.barh(
            paired.loc[positive, "word"], paired.loc[positive, "delta"],
            color="0.65", edgecolor="black", linewidth=0.7, hatch="///",
            label="Increase",
        )
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(text_name, loc="left", fontsize=8)
        ax.set_ylabel("Lemma")
        ax.grid(axis="x", color="0.85", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[-1].set_xlabel("Temporal minus text macro-F1")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right", ncol=2)
    figure.tight_layout(pad=0.5)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def plot_error_rates_by_era(era_summary, output_path):
    """Save held-out error rates by era as a black-and-white grouped bar plot.

    Inputs:
        era_summary: DataFrame with model, era, and both error-rate columns.
        output_path: PDF path for the figure.

    Output:
        Writes a grouped bar chart to output_path.
    """
    plot_data = era_summary.sort_values("era").copy()
    model_names = plot_data["model"].drop_duplicates().tolist()
    era_names = plot_data["era"].drop_duplicates().tolist()
    x = np.arange(len(era_names))
    bar_width = 0.36
    figure, ax = plt.subplots(figsize=(3.35, 2.35))

    for model_index, (model_name, error_column) in enumerate([
        (model_names[0], "text_error_rate"),
        (model_names[1], "temporal_error_rate"),
    ]):
        model_rows = plot_data[plot_data["model"] == model_name]
        model_rows = model_rows.set_index("era").reindex(era_names)
        positions = x + (model_index - 0.5) * bar_width
        ax.bar(
            positions, model_rows[error_column], width=bar_width,
            color="white" if model_index == 0 else "0.65",
            edgecolor="black", linewidth=0.8,
            hatch="///" if model_index == 0 else None,
            label=model_name,
        )

    ax.set_ylabel("Error rate")
    ax.set_xlabel("Era")
    ax.set_xticks(x, era_names)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.grid(True, color="0.85", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    figure.tight_layout(pad=0.4)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def main():
    """Load saved data, produce figures, and write error-analysis tables.

    Inputs:
        Reads the three CSV input files described in this script's module docstring.

    Output:
        Writes PDF figures and CSV summaries under results/models/error_analysis.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cv_scores = pd.read_csv(RESULTS_DIR / "cv_scores_by_fold_and_lemma.csv")
    test_predictions = pd.read_csv(RESULTS_DIR / "kvinna_test_predictions.csv")
    raw_data = pd.read_csv("data/interim/sv_master.csv")

    plot_lemma_deltas(
        cv_scores, OUTPUT_DIR / "lemma_macro_f1_deltas.pdf"
    )

    test_metadata = raw_data.loc[
        raw_data["word"] == "kvinna",
        ["sentence_id", "text", "year", "period_label", "era", "label"],
    ].copy()
    kvinna_errors = test_predictions.merge(
        test_metadata,
        on=["sentence_id", "label"],
        how="left",
        validate="many_to_one",
    )
    if kvinna_errors[["text", "era", "period_label"]].isna().any().any():
        raise ValueError("Some predictions could not be joined to test metadata.")
    kvinna_errors["text_correct"] = (
        kvinna_errors["text_prediction"] == kvinna_errors["label"]
    )
    kvinna_errors["temporal_correct"] = (
        kvinna_errors["temporal_prediction"] == kvinna_errors["label"]
    )

    era_summary = grouped_error_summary(kvinna_errors, "era")
    period_summary = grouped_error_summary(kvinna_errors, "period_label")
    era_summary.to_csv(OUTPUT_DIR / "era_summary.csv", index=False)
    period_summary.to_csv(OUTPUT_DIR / "period_summary.csv", index=False)
    plot_error_rates_by_era(
        era_summary, OUTPUT_DIR / "kvinna_error_rate_by_era.pdf"
    )

    kvinna_errors["paired_outcome"] = np.select(
        [
            kvinna_errors["text_correct"] & kvinna_errors["temporal_correct"],
            kvinna_errors["text_correct"] & ~kvinna_errors["temporal_correct"],
            ~kvinna_errors["text_correct"] & kvinna_errors["temporal_correct"],
        ],
        ["both correct", "temporal introduced error", "temporal fixed error"],
        default="both wrong",
    )
    paired_counts = (
        kvinna_errors.groupby(["model", "era", "paired_outcome"])
        .size()
        .unstack(fill_value=0)
    )
    paired_counts.to_csv(OUTPUT_DIR / "paired_error_counts.csv")

    inspection_model = "Logistic regression — TF-IDF + definition similarity"
    disagreements = kvinna_errors[
        (kvinna_errors["model"] == inspection_model)
        & kvinna_errors["paired_outcome"].isin([
            "temporal fixed error", "temporal introduced error",
        ])
    ].sort_values(["era", "period_label", "paired_outcome"])
    disagreements[[
        "era", "period_label", "year", "label",
        "text_prediction", "temporal_prediction", "paired_outcome", "text",
    ]].to_csv(OUTPUT_DIR / "disagreement_examples.csv", index=False)

    print(f"Wrote error analysis outputs to {OUTPUT_DIR}")
    print("Era summary:")
    print(era_summary.to_string(index=False))
    print("Period summary:")
    print(period_summary.to_string(index=False))
    print("Paired error counts:")
    print(paired_counts.to_string())
    print("Disagreement examples:")
    print(disagreements[[
        "era", "period_label", "year", "label", "text_prediction",
        "temporal_prediction", "paired_outcome", "text",
    ]].head(30).to_string(index=False, max_colwidth=180))


if __name__ == "__main__":
    main()
