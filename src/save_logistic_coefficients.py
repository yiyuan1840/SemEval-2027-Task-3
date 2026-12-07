"""Fit the sentence similarity and era logistic model and save its coefficients.

Input:
    data/train.csv, with label, definition_similarity, era, and word
    columns. Each row is one labeled training example.

Output:
    results/statistical_analysis/logistic_regression_coefficients.csv, with
    one row per model term and its coefficient, odds ratio, uncertainty, and
    p-value.

Run from the project folder with:
    python src/save_logistic_coefficients.py
"""

from pathlib import Path

import pandas as pd

from interpretableModels import fit_similarity_era_logistic
from interpretableModels import logistic_coefficient_table


PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "data" / "train.csv"
OUTPUT_FILE = (
    PROJECT_DIR
    / "results"
    / "statistical_analysis"
    / "logistic_regression_coefficients.csv"
)


def main():
    """Fit the model, save its coefficient table, and print the output path."""
    train_rows = pd.read_csv(INPUT_FILE)
    fitted_model = fit_similarity_era_logistic(train_rows)
    coefficient_table = logistic_coefficient_table(fitted_model)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    coefficient_table.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved logistic regression coefficients to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
