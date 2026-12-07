"""Create a plot of paired bootstrap macro-F1 differences."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


input_path = Path("results/statistical_analysis/bootstrap_results.csv")
output_dir = Path("results/statistical_analysis")
output_dir.mkdir(parents=True, exist_ok=True)

results = pd.read_csv(input_path)

# Put the classifier and feature condition on separate lines.
display_names = {
    "Logistic regression — definition similarity":
        "Logistic regression\nDefinition similarity",
    "Logistic regression — TF-IDF + definition similarity":
        "Logistic regression\nChar. TF-IDF + definition similarity",
    "Linear SVM — definition similarity":
        "Linear SVM\nDefinition similarity",
    "Linear SVM — TF-IDF + definition similarity":
        "Linear SVM\nChar. TF-IDF + definition similarity",
    "Naive Bayes — TF-IDF + definition similarity":
        "Naive Bayes\nChar. TF-IDF + definition similarity",
}

results["display_name"] = results["text_model"].map(display_names)

if results["display_name"].isna().any():
    missing = results.loc[results["display_name"].isna(), "text_model"].tolist()
    raise ValueError(f"Add display labels for these models: {missing}")

# Retain a fixed, readable model order in the figure.
model_order = list(display_names.values())
results["display_name"] = pd.Categorical(
    results["display_name"],
    categories=model_order,
    ordered=True,
)
results = results.sort_values("display_name").reset_index(drop=True)

deltas = results["observed_delta_temporal_minus_text"].to_numpy()
lower = results["bootstrap_95_ci_lower"].to_numpy()
upper = results["bootstrap_95_ci_upper"].to_numpy()
y_positions = np.arange(len(results))

# ACL two-column figure width, with enough height for five labels.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})

fig, ax = plt.subplots(figsize=(7.0, 3.8))

for y, delta, ci_lower, ci_upper in zip(
    y_positions, deltas, lower, upper
):
    ax.errorbar(
        x=delta,
        y=y,
        xerr=[[delta - ci_lower], [ci_upper - delta]],
        fmt="o",
        color="black",
        ecolor="black",
        markersize=4,
        capsize=3,
        linewidth=1,
        zorder=3,
    )

ax.axvline(0, color="gray", linestyle="--", linewidth=1, zorder=1)
ax.set_yticks(y_positions)
ax.set_yticklabels(results["display_name"])
ax.invert_yaxis()
ax.set_xlabel(r"$\delta$ macro-F1 (temporal $-$ text-only)")
ax.set_title("Paired lemma-level bootstrap, 95% confidence intervals")
ax.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.6)
ax.set_axisbelow(True)

fig.tight_layout()

pdf_path = output_dir / "bootstrap_delta_f1.pdf"
png_path = output_dir / "bootstrap_delta_f1.png"

fig.savefig(pdf_path, bbox_inches="tight")
fig.savefig(png_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Saved {pdf_path}")
print(f"Saved {png_path}")
