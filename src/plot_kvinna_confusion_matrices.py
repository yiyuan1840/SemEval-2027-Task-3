"""Plot paired text and temporal confusion matrices for held-out kvinna."""

from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score


input_path = Path("results/models/kvinna_test_predictions.csv")
output_dir = Path("results/models/kvinna_confusion_matrices")
output_dir.mkdir(parents=True, exist_ok=True)

predictions = pd.read_csv(input_path)
class_labels = [0, 1]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
})


def add_confusion_matrix(ax, labels, predicted, title, color_max):
    """Draw one labeled confusion matrix on an axis.

    Inputs:
        ax: Matplotlib axis to draw on.
        labels: True class labels for the examples.
        predicted: Predicted class labels for the same examples.
        title: Axis title, including the model's macro-F1.
        color_max: Shared upper bound for the color scale in this figure.

    Output:
        Draws the confusion matrix on ax; returns nothing.
    """
    matrix = confusion_matrix(labels, predicted, labels=class_labels)
    image = ax.imshow(
        matrix,
        interpolation="nearest",
        cmap="Blues",
        vmin=0,
        vmax=color_max,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(class_labels)), class_labels)
    ax.set_yticks(range(len(class_labels)), class_labels)

    threshold = color_max / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            ax.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )

    return image


for model_name, model_rows in predictions.groupby("model", sort=False):
    true_labels = model_rows["label"].to_numpy()
    text_predictions = model_rows["text_prediction"].to_numpy()
    temporal_predictions = model_rows["temporal_prediction"].to_numpy()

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

    text_matrix = confusion_matrix(
        true_labels, text_predictions, labels=class_labels
    )
    temporal_matrix = confusion_matrix(
        true_labels, temporal_predictions, labels=class_labels
    )
    color_max = max(text_matrix.max(), temporal_matrix.max(), 1)

    # 6.9 inches is approximately the ACL two-column text width.
    figure, axes = plt.subplots(1, 2, figsize=(6.9, 2.65))
    figure.suptitle(model_name, fontsize=9)

    image = add_confusion_matrix(
        axes[0],
        true_labels,
        text_predictions,
        f"Text-only\nMacro-F1 = {text_macro_f1:.4f}",
        color_max,
    )
    add_confusion_matrix(
        axes[1],
        true_labels,
        temporal_predictions,
        f"Temporal\nMacro-F1 = {temporal_macro_f1:.4f}",
        color_max,
    )

    # Reserve a dedicated strip on the right for the shared color scale.
    figure.subplots_adjust(
        left=0.10,
        right=0.84,
        bottom=0.17,
        top=0.78,
        wspace=0.38,
    )
    colorbar_axis = figure.add_axes([0.88, 0.24, 0.025, 0.50])
    figure.colorbar(
        image,
        cax=colorbar_axis,
        label="Number of examples",
    )

    filename = re.sub(r"[^a-zA-Z0-9]+", "_", model_name).strip("_").lower()
    figure.savefig(
        output_dir / f"{filename}.pdf",
        bbox_inches="tight",
    )
    figure.savefig(
        output_dir / f"{filename}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

print(f"Saved confusion matrices to {output_dir}")
