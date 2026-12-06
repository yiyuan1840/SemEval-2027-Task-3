import pandas as pd
from sklearn.svm import SVC


def predict_similarity_svm(
    train_rows: pd.DataFrame,
    validation_rows: pd.DataFrame
) -> list:
    """Predict sense labels from sentence-definition similarity.
    """
    feature_column = ["definition_similarity"]

    classifier = SVC(
        kernel="linear",
        class_weight="balanced"
    )

    classifier.fit(
        train_rows[feature_column],
        train_rows["label"]
    )

    predictions = classifier.predict(
        validation_rows[feature_column]
    )

    return predictions.tolist()