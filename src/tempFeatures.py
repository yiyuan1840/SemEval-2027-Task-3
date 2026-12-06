import pandas as pd

def add_period_features(df: pd.DataFrame) -> pd.DataFrame:

    period_columns = pd.get_dummies(
        df["period_label"],
        prefix="period",
        dtype=int
    )

    return pd.concat([df.copy(), period_columns], axis=1)


def scale_year_within_fold(
    train_rows: pd.DataFrame,
    validation_rows: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Center and scale year using training-fold statistics.

    Inputs:
        train_rows: Training fold with a numeric "year" column.
        validation_rows: Validation fold with a numeric "year" column.

    Output:
        (scaled_train_rows, scaled_validation_rows), each with a
        "year_scaled" column. Validation years use the training mean
        and standard deviation.
    """
    mean_year = train_rows["year"].mean()
    std_year = train_rows["year"].std()

    # Avoid division by zero if all training rows have the same year.
    if std_year == 0:
        std_year = 1

    scaled_train = train_rows.copy()
    scaled_validation = validation_rows.copy()

    scaled_train["year_scaled"] = (scaled_train["year"] - mean_year) / std_year
    scaled_validation["year_scaled"] = (
        scaled_validation["year"] - mean_year
    ) / std_year

    return scaled_train, scaled_validation

import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.svm import LinearSVC


def make_temporal_predictor(classifier):
    """Create a predictor that fits text and time features within each fold."""

    def predict(train_rows, validation_rows):
        features = ColumnTransformer(
            transformers=[
                (
                    "char_tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        lowercase=True,
                    ),
                    "text",
                ),
                (
                    "numeric",
                    MinMaxScaler(),
                    ["definition_similarity", "year"],
                ),
                (
                    "period",
                    OneHotEncoder(handle_unknown="ignore"),
                    ["period_label"],
                ),
            ],
            sparse_threshold=1.0,
        )

        model = Pipeline([
            ("features", features),
            ("classifier", clone(classifier)),
        ])

        model.fit(train_rows, train_rows["label"])
        return model.predict(validation_rows).tolist()

    return predict


temporal_models = {
    "Logistic regression": make_temporal_predictor(
        LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=67,
        )
    ),
    "Linear SVM": make_temporal_predictor(
        LinearSVC(
            class_weight="balanced",
            random_state=67,
        )
    ),
    "Naive Bayes": make_temporal_predictor(
        MultinomialNB(
            class_prior=[0.5, 0.5],
        )
    ),
}