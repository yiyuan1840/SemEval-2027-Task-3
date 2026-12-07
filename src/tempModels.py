"""Fold-safe classifiers for temporal cross-validation."""

import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.svm import LinearSVC


def make_temporal_predictor(classifier, use_tfidf=True):
    """Make a predictor that fits text and time features inside each fold.

    Inputs:
        classifier: An unfitted scikit-learn classifier.
        use_tfidf: If True, include character n-gram TF-IDF from `text`.
                   If False, use definition similarity and temporal features only.

    Output:
        A function taking (train_rows, validation_rows) and returning one
        hard prediction per validation row. Both dataframes need `label`,
        `text`, `definition_similarity`, `year`, and `period_label` columns;
        `label` is only needed in train_rows.
    """
    def predict(train_rows: pd.DataFrame,
                validation_rows: pd.DataFrame) -> list:
        transformers = [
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
        ]
        if use_tfidf:
            transformers.insert(
                0,
                (
                    "char_tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        lowercase=True,
                    ),
                    "text",
                ),
            )

        features = ColumnTransformer(
            transformers=transformers,
            sparse_threshold=1.0,
        )

        model = Pipeline([
            ("features", features),
            ("classifier", clone(classifier)),
        ])
        model.fit(train_rows, train_rows["label"])
        return model.predict(validation_rows).tolist()

    return predict


# Each function has the same (train_rows, validation_rows) interface and
# returns one hard prediction for each validation row.
predict_temporal_similarity_lr = make_temporal_predictor(
    LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=67,
    ),
    use_tfidf=False,
)

predict_temporal_tfidf_lr = make_temporal_predictor(
    LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=67,
    ),
    use_tfidf=True,
)

predict_temporal_similarity_svm = make_temporal_predictor(
    LinearSVC(
        class_weight="balanced",
        random_state=67,
    ),
    use_tfidf=False,
)

predict_temporal_tfidf_svm = make_temporal_predictor(
    LinearSVC(
        class_weight="balanced",
        random_state=67,
    ),
    use_tfidf=True,
)

predict_temporal_tfidf_nb = make_temporal_predictor(
    MultinomialNB(
        class_prior=[0.5, 0.5],
    ),
    use_tfidf=True,
)
