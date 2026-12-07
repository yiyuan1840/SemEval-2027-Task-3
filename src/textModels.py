"""Fold-safe text classifiers for within-word cross-validation."""

import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC


def make_text_predictor(classifier, use_tfidf=False):
    """Make a predictor that fits preprocessing and model inside each fold.

    Inputs:
        classifier: An unfitted scikit-learn classifier.
        use_tfidf: If True, use character TF-IDF plus definition similarity.
                   If False, use definition similarity alone.

    Output:
        A function taking (train_rows, validation_rows) and returning one
        hard prediction (0 or 1) per validation row.
    """
    def predict(train_rows: pd.DataFrame,
                validation_rows: pd.DataFrame) -> list:
        if use_tfidf:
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
                        "definition_similarity",
                        MinMaxScaler(),
                        ["definition_similarity"],
                    ),
                ],
                sparse_threshold=1.0,
            )
        else:
            features = ColumnTransformer(
                transformers=[
                    (
                        "definition_similarity",
                        MinMaxScaler(),
                        ["definition_similarity"],
                    ),
                ],
                remainder="drop",
            )

        model = Pipeline([
            ("features", features),
            ("classifier", clone(classifier)),
        ])
        model.fit(train_rows, train_rows["label"])
        return model.predict(validation_rows).tolist()

    return predict


# These four functions use the same two feature conditions and differ only
# by classifier or whether character n-gram TF-IDF is included.
predict_similarity_lr = make_text_predictor(
    LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=67,
    )
)

predict_tfidf_similarity_lr = make_text_predictor(
    LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=67,
    ),
    use_tfidf=True,
)

predict_similarity_svm = make_text_predictor(
    LinearSVC(
        class_weight="balanced",
        random_state=67,
    )
)

predict_tfidf_similarity_svm = make_text_predictor(
    LinearSVC(
        class_weight="balanced",
        random_state=67,
    ),
    use_tfidf=True,
)

predict_tfidf_similarity_nb = make_text_predictor(
    MultinomialNB(
        class_prior=[0.5, 0.5],
    ),
    use_tfidf=True,
)
