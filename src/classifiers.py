"""Text-only classifiers for within-word cross-validation.

Every prediction function takes the training and validation rows for one
fold and returns one hard label (0 or 1) per validation row.
"""

import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC


def _make_tfidf_features(train_rows, validation_rows):
    """Fit character TF-IDF on training text and transform both sets."""
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=True,
    )
    train_tfidf = vectorizer.fit_transform(train_rows["text"])
    validation_tfidf = vectorizer.transform(validation_rows["text"])
    return train_tfidf, validation_tfidf


def _make_combined_features(train_rows, validation_rows):
    """Combine character TF-IDF with precomputed definition similarity."""
    train_tfidf, validation_tfidf = _make_tfidf_features(
        train_rows, validation_rows
    )
    train_similarity = csr_matrix(
        train_rows[["definition_similarity"]].to_numpy()
    )
    validation_similarity = csr_matrix(
        validation_rows[["definition_similarity"]].to_numpy()
    )
    train_features = hstack([train_tfidf, train_similarity], format="csr")
    validation_features = hstack(
        [validation_tfidf, validation_similarity], format="csr"
    )
    return train_features, validation_features


def _predict_similarity(train_rows, validation_rows, classifier):
    """Fit a classifier on similarity alone and predict validation labels."""
    feature = ["definition_similarity"]
    classifier.fit(train_rows[feature], train_rows["label"])
    return classifier.predict(validation_rows[feature]).tolist()


def _predict_tfidf_and_similarity(train_rows, validation_rows, classifier):
    """Fit a classifier on TF-IDF plus definition similarity."""
    train_features, validation_features = _make_combined_features(
        train_rows, validation_rows
    )
    classifier.fit(train_features, train_rows["label"])
    return classifier.predict(validation_features).tolist()


def predict_similarity_lr(train_rows: pd.DataFrame,
                          validation_rows: pd.DataFrame) -> list:
    """Predict from definition-similarity values using balanced logistic regression.

    Inputs: fold training rows with ``definition_similarity`` and ``label``;
    validation rows with ``definition_similarity``.
    Output: hard predictions, one per validation row.
    """
    classifier = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=67
    )
    return _predict_similarity(train_rows, validation_rows, classifier)


def predict_tfidf_similarity_lr(train_rows: pd.DataFrame,
                                validation_rows: pd.DataFrame) -> list:
    """Predict from character TF-IDF plus definition similarity with logistic regression.

    Inputs: fold training rows with ``text``, ``definition_similarity``,
    and ``label``; validation rows with ``text`` and ``definition_similarity``.
    Output: hard predictions, one per validation row.
    """
    classifier = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=67
    )
    return _predict_tfidf_and_similarity(train_rows, validation_rows, classifier)


def predict_similarity_svm(train_rows: pd.DataFrame,
                           validation_rows: pd.DataFrame) -> list:
    """Predict from definition-similarity values using a balanced linear SVM.

    Inputs: fold training rows with ``definition_similarity`` and ``label``;
    validation rows with ``definition_similarity``.
    Output: hard predictions, one per validation row.
    """
    classifier = LinearSVC(class_weight="balanced", random_state=67)
    return _predict_similarity(train_rows, validation_rows, classifier)


def predict_tfidf_similarity_svm(train_rows: pd.DataFrame,
                                 validation_rows: pd.DataFrame) -> list:
    """Predict from character TF-IDF plus definition similarity with a linear SVM.

    Inputs: fold training rows with ``text``, ``definition_similarity``,
    and ``label``; validation rows with ``text`` and ``definition_similarity``.
    Output: hard predictions, one per validation row.
    """
    classifier = LinearSVC(class_weight="balanced", random_state=67)
    return _predict_tfidf_and_similarity(train_rows, validation_rows, classifier)
