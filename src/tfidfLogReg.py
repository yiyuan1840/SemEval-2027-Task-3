from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pandas as pd


def predict_tfidf_lr(train_rows: pd.DataFrame, validation_rows: pd.DataFrame, SEED = 67) -> list:
    """Predict sense labels from sentence character n-gram TF-IDF features."""

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=True
    )

    train_features = vectorizer.fit_transform(train_rows["text"])
    validation_features = vectorizer.transform(validation_rows["text"])

    classifier = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=SEED
    )
    classifier.fit(train_features, train_rows["label"])

    return classifier.predict(validation_features).tolist()