from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
import pandas as pd

SEED = 67

def trainTestSplit(df: pd.DataFrame, word: str):

    testDF = df[df["word"] == word].reset_index(drop=True)
    trainDF = df[df["word"] != word].reset_index(drop=True)

    testDF.to_csv("data/test.csv", index=False)
    trainDF.to_csv("data/train.csv", index=False)

    return trainDF, testDF

def evaluate_within_cv(df: pd.DataFrame, folds: list, predict_fn) -> list:
    """Evaluate a prediction function on within-word cross-validation folds.
    """
    results = []
    fold_number_by_word = {}

    for train_indices, validation_indices in folds:
        train_rows = df.loc[train_indices]
        validation_rows = df.loc[validation_indices]

        word = validation_rows["word"].iloc[0]
        fold_number_by_word[word] = fold_number_by_word.get(word, 0) + 1
        fold_number = fold_number_by_word[word]

        true_labels = validation_rows["label"].tolist()
        predicted_labels = list(predict_fn(train_rows, validation_rows))

        if len(predicted_labels) != len(true_labels):
            raise ValueError(
                f"{word}, fold {fold_number}: expected "
                f"{len(true_labels)} predictions, got {len(predicted_labels)}"
            )

        score = f1_score(
            true_labels,
            predicted_labels,
            average="macro",
            zero_division=0
        )

        results.append({
            "word": word,
            "fold": fold_number,
            "macro_f1": score
        })

    # Add one mean score for each word.
    for word in df["word"].unique():
        word_scores = [
            result["macro_f1"]
            for result in results
            if result["word"] == word
        ]

        if word_scores:
            results.append({
                "word": word,
                "fold": "mean",
                "macro_f1": sum(word_scores) / len(word_scores)
            })

    return results

def within_cv(k: int, df: pd.DataFrame, SEED: int = 67) -> list :
    """ returns stratified train/val index pairs for each word"""

    folds = []
    for word in df["word"].unique():
        word_indices = df.index[df["word"] == word].to_numpy()
        word_rows = df.loc[word_indices]

        splitter = StratifiedKFold(n_splits = k, shuffle = True, random_state = SEED)

        for train_positions, validation_positions in splitter.split(
            word_rows, word_rows["label"]
        ):
            train_indices =  word_indices[train_positions].tolist()
            validation_indices = word_indices[validation_positions].tolist()
            folds.append((train_indices, validation_indices))

    return folds 