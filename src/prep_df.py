import pandas as pd 

def relevent_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    preprocessed_df = df[
        [
            "word",
            "sentence_id",
            "text",
            "definition",
            "year",
            "period_label",
            "period_index",
            "era",
            "label",
        ]
    ].copy()

    return preprocessed_df


def trainTestSplit(df: pd.DataFrame, word: str):

    testDF = df[df["word"] == word].reset_index(drop=True)
    trainDF = df[df["word"] != word].reset_index(drop=True)

    testDF.to_csv("data/test.csv", index=False)
    trainDF.to_csv("data/train.csv", index=False)

    return trainDF, testDF