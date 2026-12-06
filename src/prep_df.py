import pandas as pd 

df = pd.read_csv("data/interim/sv_master.csv")

preprocessed_df = df[
    [
        "word",
        "sentence_id",
        "text",
        "definition",
        "year",
        "period_label",
        "period_index",
        "label",
    ]
].copy()

preprocessed_df.head()

preprocessed_df.to_csv("data/preprocessed_df.csv")