# this goes from the raw csv (flattened from the json) and outputs the answers 

import pandas as pd 

from src.cv import *
from src.textFeatures import add_definition_similarity

# test and train sets, kvinna held out to maintain a clean Rq2 
df = pd.read_csv("data/preprocessed_df.csv")

df = add_definition_similarity(df)
print("cosine similarity added as definition similarity")

trainDF, testDF = trainTestSplit(df, "kvinna")
print("train and test sets saved")