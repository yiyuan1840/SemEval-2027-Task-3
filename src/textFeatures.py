import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Multilingual sentence model with Swedish support.
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def add_definition_similarity(df: pd.DataFrame) -> pd.DataFrame:
    model = SentenceTransformer(MODEL_NAME)

    sentence_embeddings = model.encode(
        df["text"].fillna("").tolist(),
        convert_to_tensor=True,
        show_progress_bar=True
    )
    definition_embeddings = model.encode(
        df["definition"].fillna("").tolist(),
        convert_to_tensor=True,
        show_progress_bar=True
    )

    # Cosine similarity for each sentence and its paired definition.
    sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
    definition_embeddings = torch.nn.functional.normalize(definition_embeddings, p=2, dim=1)
    similarities = (sentence_embeddings * definition_embeddings).sum(dim=1)

    result = df.copy()
    result["definition_similarity"] = similarities.cpu().numpy()
    return result