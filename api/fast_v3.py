import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from fastapi import FastAPI
from sklearn.preprocessing import normalize

from diagnoskin.cloud_utils import download_blob
from diagnoskin.registry import MODELS_FOLDER, load_word2vec
from diagnoskin.texts.clustering import (clean_sentence, remove_negated_words, sentence_vector,
                                         sentence_cluster, recommend_v3)


# Separate API for V3: fast.py (V1) and fast_v2.py (V2) are not touched
app = FastAPI()
SKIN_TYPES = ["oily", "dry", "combination", "normal"]


@app.get("/")
def root():
    """Root endpoint, to check that the V3 API is running."""
    return {"greeting": "hello from V3"}


# Files of V3, downloaded from the bucket if missing
os.makedirs("processed_data", exist_ok=True)
os.makedirs(MODELS_FOLDER, exist_ok=True)
files = [
    ("processed_data/reviews_aspects.csv.gz", Path("processed_data/reviews_aspects.csv.gz")),
    ("processed_data/reviews_clusters_v2_25.csv.gz", Path("processed_data/reviews_clusters_v2_25.csv.gz")),
    ("models/kmeans_v2_25.joblib", MODELS_FOLDER / "kmeans_v2_25.joblib"),
    ("models/word2vec_v3_128.joblib", MODELS_FOLDER / "word2vec_v3_128.joblib"),
    ("models/knn_v3_w2v.joblib", MODELS_FOLDER / "knn_v3_w2v.joblib"),
]
for blob_name, local_path in files:
    if not os.path.exists(local_path):
        download_blob("diagnoskin", blob_name, str(local_path))

app.state.reviews = pd.read_csv("processed_data/reviews_aspects.csv.gz", usecols=["products", "skin_type", "rating"])
app.state.checkpoint = joblib.load(MODELS_FOLDER / "kmeans_v2_25.joblib")
app.state.wv = load_word2vec(app.state.checkpoint["word2vec"])
app.state.knn = joblib.load(MODELS_FOLDER / "knn_v3_w2v.joblib")["knn"]

# Same row order as reviews_aspects.csv.gz: checked, then Influenster reviews (cluster 17) left out of the ratings
clusters = pd.read_csv("processed_data/reviews_clusters_v2_25.csv.gz")
if not (clusters["products"].values == app.state.reviews["products"].values).all():
    raise ValueError("reviews_clusters_v2_25.csv.gz is not in the same order as reviews_aspects.csv.gz")
app.state.reviews["influenster"] = (clusters["cluster"] == 17).values


@app.get("/recommend_v3")
def recommend_products_v3(skin_type: str, sentence: str, top: int = 3, n_reviews: int = 1):
    """Recommend products from a free sentence, with the reviews that explain each choice.

    The guard refuses gibberish and noise topics (price, smell, packaging...). The 1,000 reviews
    closest to the sentence, written by people with the same skin type, choose the products;
    nothing is recommended if they are too far from the sentence. If the sentence names a
    product type (cream, serum, cleanser...), only that type is kept. The rating uses all their
    reviews for this skin type, Influenster excluded, and products below 4 stars are dropped.
    Each product comes with its closest positive reviews (4 or 5 stars), in full, and their
    cosine similarity to the sentence.
    """
    if skin_type not in SKIN_TYPES:
        return {"error": f"skin_type must be one of {SKIN_TYPES}"}
    if top < 1 or top > 10:
        return {"error": "top must be between 1 and 10"}
    if n_reviews < 1 or n_reviews > 3:
        return {"error": "n_reviews must be between 1 and 3"}

    result = sentence_cluster(sentence, app.state.wv, app.state.checkpoint)
    if result["status"] == "off topic":
        return {"error": "no skin concern found in the sentence, e.g. 'I have acne and big pores'"}
    if result["status"] == "not a skin concern":
        return {"error": "this topic (price, smell, packaging...) is not used to recommend products"}

    checkpoint = app.state.checkpoint
    words = remove_negated_words(clean_sentence(sentence), checkpoint["negations"])
    vector = normalize(sentence_vector(words, app.state.wv, checkpoint["idf"]).reshape(1, -1)).astype(np.float32)

    model = app.state.knn[skin_type]
    table = recommend_v3(app.state.reviews, skin_type, vector, model["model"], model["products"],
                         model["review_text"], top, n_reviews=n_reviews, knn_ratings=model["rating"],
                         sentence=sentence)
    if table.empty:
        return {"error": "no review is close enough to this sentence, try describing your skin, e.g. 'I have acne and big pores'"}

    return {"products": table.to_dict(orient="records")}
