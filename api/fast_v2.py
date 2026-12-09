import os
import joblib
import pandas as pd
from pathlib import Path
from fastapi import FastAPI

from diagnoskin.cloud_utils import download_blob
from diagnoskin.registry import MODELS_FOLDER, load_word2vec
from diagnoskin.texts.clustering import sentence_cluster, recommend_cluster


# Separate API for V2: fast.py (V1 /recommend and /predict) is not touched
app = FastAPI()


@app.get("/")
def root():
    """Root endpoint, to check that the V2 API is running."""
    return {"greeting": "hello from V2"}


# Files of V1 and V2, downloaded from the bucket if missing
os.makedirs("processed_data", exist_ok=True)
os.makedirs(MODELS_FOLDER, exist_ok=True)
files = [
    ("processed_data/reviews_aspects.csv.gz", Path("processed_data/reviews_aspects.csv.gz")),
    ("processed_data/reviews_clusters_v2_25.csv.gz", Path("processed_data/reviews_clusters_v2_25.csv.gz")),
    ("models/kmeans_v2_25.joblib", MODELS_FOLDER / "kmeans_v2_25.joblib"),
    ("models/word2vec_v3_128.joblib", MODELS_FOLDER / "word2vec_v3_128.joblib"),
]
for blob_name, local_path in files:
    if not os.path.exists(local_path):
        download_blob("diagnoskin", blob_name, str(local_path))

app.state.reviews = pd.read_csv("processed_data/reviews_aspects.csv.gz")
app.state.checkpoint = joblib.load(MODELS_FOLDER / "kmeans_v2_25.joblib")
app.state.wv = load_word2vec(app.state.checkpoint["word2vec"])

# Same row order as reviews_aspects.csv.gz: checked, then one True/False column per useful cluster
clusters = pd.read_csv("processed_data/reviews_clusters_v2_25.csv.gz")
if not (clusters["products"].values == app.state.reviews["products"].values).all():
    raise ValueError("reviews_clusters_v2_25.csv.gz is not in the same order as reviews_aspects.csv.gz")
for cluster in app.state.checkpoint["names"]:
    app.state.reviews[f"cluster_{cluster}"] = ((clusters["cluster"] == cluster) & clusters["recommendable"]).values

# Influenster reviews (cluster 17: product received for free) are left out of the ratings
app.state.reviews["influenster"] = (clusters["cluster"] == 17).values


@app.get("/recommend_v2")
def recommend_products_v2(skin_type: str, sentence: str, top: int = 3):
    """Recommend products from a free sentence, e.g. sentence="I have acne and big pores".

    The sentence gets a cluster (frozen KMeans k=25 on Word2Vec vectors). The cluster chooses
    the products (their reviews talk about the topic at least 2 times more than average);
    the rating uses all their reviews for this skin type, Influenster excluded.
    """
    if top < 1 or top > 10:
        return {"error": "top must be between 1 and 10"}
    result = sentence_cluster(sentence, app.state.wv, app.state.checkpoint)
    if result["status"] == "off topic":
        return {"error": "no skin concern found in the sentence, e.g. 'I have acne and big pores'"}
    if result["status"] == "not a skin concern":
        return {"error": "this topic (price, smell, packaging...) is not used to recommend products"}
    table = recommend_cluster(app.state.reviews, skin_type, result["cluster"], top)
    return {"concern": result["name"], "products": table.to_dict(orient="records")}
