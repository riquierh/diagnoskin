# Standard library
import base64
import os
from pathlib import Path
from typing import Any

# Third-party libraries
import cv2
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from sklearn.preprocessing import normalize

# Local application modules
from diagnoskin.cloud_utils import download_blob
from diagnoskin.images.face_detection import detect_and_crop_for_one_file
from diagnoskin.images.inference import image_model_prediction
from diagnoskin.registry import MODELS_FOLDER, load_word2vec
from diagnoskin.texts.clustering import (
    clean_sentence,
    recommend_cluster,
    recommend_v3,
    remove_negated_words,
    sentence_cluster,
    sentence_vector,
)
from diagnoskin.texts.embedding import aspect_words
from diagnoskin.texts.recommendation import recommend


# Constants & Paths
MODELS_FOLDER = Path("models")
DATA_FOLDER = Path("processed_data")
SKIN_TYPES = ["combination", "dry", "normal", "oily"]


# FastAPI instance
app = FastAPI()

# ==============================================================================
# Startup: Download missing artifacts from GCS and load once into memory
# ==============================================================================
os.makedirs(DATA_FOLDER, exist_ok=True)
os.makedirs(MODELS_FOLDER, exist_ok=True)
print(os.path.abspath(str(DATA_FOLDER)))
print(os.path.abspath(str(MODELS_FOLDER)))

REQUIRED_FILES = [
    ("processed_data/reviews_aspects.csv.gz", DATA_FOLDER / "reviews_aspects.csv.gz"),
    ("processed_data/reviews_clusters_v2_25.csv.gz", DATA_FOLDER / "reviews_clusters_v2_25.csv.gz"),
    ("models/kmeans_v2_25.joblib", MODELS_FOLDER / "kmeans_v2_25.joblib"),
    ("models/word2vec_v3_128.joblib", MODELS_FOLDER / "word2vec_v3_128.joblib"),
    ("models/knn_v3_w2v.joblib", MODELS_FOLDER / "knn_v3_w2v.joblib"),
    ("models/cnn_1conv.joblib", MODELS_FOLDER /"cnn_1conv.joblib"),
    ("models/face_detection_yunet_2023mar.onnx", MODELS_FOLDER /"face_detection_yunet_2023mar.onnx"),
    ("models/effb0_model_crop_set.keras", MODELS_FOLDER /"effb0_model_crop_set.keras"),
    ("models/best.resnet_aug.keras", MODELS_FOLDER /"best.resnet_aug.keras")

]

for blob_name, local_path in REQUIRED_FILES:
    if not local_path.exists() or local_path.stat().st_size == 0:
        download_blob("diagnoskin", blob_name, str(local_path))

# Load datasets and models once
app.state.reviews = pd.read_csv(DATA_FOLDER / "reviews_aspects.csv.gz")
app.state.checkpoint = joblib.load(MODELS_FOLDER / "kmeans_v2_25.joblib")
app.state.wv = load_word2vec(app.state.checkpoint["word2vec"])
app.state.knn = joblib.load(MODELS_FOLDER / "knn_v3_w2v.joblib")["knn"]

# Verify row alignment and attach V2 cluster + Influenster flags
clusters = pd.read_csv(DATA_FOLDER / "reviews_clusters_v2_25.csv.gz")
if not (clusters["products"].values == app.state.reviews["products"].values).all():
    raise ValueError(
        "reviews_clusters_v2_25.csv.gz is not in the same order as reviews_aspects.csv.gz"
    )

for cluster in app.state.checkpoint["names"]:
    app.state.reviews[f"cluster_{cluster}"] = (
        (clusters["cluster"] == cluster) & clusters["recommendable"]
    ).values

# Influenster reviews (cluster 17: product received for free) are excluded from ratings
app.state.reviews["influenster"] = (clusters["cluster"] == 17).values


# ==============================================================================
# General & Image Endpoints
# ==============================================================================
@app.get("/")
def root():
    """Root endpoint returning a greeting."""
    return {"greeting": "hello"}


@app.get("/dummy")
def dummy(number: int):
    """Dummy endpoint that returns the square of the input number."""
    return {"result": number ** 2}


@app.post("/predict")
async def predict(
    file: UploadFile = File(..., description="Facial image uploaded by the user."),
    model_type = "origin" ,
) -> dict[str, Any]:
    """Receive a facial image and return skin type prediction and confidence."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a valid image file.",
        )

    if model_type == "origin" :
        IMAGE_MODEL_PATH = os.path.join(str(MODELS_FOLDER) ,"best.resnet_aug.keras")
    elif model_type == "crop" :
        IMAGE_MODEL_PATH = os.path.join(str(MODELS_FOLDER) ,"effb0_model_crop_set.keras")

    image_bytes = await file.read()
    if model_type == "crop" :
        output_img, message, image_with_rect, status = detect_and_crop_for_one_file(
                im_path=None, im_bytes=image_bytes
            )
        success, encoded_image = cv2.imencode(".jpg", output_img)  # or ".png"
        image_bytes = encoded_image.tobytes()

    top_label, top_confidence = image_model_prediction(
        image_bytes=image_bytes,
        model_path=IMAGE_MODEL_PATH,
        list_classes=SKIN_TYPES,
    )
    return {
        "skin_type": top_label,
        "probability": top_confidence,
    }


@app.post("/face_detect")
async def detect_and_crop_face(
    file: UploadFile = File(..., description="Facial image uploaded by the user."),
):
    """Detect and crop a face from the uploaded image."""
    img_bytes = await file.read()
    output_img, message, image_with_rect, status = detect_and_crop_for_one_file(
        im_path=None, im_bytes=img_bytes
    )

    success, encoded_image = cv2.imencode(".jpg", output_img)
    success1, encoded_image1 = cv2.imencode(".jpg", image_with_rect)
    if not success or not success1:
        raise HTTPException(status_code=500, detail="Failed to encode image")

    return {
        "message": message,
        "faces_detected": status,
        "output_image_base64": base64.b64encode(encoded_image.tobytes()).decode("utf-8"),
        "image_with_rect_base64": base64.b64encode(encoded_image1.tobytes()).decode("utf-8"),
    }


# ==============================================================================
# Recommendation Endpoints (V1, V2, V3)
# ==============================================================================
@app.get("/recommend")
def recommend_products(
    skin_type: str,
    aspects: str,
    top: int = 3,
    include_kits: bool = False,
):
    """Recommend products for a skin type and comma-separated aspects (V1)."""
    aspect_list = [a.strip() for a in aspects.split(",") if a.strip() in aspect_words]
    if not aspect_list:
        return {"error": f"no known aspect, choose among {list(aspect_words.keys())}"}
    if top < 1 or top > 10:
        return {"error": "top must be between 1 and 10"}

    table = recommend(app.state.reviews, skin_type, aspect_list, top, include_kits)
    return {"products": table.to_dict(orient="records")}


@app.get("/recommend_v2")
def recommend_products_v2(skin_type: str, sentence: str, top: int = 3):
    """Recommend products from a free sentence using KMeans clusters (V2)."""
    if top < 1 or top > 10:
        return {"error": "top must be between 1 and 10"}

    result = sentence_cluster(sentence, app.state.wv, app.state.checkpoint)
    if result["status"] == "off topic":
        return {"error": "no skin concern found in the sentence, e.g. 'I have acne and big pores'"}
    if result["status"] == "not a skin concern":
        return {"error": "this topic (price, smell, packaging...) is not used to recommend products"}

    table = recommend_cluster(app.state.reviews, skin_type, result["cluster"], top)
    return {"concern": result["name"], "products": table.to_dict(orient="records")}


@app.get("/recommend_v3")
def recommend_products_v3(
    skin_type: str,
    sentence: str,
    top: int = 3,
    n_reviews: int = 1,
    control = False
):
    """Recommend products from a free sentence using per-skin-type KNN on Word2Vec (V3).

    If the sentence names a product type (cream, serum, cleanser...), only that type is kept.
    Products rated below 4 stars for this skin type are never recommended, and nothing is
    recommended if no review is close enough to the sentence.
    Each product comes with its closest 4-5 star reviews, in full, and their cosine similarity.
    """
    if skin_type not in SKIN_TYPES:
        return {"error": f"skin_type must be one of {SKIN_TYPES}"}
    if top < 1 or top > 10:
        return {"error": "top must be between 1 and 10"}
    if n_reviews < 1 or n_reviews > 3:
        return {"error": "n_reviews must be between 1 and 3"}

    result = sentence_cluster(sentence, app.state.wv, app.state.checkpoint)
    if control :
        if result["status"] == "off topic":
            return {"error": "no skin concern found in the sentence, e.g. 'I have acne and big pores'"}
        if result["status"] == "not a skin concern":
            return {"error": "this topic (price, smell, packaging...) is not used to recommend products"}

    checkpoint = app.state.checkpoint
    words = remove_negated_words(clean_sentence(sentence), checkpoint["negations"])
    vector = normalize(
        sentence_vector(words, app.state.wv, checkpoint["idf"]).reshape(1, -1)
    ).astype(np.float32)

    model = app.state.knn[skin_type]
    table = recommend_v3(
        app.state.reviews,
        skin_type,
        vector,
        model["model"],
        model["products"],
        model["review_text"],
        top,
        n_reviews=n_reviews,
        knn_ratings=model["rating"],
        sentence=sentence,
    )
    if table.empty:
        return {"error": "no review is close enough to this sentence, try describing your skin, e.g. 'I have acne and big pores'"}
    return {"products": table.to_dict(orient="records")}
