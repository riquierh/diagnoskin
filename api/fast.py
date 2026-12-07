import os
import pandas as pd
from diagnoskin.texts.embedding import aspect_words
from diagnoskin.texts.recommendation import recommend
from fastapi import FastAPI
from diagnoskin.cloud_utils import download_blob


# FastAPI instance
app = FastAPI()



# Root endpoint
@app.get("/")
def root():
    """Root endpoint returning a greeting."""
    return {"greeting": "hello"}


# Dummy endpoint
@app.get("/dummy")
def dummy(number: int):
    """Dummy endpoint that returns the square of the input number."""
    return {"result": number ** 2}


# Reviews with their aspect columns: downloaded from the bucket if missing, then loaded once when the API starts
reviews_path = "processed_data/reviews_aspects.csv.gz"
if not os.path.exists(reviews_path):
    os.makedirs("processed_data", exist_ok=True)
    download_blob("diagnoskin", "processed_data/reviews_aspects.csv.gz", reviews_path)
app.state.reviews = pd.read_csv(reviews_path)


@app.get("/recommend")
def recommend_products(skin_type: str, aspects: str, top: int = 3):
    """Recommend products for a skin type and a list of aspects separated by commas, e.g. aspects="acne,pores"."""
    aspect_list = []
    for aspect in aspects.split(","):
        if aspect in aspect_words:
            aspect_list.append(aspect)
    if len(aspect_list) == 0:
        return {"error": f"no known aspect, choose among {list(aspect_words.keys())}"}
    if top < 1 or top > 10:
        return {"error": "top must be between 1 and 10"}
    table = recommend(app.state.reviews, skin_type, aspect_list, top)
    return {"products": table.to_dict(orient="records")}
