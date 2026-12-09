import os
import pandas as pd
from diagnoskin.texts.embedding import aspect_words
from diagnoskin.texts.recommendation import recommend
from diagnoskin.images.face_detection import detect_and_crop_for_one_file
from diagnoskin.cloud_utils import download_blob
from diagnoskin.images.inference import image_model_prediction
from fastapi import FastAPI, File, HTTPException, UploadFile
from typing import Any
import cv2
import base64

# FastAPI instance
app = FastAPI()
list_classes = ["combination", "dry", "normal", "oily"]
DEFAUT_MODEL_PATH = os.path.expanduser("~/code/riquierh/diagnoskin/models/cnn_1conv.joblib")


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
reviews_path = "processed_data/reviews_aspects.csv"
if not os.path.exists(reviews_path):
    os.makedirs("processed_data", exist_ok=True)
    download_blob("diagnoskin", "processed_data/reviews_aspects.csv.gz", reviews_path)
app.state.reviews = pd.read_csv(reviews_path)


@app.get("/recommend")
def recommend_products(skin_type: str, aspects: str, top: int = 3, include_kits: bool = False):  # ← changed
    """Recommend products for a skin type and a list of aspects separated by commas, e.g. aspects="acne,pores".
    Sets and kits are excluded unless include_kits=true."""
    aspect_list = []
    for aspect in aspects.split(","):
        if aspect in aspect_words:
            aspect_list.append(aspect)
    if len(aspect_list) == 0:
        return {"error": f"no known aspect, choose among {list(aspect_words.keys())}"}
    if top < 1 or top > 10:
        return {"error": "top must be between 1 and 10"}
    table = recommend(app.state.reviews, skin_type, aspect_list, top, include_kits)  # ← changed
    return {"products": table.to_dict(orient="records")}




@app.post("/predict")
async def predict(
    file: UploadFile = File(..., description="Facial image uploaded by the user."),
) -> dict[str, Any]:
    """Receive a facial image and return mock skin type and condition predictions."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a valid image file.",
        )

    # Read uploaded bytes to verify the image file is readable
    image_bytes = await file.read()

    top_label,top_confidence  = image_model_prediction(image_bytes = image_bytes,
                           model_path = DEFAUT_MODEL_PATH,
                           list_classes = list_classes)
    return {"skin_type" : top_label,
            "probability" : top_confidence
    }


@app.post("/face_detect")
async def detect_and_crop_face(file: UploadFile = File(...,description="Facial image uploaded by the user.")):
    """Receive a facial image and return mock skin type and condition predictions."""

    img_bytes = await file.read()
    output_img,message,image_with_rect,status = detect_and_crop_for_one_file(im_path=None, im_bytes=img_bytes)

    # Encode OpenCV image to JPEG bytes, then to a Base64 UTF-8 string
    success, encoded_image = cv2.imencode("output_img.jpg", output_img)
    success1, encoded_image1 = cv2.imencode("image_with_rect.jpg", image_with_rect)
    if not success or not success1:
        raise HTTPException(status_code=500, detail="Failed to encode image")

    out_put_img_base64 = base64.b64encode(encoded_image.tobytes()).decode("utf-8")
    image_with_rect_base64 = base64.b64encode(encoded_image1.tobytes()).decode("utf-8")

    return {
        "message": message,
        "faces_detected": status,
        "output_image_base64": out_put_img_base64,
        "image_with_rect_base64": image_with_rect_base64
    }
