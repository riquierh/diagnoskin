from diagnoskin.images.model_flow import load_image_model
import tensorflow as tf
import numpy as np
import io
import os

DEFAUT_MODEL_PATH = os.path.expanduser("~/code/riquierh/diagnoskin/models/cnn_1conv.joblib")

def image_model_prediction(image_path = None,image_bytes = None,
                           model_path = DEFAUT_MODEL_PATH,
                           list_classes = []) :
    if model_path :
        model = load_image_model(model_path)
    else :
        return("model_path is incorrect")

    if not model :
        return("something wrong with your model, please check the model path")

    ## get image size using in the model
    IMG_SIZE = model.input_shape[1:3]

    ## get image objects :
    if image_path :
        img = tf.keras.utils.load_img(image_path,
        target_size=IMG_SIZE,
        keep_aspect_ratio=True,
        )
    elif image_bytes :
        img_stream = io.BytesIO(image_bytes)
        img = tf.keras.utils.load_img(
        img_stream,
        target_size=IMG_SIZE,
        keep_aspect_ratio=True,
        )

    img_array = tf.keras.utils.img_to_array(img)
    img_batch = tf.expand_dims(img_array, axis=0)

    predictions = model.predict(img_batch)

    probs = predictions[0]

    sorted_indices = np.argsort(probs)[::-1]
    top_label = list_classes[sorted_indices[0]]
    top_confidence = float(probs[sorted_indices[0]])

    return top_label , top_confidence

if __name__ == "__main__":
    image_path = os.path.expanduser("~/code/riquierh/diagnoskin/raw_data/image_data/dataset_skintype_vit_final/train/dry/23a01088b97c930c8fa8c6781a4c2f0d.jpg")
    list_classes = ["combination", "dry", "normal", "oily"]
    top_label , top_confidence = image_model_prediction(image_path,
                           model_path = DEFAUT_MODEL_PATH,
                           list_classes = list_classes)
    print(top_label,top_confidence)
