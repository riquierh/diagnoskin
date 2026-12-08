# Imports
import tensorflow as tf
from tensorflow.keras.utils import image_dataset_from_directory
import numpy as np

def preprocessing_images(path, batch_size=16, image_size=(224,224)):
    # Loading images from the directory
    images_generator = image_dataset_from_directory(
        path,
        crop_to_aspect_ratio=True,
        image_size=image_size,
        batch_size=batch_size
        )
    return images_generator
