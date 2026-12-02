import tensorflow as tf
from tensorflow.keras import layers
import matplotlib.pyplot as plt

def create_augmentation_layer(flip_horizontal = True,rotate = 0.05,zoom = 0.1,
                              translation = 0.05 ,brightness = 0.05):
    list_layers = []
    if flip_horizontal :
        list_layers.append(layers.RandomFlip("horizontal"))

    # add a rotate of +/- 360*rotate degrees
    if rotate :
        list_layers.append(layers.RandomRotation(rotate))

    #zoom in/out up to (10% by defaut)
    if zoom :
        list_layers.append(layers.RandomRotation(zoom))

    # translation the frame with (5% vertical and horizontal by defaut)
    if translation :
        list_layers.append(layers.RandomTranslation(translation, translation))

    # change a little brightness
    if brightness :
        list_layers.append(layers.RandomBrightness(brightness))

    data_augmentation = tf.keras.Sequential(list_layers, name="skin_augmentation")

    return data_augmentation


def test(data_augmentation,image_generator) :

    import tensorflow as tf
    import numpy as np
    # randomly take one image from your generator
    for images, labels in image_generator.take(1):
        sample_image = images[0]  # Take the first image in the batch (shape: 224, 224, 3)
        break

    # FIX: Clip values to [0, 255] and cast to uint8 before saving
    sample_uint8 = tf.clip_by_value(sample_image, 0, 255).numpy().astype(np.uint8)

    plt.imsave("test_origin.jpg",sample_uint8)
    # 2. Add a batch dimension -> (1, 224, 224, 3)
    sample_image = tf.expand_dims(sample_image, 0)

    # 3. Plot 4 augmented versions of the same skin crop
    plt.figure(figsize=(10, 10))
    for i in range(4):
    # remarque: Set training=True so augmentations actually run
        augmented_image = data_augmentation(sample_image, training=True)

        aug_uint8 = tf.clip_by_value(augmented_image[0], 0, 255).numpy().astype(np.uint8)

        plt.imsave(f"test_aug_{i}.jpg",aug_uint8)

if __name__ == "__main__":
    from diagnoskin.preprocessing_images import preprocessing_images
    import os
    train_path = os.path.expanduser("~/code/riquierh/diagnoskin/raw_data/image_data/dataset_skintype_vit_final/train")
    image_generator = preprocessing_images(train_path,batch_size=8)
    data_augmentation = create_augmentation_layer()
    test(data_augmentation,image_generator)
