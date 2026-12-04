from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16

def build_baseline_model(data_augmentation = False):

    """
    Build a baseline CNN model for 4-class image classification.

    Args:
        data_augmentation (bool, optional): If ``True``, adds a data augmentation
            layer via ``create_augmentation_layer()`` after the input layer.
            Defaults to ``False``.

    Returns:
        keras.Sequential: Uncompiled sequential model ready to be compiled
            separately.
    """

    # Instantiating the baseline_model
    model = Sequential()

    # Architecture of the model
    model.add(Input(shape=(224,224,3)))

    if data_augmentation:
        data_aug = create_augmentation_layer()
        model.add(data_aug)

    model.add(layers.Rescaling(scale=1./255))
    model.add(layers.Conv2D(3, kernel_size=3, activation='relu'))
    model.add(layers.Flatten())
    model.add(layers.Dense(4, activation='softmax'))

    return model


def build_vgg_model(data_augmentation = False):

    """
    TODO : adapt to VGG
    Build a baseline CNN model for 4-class image classification.

    Args:
        data_augmentation (bool, optional): If ``True``, adds a data augmentation
            layer via ``create_augmentation_layer()`` after the input layer.
            Defaults to ``False``.

    Returns:
        keras.Sequential: Uncompiled sequential model ready to be compiled
            separately.
    """



    vgg16_base = VGG16(
        include_top=False,
        weights="imagenet",
        input_tensor=None,
        input_shape=(512,512,3),
        pooling=None,
        name="vgg16"
    )

    vgg16_base.trainable = False

    inputs = layers.Input(shape=(512, 512, 3))

    vgg16 = preprocess_input(inputs)
    vgg16 = vgg16_base(inputs, training=False)

    vgg16 = layers.Flatten()(vgg16)
    vgg16 = layers.Dense(1028, activation='relu')(vgg16)
    vgg16 = layers.Dense(512, activation='relu')(vgg16)
    vgg16 = layers.Dense(128, activation='relu')(vgg16)
    vgg16 = layers.Dense(64, activation='relu')(vgg16)
    outputs = layers.Dense(4, activation='softmax')(vgg16)

    model_vgg16 = models.Model(inputs=inputs, outputs=outputs, name="vgg16_4classes")


  return model_vgg16
