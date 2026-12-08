import tensorflow as tf
from tensorflow.keras import layers, models, Sequential, Input
from tensorflow.keras.applications import VGG16, ResNet50
from diagnoskin.images.data_augmentation import create_augmentation_layer
from tensorflow.keras.applications.resnet import preprocess_input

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



def build_big_cnn(data_augmentation = False):

    model = Sequential()
    model.add(Input(shape=(512,512,3)))

    if data_augmentation:
        data_aug = create_augmentation_layer()
        model.add(data_aug)

    model.add(layers.Rescaling(scale=1./255))
    model.add(layers.Conv2D(32, kernel_size=4, activation='relu'))
    model.add(layers.MaxPool2D(pool_size=(4, 4)))
    model.add(layers.Dropout(0.5))
    model.add(layers.Conv2D(16, kernel_size=4, activation='relu'))
    model.add(layers.MaxPool2D(pool_size=(3, 3)))
    model.add(layers.Dropout(0.5))

    model.add(layers.Flatten())
    model.add(layers.Dense(20, activation='relu'))
    model.add(layers.Dense(4, activation='softmax'))

    return model

def vgg16_preprocess_tf(x):
    # x : tenseur image ou batch d'images en RGB, forme (..., H, W, 3), valeurs ~ [0, 255]
    x = tf.cast(x, tf.float32)
    # RGB -> BGR
    x = x[..., ::-1]
    # Soustraction des moyennes [B, G, R]
    mean = tf.constant([103.939, 116.779, 123.68], dtype=tf.float32)
    return x - mean


def build_vgg_model(image_size=224):

    """
    TODO : adapt to VGG
    """

    vgg16_base = VGG16(
        include_top=False,
        weights="imagenet",
        input_tensor=None,
        input_shape=(image_size, image_size, 3),
        pooling=None,
        name="vgg16"
    )

    vgg16_base.trainable = False

    inputs = layers.Input(shape=(image_size, image_size, 3))
    # vgg16 = preprocess_input(inputs)
    vgg16 = layers.Lambda(vgg16_preprocess_tf, name="vgg16_preprocess")(inputs)
    vgg16 = vgg16_base(vgg16, training=False)

    vgg16 = layers.Flatten()(vgg16)
    vgg16 = layers.Dense(1028, activation="relu")(vgg16)
    vgg16 = layers.Dense(512, activation="relu")(vgg16)
    vgg16 = layers.Dense(128, activation="relu")(vgg16)
    vgg16 = layers.Dense(64, activation="relu")(vgg16)
    outputs = layers.Dense(4, activation="softmax")(vgg16)

    model_vgg16 = models.Model(inputs=inputs, outputs=outputs, name="vgg16_4classes")

    return model_vgg16

def build_vgg_model_dropout(image_size=224):

    """
    TODO : adapt to VGG
    """

    vgg16_base = VGG16(
        include_top=False,
        weights="imagenet",
        input_tensor=None,
        input_shape=(image_size, image_size, 3),
        pooling=None,
        name="vgg16"
    )

    vgg16_base.trainable = False

    inputs = layers.Input(shape=(image_size, image_size, 3))
    vgg16 = preprocess_input(inputs)
    # vgg16 = layers.Lambda(vgg16_preprocess_tf, name="vgg16_preprocess")(inputs)
    vgg16 = vgg16_base(vgg16, training=False)

    vgg16 = layers.Flatten()(vgg16)
    vgg16 = layers.Dense(1028, activation="relu")(vgg16)
    vgg16 = layers.Dropout(0.5)(vgg16)
    vgg16 = layers.Dense(512, activation="relu")(vgg16)
    vgg16 = layers.Dropout(0.5)(vgg16)
    outputs = layers.Dense(4, activation="softmax")(vgg16)

    model_vgg16 = models.Model(inputs=inputs, outputs=outputs, name="vgg16_4classes")

    return model_vgg16

def build_cnn_aug(data_augmentation = True):

    model = Sequential()
    model.add(Input(shape=(224,224,3)))

    if data_augmentation:
        data_aug = create_augmentation_layer()
        model.add(data_aug)

    model.add(layers.Rescaling(scale=1./255))
    model.add(layers.Conv2D(32, kernel_size=3, padding='same', activation='relu'))
    model.add(layers.MaxPool2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.3))

    model.add(layers.Conv2D(64, kernel_size=3, padding='same',activation='relu'))
    model.add(layers.MaxPool2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.3))

    model.add(layers.Flatten())
    model.add(layers.Dropout(0.5)),
    model.add(layers.Dense(32, activation='relu'))
    model.add(layers.Dense(4, activation='softmax'))

    return model

def build_resnet(image_size=224):

    """
    TODO : adapt to resnet
    """

    resnet_base = ResNet50(
        include_top=False,
        weights='imagenet',
        input_tensor=None,
        input_shape=(image_size, image_size, 3),
        pooling=None,
        name='resnet50'
        )

    resnet_base.trainable = False

    data_augmentation = create_augmentation_layer()

    inputs = layers.Input(shape=(image_size, image_size, 3))

    resnet = data_augmentation(inputs)
    resnet = preprocess_input(resnet)
    resnet = resnet_base(resnet, training=False)

    resnet = layers.GlobalAveragePooling2D()(resnet)
    resnet = layers.Dense(1024, activation="relu")(resnet)
    resnet = layers.Dropout(0.5)(resnet)
    resnet = layers.Dense(512, activation="relu")(resnet)
    resnet = layers.Dropout(0.3)(resnet)
    outputs = layers.Dense(4, activation="softmax")(resnet)

    model_resnet = models.Model(inputs=inputs, outputs=outputs, name="resnet_4classes")

    return model_resnet

def build_resnet_crop_aug(image_size=224):

    """
    TODO : adapt to resnet
    """

    resnet_base = ResNet50(
    include_top=False,
    weights='imagenet',
    input_tensor=None,
    input_shape=(image_size, image_size, 3),
    pooling=None,
    name='resnet50'
    )

    resnet_base.trainable = False

    inputs = layers.Input(shape=(image_size, image_size, 3))

    data_aug = create_augmentation_layer()
    resnet = data_aug(inputs)
    resnet = preprocess_input(resnet)
    resnet = resnet_base(resnet, training=False)

    resnet = layers.GlobalAveragePooling2D()(resnet)
    resnet = layers.Dense(1024, activation="relu")(resnet)
    resnet = layers.Dropout(0.5)(resnet)
    resnet = layers.Dense(512, activation="relu")(resnet)
    resnet = layers.Dropout(0.5)(resnet)
    outputs = layers.Dense(4, activation="softmax")(resnet)

    model_resnet = models.Model(inputs=inputs, outputs=outputs, name="resnet_4classes_crop_aug")

    return model_resnet

def build_resnet_crop(image_size=224):

    """
    TODO : adapt to resnet
    """

    resnet_base = ResNet50(
    include_top=False,
    weights='imagenet',
    input_tensor=None,
    input_shape=(image_size, image_size, 3),
    pooling=None,
    name='resnet50'
    )

    resnet_base.trainable = False

    inputs = layers.Input(shape=(image_size, image_size, 3))

    resnet = preprocess_input(inputs)
    resnet = resnet_base(resnet, training=False)

    resnet = layers.GlobalAveragePooling2D()(resnet)
    resnet = layers.Dense(1024, activation="relu")(resnet)
    resnet = layers.Dropout(0.5)(resnet)
    resnet = layers.Dense(512, activation="relu")(resnet)
    resnet = layers.Dropout(0.5)(resnet)
    outputs = layers.Dense(4, activation="softmax")(resnet)

    model_resnet = models.Model(inputs=inputs, outputs=outputs, name="resnet_4classes_crop")

    return model_resnet
