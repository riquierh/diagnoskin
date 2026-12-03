import tensorflow as tf
from keras import Input, Sequential, callbacks, layers, optimizers
from diagnoskin.image_data_aug import create_augmentation_layer


def build_model(data_augmentation = False):

    """Build and compile a baseline CNN model for 4-class image classification.

    Args:
        data_augmentation (bool, optional): If ``True``, adds a data augmentation
            layer via ``create_augmentation_layer()`` after the input layer.
            Defaults to ``False``.

    Returns:
        keras.Sequential: Compiled sequential model using the ``adam`` optimizer,
            ``sparse_categorical_crossentropy`` loss, and ``accuracy`` metric.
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

    # Compilation of the model
    model.compile(
        loss='sparse_categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
        )

    return model

def train_model(model, train_data, validation_data, batch_size=32, epochs=10, es_patience=5):

    """Train a Keras model and return the training history.

    Args:
        model (keras.Model): Compiled model to train.
        train_data (tf.data.Dataset | np.ndarray): Training dataset.
        validation_data (tf.data.Dataset | tuple): Validation data evaluated at
            the end of each epoch.
        batch_size (int, optional): Batch size passed to ``model.fit`` (ignored if
            ``train_data`` is already batched). Defaults to ``32``.
        epochs (int, optional): Number of training epochs. Defaults to ``10``.
        callbacks (list[keras.callbacks.Callback] | None, optional): Optional list
            of Keras callbacks (e.g., ``EarlyStopping``, ``ModelCheckpoint``).

    Returns:
        keras.callbacks.History: History object containing training and validation
            loss and metric values across epochs.
    """
    es = callbacks.EarlyStopping(patience=es_patience,restore_best_weights=True)

    history = model.fit(
        train_data,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=validation_data,
        callbacks=es,
        verbose=1
        )

    return history
