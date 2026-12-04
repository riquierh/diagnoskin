import tensorflow as tf
from keras import Input, Sequential, callbacks, layers, optimizers
from diagnoskin.images.data_augmentation import create_augmentation_layer
from diagnoskin.images.build_vm_models import build_vgg_model
import joblib


def compile_model(
    model,
    loss="sparse_categorical_crossentropy",
    optimizer="adam",
    metrics="accuracy",
):
    """Compile a Keras model with the specified loss, optimizer, and metrics.

    Args:
        model (keras.Model): Model instance to compile in place.
        loss (str or keras.losses.Loss, optional): Loss function used during
            training. Defaults to ``'sparse_categorical_crossentropy'``.
        optimizer (str or keras.optimizers.Optimizer, optional): Optimizer used
            to update model weights. Defaults to ``'adam'``.
        metrics (str or list[str], optional): Metric or list of metrics
            evaluated during training and validation. Defaults to
            ``'accuracy'``.

    Returns:
        keras.Model: The compiled model instance.
    """

    metric_list = metrics if isinstance(metrics, list) else [metrics]

    model.compile(
        loss=loss,
        optimizer=optimizer,
        metrics=metric_list,
    )

    return model

def early_stop_model(
    monitor="val_loss",
    patience=20,
    restore_best_weights=True,
):
    """Create a Keras EarlyStopping callback to halt training early.

    Args:
        monitor (str, optional): Metric name to monitor for improvement.
            Defaults to ``'val_loss'``.
        patience (int, optional): Number of epochs with no improvement after
            which training will be stopped. Defaults to ``20``.
        restore_best_weights (bool, optional): If ``True``, restores model
            weights from the epoch with the best value of the monitored
            metric. Defaults to ``True``.

    Returns:
        keras.callbacks.EarlyStopping: Configured early stopping callback
            instance.
    """

    es = callbacks.EarlyStopping(
        monitor=monitor,
        patience=patience,
        restore_best_weights=restore_best_weights,
    )

    return es

def train_model(
    model,
    train_data,
    validation_data,
    batch_size=32,
    epochs=10,
    callbacks=None,
):
    """Train a Keras model and return the training history.

    Args:
        model (keras.Model): Compiled model to train.
        train_data (tf.data.Dataset | tuple): Training dataset (ignored or
            incompatible with ``batch_size`` if already batched).
        validation_data (tf.data.Dataset | tuple): Validation data evaluated at
            the end of each epoch.
        batch_size (int, optional): Batch size passed to ``model.fit`` (ignored
            if ``train_data`` is already batched). Defaults to ``32``.
        epochs (int, optional): Maximum number of training epochs. Defaults to
            ``10``.
        callbacks (list[keras.callbacks.Callback] | None, optional): Optional
            list of Keras callbacks passed to ``model.fit`` (for example from
            ``early_stop_model()``). Defaults to ``None``.

    Returns:
        keras.callbacks.History: History object containing training and
            validation loss and metric values across epochs.
    """
    history = model.fit(
        train_data,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=validation_data,
        callbacks=callbacks,
        verbose=1,
    )

    return history,model

def load_image_model(model_path) :

    model = joblib.load(model_path)
    return model

def checkpoint_model():
    checkpoint_filepath = 'models/checkpoints/checkpoint.model.keras'
    model_checkpoint_callback = keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_filepath,
        monitor='val_accuracy',
        mode='max',
        save_best_only=True
    )

    return model_checkpoint_callback



if __name__=="__main__":
    train_data = #load data function as usual
    validation_data = #load data function from wei
    import sys
    if len(sys.argv) > 1:
        model_type = sys.argv[1:]

    if model_type == "vgg":
        model = build_vgg_model()
    if model="big_cnn"
        model=build_big_cnn()
    model = compile_model(model)
    es = early_stop_model()
    ckp = checkpoint_model()
    history, model = train_model(
        model,
        train_data=train_data,
        validation_data=validation_data,
        batch_size=16,
        epochs=500,
        callbacks=[es, ckp],
        verbose=1
    )
