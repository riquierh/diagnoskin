from datetime import datetime
import json
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import keras
from keras import Input, Sequential, callbacks, layers, optimizers
import joblib

from diagnoskin.images.data_augmentation import create_augmentation_layer
from diagnoskin.images.build_vm_models import build_vgg_model, build_big_cnn, build_cnn_aug, build_vgg_model_dropout, build_resnet, build_resnet_crop_aug, build_resnet_crop
from diagnoskin.images.preprocessing import preprocessing_images
from diagnoskin.plotting_tools import plot_history, plot_classification_report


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
    batch_size=16,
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

    return history, model

def load_image_model(model_path) :

    if model_path.find(".keras") > 0 :
        model = tf.keras.models.load_model(model_path)
    else :
        model = joblib.load(model_path)
    return model

def checkpoint_model(checkpoint_filepath="models/checkpoints/checkpoint.model.keras"):
    os.makedirs(os.path.dirname(checkpoint_filepath), exist_ok=True)
    model_checkpoint_callback = keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_filepath,
        monitor='val_accuracy',
        mode='max',
        save_best_only=True
    )

    return model_checkpoint_callback

def extract_y_true_and_preds(model, dataset):
    """Extract true labels and predicted labels from a validation dataset."""
    y_true = []
    y_pred = []

    for batch in dataset:
        x_batch, y_batch = batch[0], batch[1]
        preds = model.predict(x_batch, verbose=0)

        y_batch_np = y_batch.numpy() if hasattr(y_batch, "numpy") else np.asarray(y_batch)
        if y_batch_np.ndim > 1 and y_batch_np.shape[-1] > 1:
            y_batch_np = np.argmax(y_batch_np, axis=-1)

        if preds.ndim > 1 and preds.shape[-1] > 1:
            pred_labels = np.argmax(preds, axis=-1)
        else:
            pred_labels = (preds.squeeze() >= 0.5).astype(int)

        y_true.append(y_batch_np.reshape(-1))
        y_pred.append(np.asarray(pred_labels).reshape(-1))

    return np.concatenate(y_true), np.concatenate(y_pred)


def build_model_by_type(model_type):
    if model_type == "vgg":
        return build_vgg_model()
    if model_type == "vgg_dropout":
        return build_vgg_model_dropout()
    if model_type == "big_cnn":
        return build_big_cnn()
    if model_type == "cnn_aug":
        return build_cnn_aug()
    if model_type == "resnet":
        return build_resnet()
    if model_type == "resnet_crop_aug":
        return build_resnet_crop_aug()
    if model_type == "resnet_crop":
        return build_resnet_crop()
    raise ValueError(f"Type de modèle inconnu : {model_type}")


# if __name__=="__main__":

#     train_data = preprocessing_images('/home/hugoriquier/code/riquierh/diagnoskin/raw_data/image_data/dataset_skintype_vit_final/train', image_size=(512,512))
#     validation_data = preprocessing_images('/home/hugoriquier/code/riquierh/diagnoskin/raw_data/image_data/dataset_skintype_vit_final/valid', image_size=(512,512))

#     import sys
#     if len(sys.argv) > 1:
#         model_type = sys.argv[1:]

#     if model_type == "vgg":
#         model_1 = build_vgg_model()
#     if model_type == "big_cnn":
#         model_1 = build_big_cnn()
#     if model_type == "cnn_aug":
#         model_1 = build_cnn_aug()


#     model = compile_model(model_1)
#     es = early_stop_model()
#     ckp = checkpoint_model()
#     history, model = train_model(
#         model,
#         train_data=train_data,
#         validation_data=validation_data,
#         batch_size=16,
#         epochs=500,
#         callbacks=[es, ckp]
#         )

#     model.save(f'models/model_from_vm_{model_type}')


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m diagnoskin.images.model_flow <vgg|big_cnn|cnn_aug>")

    model_type = sys.argv[1]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("models", f"{model_type}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    image_size = int(sys.argv[2])
    batch_size = 16
    epochs = 500
    es_patience = 50

    train_data = preprocessing_images(
        "/home/hugoriquier/code/riquierh/diagnoskin/processed_data/crop_data_set/train",
        image_size=(image_size, image_size),
    )
    validation_data = preprocessing_images(
        "/home/hugoriquier/code/riquierh/diagnoskin/processed_data/crop_data_set/valid",
        image_size=(image_size, image_size),
    )

    ### Uncropped train and validation data
    #     train_data = preprocessing_images(
    #     "/home/hugoriquier/code/riquierh/diagnoskin/raw_data/image_data/dataset_skintype_vit_final/train",
    #     image_size=(image_size, image_size),
    # )
    #     validation_data = preprocessing_images(
    #     "/home/hugoriquier/code/riquierh/diagnoskin/raw_data/image_data/dataset_skintype_vit_final/valid",
    #     image_size=(image_size, image_size),
    # )

    base_model = build_model_by_type(model_type)
    model = compile_model(base_model)

    es = early_stop_model(monitor="val_loss", patience=es_patience, restore_best_weights=True)
    ckp_path = os.path.join(run_dir, "checkpoints", "best.model.keras")
    ckp = checkpoint_model(ckp_path)

    history, model = train_model(
        model,
        train_data=train_data,
        validation_data=validation_data,
        batch_size=batch_size,
        epochs=epochs,
        callbacks=[es, ckp],
    )

    # 1. Modèle final
    model.save(os.path.join(run_dir, "model.keras"))

    # 2. Paramètres et historique
    params = {
        "model_type": model_type,
        "image_size": [image_size, image_size],
        "batch_size": batch_size,
        "epochs_max": epochs,
        "epochs_ran": len(history.history.get("loss", [])),
        "early_stopping_patience": es_patience,
        "optimizer": model.optimizer.get_config() if model.optimizer else None,
        "model_config": model.get_config(),
    }
    with open(os.path.join(run_dir, "params.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, default=str)

    with open(os.path.join(run_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history.history, f, indent=2, default=str)

    # 3. Courbes d'apprentissage (loss & accuracy)
    for metric in ("loss", "accuracy"):
        if metric in history.history and f"val_{metric}" in history.history:
            fig = plt.figure(figsize=(7, 4.5))
            plot_history(history, metric)
            plt.tight_layout()
            plt.savefig(os.path.join(run_dir, f"history_{metric}.png"), dpi=150)
            plt.close(fig)

    # 4. Classification report (heatmap)
    y_true, y_pred = extract_y_true_and_preds(model, validation_data)
    fig_report, _ = plot_classification_report(
        y_true=y_true,
        y_pred=y_pred,
        include_accuracy=True,
    )
    fig_report.savefig(os.path.join(run_dir, "classification_report.png"), dpi=150)
    plt.close(fig_report)
