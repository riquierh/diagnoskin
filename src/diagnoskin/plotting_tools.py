import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report

def plot_history(history, metric):

    """Plot training and validation values for a given metric across epochs.

    Args:
        history (keras.callbacks.History): History object returned by ``model.fit()``,
            containing ``history.history`` with ``metric`` and ``f"val_{metric}"`` keys.
        metric (str): Name of the metric to plot (for example, ``"accuracy"`` or
            ``"loss"``).
    """

    plt.plot(history.history[metric], label = metric)
    plt.plot(history.history[f'val_{metric}'], label = f'val_{metric}')
    plt.xlabel('Epoch')
    plt.ylabel(f'{metric.capitalize()}')
    plt.legend(loc='lower right')

def plot_classification_report(
    y_true,
    y_pred,
    target_names=None,
    include_accuracy=True,
    cmap="YlGnBu",
    figsize=(8, 5),
):

    """Plot a heatmap of precision, recall, and f1-score (and optional accuracy).

    Computes a scikit-learn classification report from ground-truth and predicted
    labels, excludes ``macro avg`` and ``weighted avg``, and renders the
    resulting scores on a ``[0.0, 1.0]`` color scale.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth (correct) target values.
    y_pred : array-like of shape (n_samples,)
        Estimated targets as returned by a classifier.
    target_names : list of str, optional
        Display names matching the labels (in the same order).
    include_accuracy : bool, default=True
        Whether to append an ``accuracy`` row to the heatmap.
    cmap : str or Colormap, default="YlGnBu"
        Matplotlib colormap used to shade the heatmap cells.
    figsize : tuple of float, default=(8, 5)
        Figure dimensions ``(width, height)`` in inches.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created matplotlib Figure object.
    ax : matplotlib.axes.Axes
        The Axes object containing the heatmap.
    """
    report_dict = classification_report(
        y_true, y_pred, target_names=target_names, output_dict=True, zero_division=0
    )

    # Extraire 'accuracy' (scalaire) avant de construire le DataFrame des classes
    accuracy_val = report_dict.pop("accuracy", None)

    # Retirer explicitement 'macro avg' et 'weighted avg'
    report_dict.pop("macro avg", None)
    report_dict.pop("weighted avg", None)

    df = pd.DataFrame(report_dict).T
    score_cols = ["precision", "recall", "f1-score"]
    data_to_plot = df[score_cols].copy()

    if include_accuracy and accuracy_val is not None:
        # On place accuracy dans la colonne 'f1-score' (ou en NaN sur precision/recall)
        data_to_plot.loc["accuracy"] = [float("nan"), float("nan"), float(accuracy_val)]

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        data_to_plot,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Classification Report")
    ax.set_xlabel("Métriques")
    ax.set_ylabel("Classes")
    plt.tight_layout()
    
    return fig, ax
