import matplotlib.pyplot as plt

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
