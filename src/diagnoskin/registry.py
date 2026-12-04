from pathlib import Path
import joblib


def save_word2vec(wv, path="~/code/riquierh/diagnoskin/models/word2vec_reviews.joblib"):
    """Save the Word2Vec vectors to disk so the team uses the same model.

    Args:
        wv: the word vectors returned by word2vec_embedding.
        path: where to save the .joblib file.
    """
    joblib.dump(wv, Path(path).expanduser())


def load_word2vec(path="~/code/riquierh/diagnoskin/models/word2vec_reviews.joblib"):
    """Load the Word2Vec vectors trained on the Sephora reviews.

    Args:
        path: path of the saved .joblib file.

    Returns:
        wv: the word vectors, used like wv["acne"] or wv.most_similar("acne").
    """
    return joblib.load(Path(path).expanduser())
