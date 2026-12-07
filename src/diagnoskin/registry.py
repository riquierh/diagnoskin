from pathlib import Path
import joblib

# models/ folder at the root of the repo, found from this file: works on every computer
MODELS_FOLDER = Path(__file__).parent.parent.parent / "models"


def save_word2vec(wv, name):
    """Save a version of the Word2Vec vectors so the team uses the same model.

    Args:
        wv: the word vectors returned by word2vec_embedding.
        name (str): version name, e.g. "word2vec_v2_128" (version + vector size).
    """
    joblib.dump(wv, MODELS_FOLDER / f"{name}.joblib")


def load_word2vec(name="word2vec_v2_128"):
    """Load a version of the Word2Vec vectors trained on the Sephora reviews.

    Versions:
        word2vec_v1_100: 100 dimensions, 50,000 cleaned reviews (random_state=42).
        word2vec_v2_128: 128 dimensions, same 50,000 reviews (team decision of 07/12).

    Args:
        name (str, optional): version to load. Defaults to the latest one, "word2vec_v2_128".

    Returns:
        wv: the word vectors, used like wv["acne"] or wv.most_similar("acne").
    """
    return joblib.load(MODELS_FOLDER / f"{name}.joblib")
