"""
Skin-Type Partitioned Sequential Word2Vec & KNN Retrieval Pipeline.

"""

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.neighbors import NearestNeighbors
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import text_to_word_sequence


# ==============================================================================
# 1. Data Partitioning & Text Tokenization
# ==============================================================================


def separate_skintype(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split the review DataFrame into a dictionary of DataFrames keyed by skin type."""
    skin_dfs = {}
    for skin_type in ["dry", "oily", "normal", "combination"]:
        skin_dfs[skin_type] = (
            df[df["skin_type"].str.lower() == skin_type]
            .reset_index(drop=True)
        )
    return skin_dfs


def tokenize_sentence(sentence: str) -> list[str]:
    """Convert a single sentence string into a list of lowercase tokenized words."""
    return text_to_word_sequence(str(sentence))


# ==============================================================================
# 2. Word2Vec Training & Sequential Feature Engineering
# ==============================================================================

# An exemple of X_tokens = [["great", "for", "acne"], ["my", "skin", "feels", "dry"]]

def train_word2vec(
    X_tokens: list[list[str]],
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 5,
) -> Word2Vec:
    """Train a Word2Vec model on a corpus of tokenized reviews."""
    return Word2Vec(
        sentences=X_tokens,
        vector_size=vector_size,  # Dimensionality of the dense word vectors
        window=window,            # Max distance between target and context words
        min_count=min_count,      # Ignore words with total frequency lower than this
        workers=4,                # Number of CPU threads for parallel training
        seed=42,                  # Random seed for reproducibility
    )



def build_feature_matrix(
    X_tokens: list[list[str]],
    w2v_model: Word2Vec,
    maxlen: int = 200,
) -> np.ndarray:
    """Convert tokenized reviews into a 2D flattened sequential Word2Vec matrix.

    Steps:
        1. Look up sequential Word2Vec vectors for each token.
        2. Pad or truncate sequences to ``maxlen`` (shape: (num_reviews, maxlen, vector_size)).
        3. Flatten into a 2D matrix (shape: (num_reviews, maxlen * vector_size)).
    """
    embedded_list = []
    for tokens in X_tokens:
        vecs = [w2v_model.wv[w] for w in tokens if w in w2v_model.wv]
        if not vecs:
            # Fallback single zero-vector row when no tokens exist in vocabulary
            vecs = [np.zeros(w2v_model.vector_size, dtype="float32")]
        embedded_list.append(np.array(vecs, dtype="float32"))

    X_seq = pad_sequences(
        embedded_list,
        maxlen=maxlen,
        dtype="float32",
        padding="post",
        truncating="post",
    )

    num_reviews, max_len, vector_size = X_seq.shape
    return X_seq.reshape(num_reviews, max_len * vector_size)


# ==============================================================================
# 3. KNN Model Fitting & Similarity Search
# ==============================================================================


def fit_knn(X: np.ndarray, n_neighbors: int = 30) -> NearestNeighbors:
    """Fit a cosine-distance NearestNeighbors (KNN) model on the 2D feature matrix."""
    knn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine", n_jobs=-1)
    knn.fit(X)
    return knn


def find_similar(
    knn_model: NearestNeighbors,
    query_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Retrieve the closest matching reviews for a single query vector.

    Args:
        knn_model: Fitted ``NearestNeighbors`` model.
        query_vec: 1D or 2D flattened feature vector representing a single query review.

    Returns:
        A tuple ``(distances, indices)`` containing 1D NumPy arrays of cosine distances
        and corresponding row indices of the nearest neighbors.
    """
    distances, indices = knn_model.kneighbors(query_vec.reshape(1, -1))
    return distances[0], indices[0]



# ==============================================================================
# User Input
# ==============================================================================

def predict_from_input(
    sentence: str,
    skin_type: str,
    w2v_model: Word2Vec,
    knn_models: dict[str, NearestNeighbors],
    maxlen: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Process a single user sentence and query the KNN model matching the skin type.

    Converts the raw input text into a flattened sequential Word2Vec query vector
    and retrieves the closest matching reviews within the target skin-type subset.

    Args:
        sentence: Raw user input sentence describing skin concerns.
        skin_type: Target skin type key (e.g., ``"dry"``, ``"oily"``, ``"normal"``, ``"combination"``).
        w2v_model: Trained Gensim ``Word2Vec`` model used for word vector lookups.
        knn_models: Dictionary mapping each skin type to its fitted ``NearestNeighbors`` model.
        maxlen: Fixed sequence length matching the training feature matrix. Defaults to 200.

    Returns:
        A tuple ``(distances, indices)`` containing 1D NumPy arrays of cosine distances
        and local row indices of the nearest neighbors within that skin-type subset.
    """
    # 1. Tokenize the input sentence (apply your text cleaning pipeline beforehand if used in training)
    tokens = text_to_word_sequence(str(sentence))

    # 2. Embed, pad, and flatten into a (1, maxlen * vector_size) 2D query vector
    query_vec = build_feature_matrix([tokens], w2v_model, maxlen=maxlen)

    # 3. Query the dedicated KNN model for the predicted skin type
    target_knn = knn_models[skin_type.lower()]
    distances, indices = find_similar(target_knn, query_vec)

    return distances, indices
