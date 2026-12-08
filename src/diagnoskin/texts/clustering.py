import numpy as np
from sklearn.preprocessing import normalize
from diagnoskin.texts.cleaning import format_reviews
from diagnoskin.texts.preprocessing import preprocessing
from diagnoskin.texts.embedding import remove_extra_stopwords


def clean_sentence(sentence):
    """Clean a user sentence exactly like the reviews.

    Args:
        sentence (str): Raw sentence typed by the user.

    Returns:
        str: The cleaned sentence (format_reviews -> preprocessing -> remove_extra_stopwords).
    """
    return remove_extra_stopwords(preprocessing(format_reviews(sentence)))


def remove_negated_words(text, negations):
    """Remove the negations and the word right after each of them ("dont acne pore" -> ["pore"]).

    Only used on user sentences: in reviews, "no more breakouts" is still a review about acne.

    Args:
        text (str): A cleaned sentence.
        negations (list): Negation words, e.g. ["not", "no", "dont", ...].

    Returns:
        list: The words kept, in order.
    """
    kept = []
    skip_next = False
    for word in text.split():
        if word in negations:
            skip_next = True
        elif skip_next:
            skip_next = False
        else:
            kept.append(word)
    return kept


def sentence_vector(words, wv, idf):
    """IDF-weighted average of the Word2Vec vectors of a list of words.

    Args:
        words (list): Words of the sentence.
        wv (KeyedVectors): Trained Word2Vec vectors.
        idf (dict): IDF weight of each word.

    Returns:
        np.ndarray: One vector of size wv.vector_size (zeros if no word is known).
    """
    total = np.zeros(wv.vector_size, dtype=np.float32)
    weight_sum = 0
    for word in words:
        if word in wv and word in idf:
            total += idf[word] * wv[word]
            weight_sum += idf[word]
    if weight_sum == 0:
        return total
    return total / weight_sum


def sentence_cluster(sentence, wv, checkpoint):
    """Find the cluster of a user sentence, or refuse it.

    Args:
        sentence (str): Raw sentence typed by the user, e.g. "I have acne and big pores".
        wv (KeyedVectors): The Word2Vec named in checkpoint["word2vec"].
        checkpoint (dict): Content of kmeans_v2_25.joblib ("idf", "kmeans", "cluster_words",
            "negations", "noise", "names").

    Returns:
        dict: "status" ("ok", "off topic" or "not a skin concern"), "cluster" (int or None)
            and "name" (name of the cluster, or None).
    """
    words = remove_negated_words(clean_sentence(sentence), checkpoint["negations"])
    known_words = [word for word in words if word in checkpoint["cluster_words"]]
    if len(known_words) == 0:
        return {"status": "off topic", "cluster": None, "name": None}
    vector = sentence_vector(words, wv, checkpoint["idf"])
    vector = normalize(vector.reshape(1, -1)).astype(np.float32)
    cluster = int(checkpoint["kmeans"].predict(vector)[0])
    if cluster in checkpoint["noise"]:
        return {"status": "not a skin concern", "cluster": cluster, "name": None}
    return {"status": "ok", "cluster": cluster, "name": checkpoint["names"][cluster]}

def recommend_cluster(reviews, skin_type, cluster, top=3, min_reviews=10, k=20, min_lift=2):
    """Recommend products for one cluster, rating them on ALL their reviews.

    The cluster only CHOOSES the products: their reviews talk about the topic at least min_lift
    times more than average, with at least min_reviews such reviews from this skin type.
    The rating uses all the reviews of the product for this skin type (Influenster excluded),
    because negative reviews go to the "negative reactions" cluster: rating on the cluster only
    would push every product to 5 stars (4.80 in cluster 8 vs 4.27 overall for oily skin).

    Args:
        reviews (pd.DataFrame): One row per review, with "products", "skin_type", "rating",
            "influenster" and one "cluster_N" column per useful cluster.
        skin_type (str): "oily", "dry", "combination", "normal" or "unknown".
        cluster (int): Cluster of the user's sentence, e.g. 8 for pores.
        top (int, optional): Number of products returned. Defaults to 3.
        min_reviews (int, optional): Minimum number of reviews about the topic from this skin type. Defaults to 10.
        k (int, optional): Number of "average" reviews added to each product. Defaults to 20.
        min_lift (float, optional): How many times more than average a product's reviews
            must talk about the topic. Defaults to 2.

    Returns:
        pd.DataFrame: At most `top` products, best first, with the columns "products", "count"
            (all rated reviews), "mean", "score", "topic_reviews" and "times_average".
    """
    column = f"cluster_{cluster}"
    lift = reviews.groupby("products")[column].mean() / reviews[column].mean()
    skin_reviews = reviews[reviews["skin_type"] == skin_type]
    topic_reviews = skin_reviews.groupby("products")[column].sum()

    focused = lift[lift >= min_lift].index
    enough = topic_reviews[topic_reviews >= min_reviews].index
    candidates = focused.intersection(enough)

    rated = skin_reviews[skin_reviews["products"].isin(candidates) & ~skin_reviews["influenster"]]
    table = rated.groupby("products")["rating"].agg(["count", "mean"])
    overall_mean = rated["rating"].mean()
    table["score"] = (table["count"] * table["mean"] + k * overall_mean) / (table["count"] + k)
    table["topic_reviews"] = topic_reviews[table.index]
    table["times_average"] = lift[table.index]

    table = table.sort_values("score", ascending=False).reset_index()
    table = table.drop_duplicates(subset=["count", "mean"])
    return table.head(top).round(2)
