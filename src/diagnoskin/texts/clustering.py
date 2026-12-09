import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from diagnoskin.texts.cleaning import format_reviews, is_kit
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


def rate_products(reviews, skin_type, candidates, top=3, k=20, include_kits=False):
    """Rate candidate products on ALL their reviews from one skin type, and keep the best.

    Shared by V2 (candidates chosen by the cluster) and V3 (candidates chosen by the neighbours).
    The rating uses all the reviews of the product for this skin type (Influenster excluded),
    because negative reviews go to the "negative reactions" cluster: rating on the topic reviews
    only would push every product to 5 stars (4.80 in cluster 8 vs 4.27 overall for oily skin).

    Args:
        reviews (pd.DataFrame): One row per review, with "products", "skin_type", "rating" and "influenster".
        skin_type (str): "oily", "dry", "combination", "normal" or "unknown".
        candidates (list): Product keys to rate.
        top (int, optional): Number of products returned. Defaults to 3.
        k (int, optional): Number of "average" reviews added to each product. Defaults to 20.
        include_kits (bool, optional): If True, sets and kits can be recommended. Defaults to False.

    Returns:
        pd.DataFrame: At most `top` products, best first, with the columns "products",
            "count" (rated reviews), "mean" and "score".
    """
    if not include_kits:
        candidates = [product for product in candidates if not is_kit(product)]
    skin_reviews = reviews[reviews["skin_type"] == skin_type]
    rated = skin_reviews[skin_reviews["products"].isin(candidates) & ~skin_reviews["influenster"]]
    table = rated.groupby("products")["rating"].agg(["count", "mean"])
    overall_mean = rated["rating"].mean()
    table["score"] = (table["count"] * table["mean"] + k * overall_mean) / (table["count"] + k)

    table = table.sort_values("score", ascending=False).reset_index()
    table = table.drop_duplicates(subset=["count", "mean"])
    return table.head(top).round(2)


def recommend_cluster(reviews, skin_type, cluster, top=3, min_reviews=10, k=20, min_lift=2, include_kits=False):
    """V2: recommend products for one cluster.

    The cluster only CHOOSES the products: their reviews talk about the topic at least min_lift
    times more than average, with at least min_reviews such reviews from this skin type.
    The rating is done by `rate_products`.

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
        include_kits (bool, optional): If True, sets and kits can be recommended. Defaults to False.

    Returns:
        pd.DataFrame: At most `top` products, best first, with the columns "products", "count",
            "mean", "score", "topic_reviews" and "times_average".
    """
    column = f"cluster_{cluster}"
    lift = reviews.groupby("products")[column].mean() / reviews[column].mean()
    skin_reviews = reviews[reviews["skin_type"] == skin_type]
    topic_reviews = skin_reviews.groupby("products")[column].sum()

    focused = lift[lift >= min_lift].index
    enough = topic_reviews[topic_reviews >= min_reviews].index
    candidates = focused.intersection(enough)

    table = rate_products(reviews, skin_type, candidates, top, k, include_kits)
    table["topic_reviews"] = table["products"].map(topic_reviews)
    table["times_average"] = table["products"].map(lift).round(2)
    return table


def recommend_v3(reviews, skin_type, vector, knn_model, knn_products, knn_texts=None, top=3,
                 n_neighbors=1000, min_neighbors=10, k=20, include_kits=False, n_reviews=1,
                 knn_ratings=None, min_review_rating=4):
    """V3: recommend the products most discussed by the reviews closest to the user's sentence.

    The sentence must already have passed the KMeans guard (`sentence_cluster` status "ok").
    The neighbours CHOOSE the products (at least min_neighbors of them about the product),
    then `rate_products` rates them on all their reviews from this skin type.

    Args:
        reviews (pd.DataFrame): One row per review, with "products", "skin_type", "rating" and "influenster".
        skin_type (str): "oily", "dry", "combination" or "normal".
        vector (np.ndarray): Sentence vector of shape (1, n), built EXACTLY like the vectors
            the kNN model was fitted on.
        knn_model (NearestNeighbors): Fitted kNN model for this skin type.
        knn_products (np.ndarray): Product key of each review the kNN model was fitted on, same order.
        knn_texts (np.ndarray, optional): Raw text of each review, same order. If given, the closest
            reviews of each recommended product are returned, in full. Defaults to None.
        top (int, optional): Number of products returned. Defaults to 3.
        n_neighbors (int, optional): Number of closest reviews looked at. Defaults to 1000.
        min_neighbors (int, optional): Minimum number of neighbours about a product. Defaults to 10.
        k (int, optional): Number of "average" reviews added to each product. Defaults to 20.
        include_kits (bool, optional): If True, sets and kits can be recommended. Defaults to False.
        n_reviews (int, optional): Number of closest reviews returned per product. Defaults to 1.
        knn_ratings (np.ndarray, optional): Rating of each review, same order. If given, only reviews
            rated at least min_review_rating are shown (a close review can say "too greasy for me").
            Defaults to None.
        min_review_rating (int, optional): Minimum rating of a shown review. Defaults to 4.

    Returns:
        pd.DataFrame: At most `top` products, best first, with the columns "products", "count",
            "mean", "score", "neighbors" (how many of the closest reviews talk about it)
            and, if knn_texts is given, "closest_reviews" (list of its reviews closest
            to the sentence, raw text, closest first).
    """
    distances, indices = knn_model.kneighbors(vector, n_neighbors=n_neighbors)
    neighbor_counts = pd.Series(knn_products[indices[0]]).value_counts()
    candidates = neighbor_counts[neighbor_counts >= min_neighbors].index

    table = rate_products(reviews, skin_type, candidates, top, k, include_kits)
    table["neighbors"] = table["products"].map(neighbor_counts)

    # Neighbours come closest first: the first ones met for a product are its closest reviews
    if knn_texts is not None:
        closest_reviews = {}
        for index in indices[0]:
            if knn_ratings is not None and knn_ratings[index] < min_review_rating:
                continue
            product = knn_products[index]
            if product not in closest_reviews:
                closest_reviews[product] = []
            if len(closest_reviews[product]) < n_reviews:
                closest_reviews[product].append(knn_texts[index])
        table["closest_reviews"] = table["products"].map(closest_reviews)
    return table
