import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from diagnoskin.texts.cleaning import format_reviews, is_kit
from diagnoskin.texts.preprocessing import preprocessing
from diagnoskin.texts.embedding import remove_extra_stopwords


PRODUCT_TYPES = {
    "cream": ["Cream", "Moisturizer"],
    "moisturizer": ["Moisturizer", "Cream", "Lotion"],
    "serum": ["Serum"],
    "cleanser": ["Cleanser", "Wash"],
    "toner": ["Toner"],
    "sunscreen": ["SPF", "Sunscreen"],
    "mask": ["Mask"],
    "oil": ["Oil"],
}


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

    A sentence is "off topic" if none of its words is known by the Word2Vec (25,393 words learned
    from the reviews, e.g. "asdf qwerty"). A sentence that lands in a noise cluster (price, smell,
    packaging, "I want a pizza"...) is "not a skin concern". Everything else goes to the
    neighbours: "I am so tired" is accepted and finds reviews about tired eyes.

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
    known_words = [word for word in words if word in wv and word in checkpoint["idf"]]
    if len(known_words) == 0:
        return {"status": "off topic", "cluster": None, "name": None}
    vector = sentence_vector(words, wv, checkpoint["idf"])
    vector = normalize(vector.reshape(1, -1)).astype(np.float32)
    cluster = int(checkpoint["kmeans"].predict(vector)[0])
    if cluster in checkpoint["noise"]:
        return {"status": "not a skin concern", "cluster": cluster, "name": None}
    return {"status": "ok", "cluster": cluster, "name": checkpoint["names"][cluster]}


def filter_product_type(candidates, sentence):
    """Keep only the products of the type named in the user's sentence.

    The product type is read from the product name (e.g. "Eye Cream", "Serum"), because
    the sentence vector cannot tell "face cream" from "eye cream": "face" is in almost every
    review, so its weight is close to zero. Eye products are removed unless the sentence
    talks about the eyes.

    Args:
        candidates (list): Product keys, e.g. "CLINIQUE | Moisture Surge Face Cream".
        sentence (str): The raw user sentence, e.g. "I want a face cream".

    Returns:
        list: The candidates of the asked type, or all the candidates if the
            sentence names no product type.
    """
    words = []
    for word in sentence.lower().split():
        word = word.strip(".,!?")
        if word.endswith("s") and word[:-1] in PRODUCT_TYPES:
            word = word[:-1]
        words.append(word)
    wanted = []
    for word in words:
        if word in PRODUCT_TYPES:
            wanted = wanted + PRODUCT_TYPES[word]
    if len(wanted) == 0:
        return list(candidates)
    eyes_asked = "eye" in words or "eyes" in words
    kept = []
    for product in candidates:
        name = product.split(" | ")[-1]
        if "Eye" in name and not eyes_asked:
            continue
        for product_word in wanted:
            if product_word in name:
                kept.append(product)
                break
    return kept


def rate_products(reviews, skin_type, candidates, top=3, k=20, include_kits=False, min_rating=0):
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
        min_rating (float, optional): Products whose average rating for this skin type is below
            this value are never returned (about 17% of products are below 4). Defaults to 0.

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
    table = table[table["mean"] >= min_rating]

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
                 knn_ratings=None, min_review_rating=4, sentence=None, min_product_rating=4,
                 min_mean_similarity=0.45):
    """V3: recommend the products most discussed by the reviews closest to the user's sentence.

    The sentence must already have passed the KMeans guard (`sentence_cluster` status "ok").
    The neighbours CHOOSE the products (at least min_neighbors of them about the product,
    of the product type named in the sentence), then `rate_products` rates them on all their
    reviews from this skin type and drops those rated below min_product_rating.
    If the neighbours are too far from the sentence on average (e.g. "who won the football
    match": 0.37, against 0.48 or more for skin sentences), nothing is recommended.
    The cosine similarity (1 = same meaning, 0 = unrelated) shows how close the reviews are
    to the sentence; compare it only within one query.

    Args:
        reviews (pd.DataFrame): One row per review, with "products", "skin_type", "rating" and "influenster".
        skin_type (str): "oily", "dry", "combination" or "normal".
        vector (np.ndarray): Sentence vector of shape (1, n), built EXACTLY like the vectors
            the kNN model was fitted on.
        knn_model (NearestNeighbors): Fitted cosine kNN model for this skin type.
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
        sentence (str, optional): Raw user sentence. If given, only the product type it names
            is kept (`filter_product_type`). Defaults to None.
        min_product_rating (float, optional): Minimum average rating of a recommended product
            for this skin type. Defaults to 4.
        min_mean_similarity (float, optional): Minimum average similarity of the n_neighbors
            closest reviews; below it, the sentence is too far from every review. Defaults to 0.45.

    Returns:
        pd.DataFrame: Empty if the neighbours are too far from the sentence. Otherwise, at most
            `top` products, best first, with the columns "products", "count",
            "mean", "score", "neighbors" (how many of the closest reviews talk about it),
            "best_similarity" (its closest review), "mean_similarity" (all its neighbours)
            and, if knn_texts is given, "closest_reviews" (raw text, closest first, empty list
            if none is positive) and "closest_similarities" (similarity of each shown review).
    """
    distances, indices = knn_model.kneighbors(vector, n_neighbors=n_neighbors)
    # float64, so that rounding gives 0.708 and not 0.7080000042915344 in the JSON
    similarities = (1 - distances[0]).astype(float)
    if similarities.mean() < min_mean_similarity:
        return pd.DataFrame()
    neighbor_products = pd.Series(knn_products[indices[0]])
    neighbor_counts = neighbor_products.value_counts()
    candidates = neighbor_counts[neighbor_counts >= min_neighbors].index
    if sentence is not None:
        candidates = filter_product_type(candidates, sentence)

    table = rate_products(reviews, skin_type, candidates, top, k, include_kits, min_product_rating)
    table["neighbors"] = table["products"].map(neighbor_counts)

    similarity_table = pd.DataFrame({"products": neighbor_products, "similarity": similarities})
    best_similarity = similarity_table.groupby("products")["similarity"].max()
    mean_similarity = similarity_table.groupby("products")["similarity"].mean()
    table["best_similarity"] = table["products"].map(best_similarity).round(3)
    table["mean_similarity"] = table["products"].map(mean_similarity).round(3)

    # Neighbours come closest first: the first ones met for a product are its closest reviews
    if knn_texts is not None:
        closest_reviews = {}
        closest_similarities = {}
        for position, index in enumerate(indices[0]):
            if knn_ratings is not None and knn_ratings[index] < min_review_rating:
                continue
            product = knn_products[index]
            if product not in closest_reviews:
                closest_reviews[product] = []
                closest_similarities[product] = []
            if len(closest_reviews[product]) < n_reviews:
                closest_reviews[product].append(knn_texts[index])
                closest_similarities[product].append(round(float(similarities[position]), 3))
        # An empty list, not NaN, when a product has no positive review among its neighbours (NaN breaks the JSON)
        table["closest_reviews"] = [closest_reviews.get(product, []) for product in table["products"]]
        table["closest_similarities"] = [closest_similarities.get(product, []) for product in table["products"]]
    return table
