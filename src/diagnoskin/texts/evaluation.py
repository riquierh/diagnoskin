from diagnoskin.texts.embedding import aspect_words


def similarity_score(model, test_words, topn=20):
    """Score an embedding: share of expected words found among the nearest neighbours of seed words.

    The test list must NOT come from our aspect lexicons (they were built with our Word2Vec,
    so they would favour it): use an independent list (e.g. written by someone else).

    Args:
        model (KeyedVectors): Word vectors to evaluate (`wv`, GloVe...).
        test_words (dict): Seed word -> list of expected neighbours,
            e.g. {"acne": ["pimple", "breakout"]}. Every seed word must be known by the model.
        topn (int, optional): Number of nearest neighbours looked at for each seed. Defaults to 20.

    Returns:
        float: Between 0 and 1, e.g. 0.5 = half of the expected words were found.
    """
    found = 0
    total = 0
    for seed, expected in test_words.items():
        neighbours = [word for word, score in model.most_similar(seed, topn=topn)]
        for word in expected:
            total = total + 1
            if word in neighbours:
                found = found + 1
    return found / total


def specialisation_score(reviews, labels):
    """Score a clustering: do the clusters each focus on some aspects, or do they all look alike?

    For each aspect: % of reviews mentioning it in each cluster, then the standard deviation
    of these % across the clusters (how much the aspect varies from one cluster to another).
    The score is the average of these standard deviations over the aspects.
    The standard deviation uses ALL the clusters, so one odd cluster (e.g. foreign-language reviews)
    cannot decide the score alone, unlike max - min.
    Only compare scores computed with the same number of clusters.

    Args:
        reviews (pd.DataFrame): The reviews that were clustered, with the 13 aspect columns
            (output of `add_aspect_columns`, filtered the same way as the clustering input).
        labels (np.ndarray): The cluster of each review (e.g. `kmeans.labels_`),
            in the same order as the rows of `reviews`.

    Returns:
        float: Average standard deviation in percentage points (higher = more specialised clusters).
    """
    reviews = reviews.copy()
    reviews["cluster"] = labels
    table = reviews.groupby("cluster")[list(aspect_words.keys())].mean() * 100
    return table.std().mean().round(1)
