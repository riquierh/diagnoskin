from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import numpy as np
from gensim.models import Word2Vec


# Words found in almost every review, removed after preprocessing
extra_stopwords = ["skin", "product", "use", "ive", "im", "really", "get", "go", "make", "try"]


def remove_extra_stopwords(text):
    """Remove the extra stopwords (words found in almost every review) from a preprocessed review.

    Args:
        text (str): One preprocessed review, words separated by spaces
            (output of `preprocessing`), e.g. "ive use time love".

    Returns:
        str: The same review without the extra stopwords, e.g. "time love".
    """
    return ' '.join(w for w in text.split() if w not in extra_stopwords)


def tfidf_embedding(texts, ngram_range=(1, 2), min_df=5, max_df=0.8):
    """Turn reviews into a TF-IDF matrix: one row per review, one column per word or word pair.

    Args:
        texts (pd.Series or list of str): The preprocessed reviews, one string per review.
        ngram_range (tuple, optional): Sizes of word groups to keep: (1, 2) keeps single
            words and pairs of words. Defaults to (1, 2).
        min_df (int, optional): Ignore words found in fewer than min_df reviews. Defaults to 5.
        max_df (float, optional): Ignore words found in more than this share of reviews.
            Defaults to 0.8.

    Returns:
        tuple:
            - vectorizer (TfidfVectorizer): The fitted vectorizer (gives the word of each column).
            - X (sparse matrix): Shape (number of reviews, number of words kept).
    """
    vectorizer = TfidfVectorizer(ngram_range=ngram_range, min_df=min_df, max_df=max_df)
    X = vectorizer.fit_transform(texts)
    return vectorizer, X


def lda_topics(X, n_topics=8):
    """Find hidden topics in the reviews with an LDA fitted on the TF-IDF matrix.

    Args:
        X (sparse matrix): The TF-IDF matrix (output of `tfidf_embedding`).
            LDA needs positive numbers only.
        n_topics (int, optional): Number of topics to find. Defaults to 8.

    Returns:
        LatentDirichletAllocation: The fitted LDA model (one topic per row of `components_`).
    """
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
    lda.fit(X)
    return lda


def print_topics(model, vectorizer):
    """Print the 10 most important words of each topic (from the LDA exercise).

    Args:
        model (LatentDirichletAllocation): The fitted LDA (output of `lda_topics`).
        vectorizer (TfidfVectorizer): The fitted vectorizer (output of `tfidf_embedding`),
            used to turn column numbers back into words.

    Returns:
        None: Only prints, e.g. "Topic 0:" then a list of 10 words.
    """
    words = vectorizer.get_feature_names_out()
    for idx, topic in enumerate(model.components_):
        print("Topic %d:" % idx)
        print([words[i] for i in topic.argsort()[:-10 - 1:-1]])


def review_vector(words, wv):
    """Turn ONE review into one vector: the average of the vectors of its known words.

    Args:
        words (list of str): The words of one review, e.g. ["greasy", "smell", "bad"].
        wv (KeyedVectors): Word vectors, i.e. a dictionary word -> vector
            (`word2vec.wv`, or a pre-trained model loaded with `gensim.downloader`).

    Returns:
        np.ndarray: Shape (wv.vector_size,), e.g. (100,). Zeros if no word of the review
            is known by `wv`.
    """
    vectors = [wv[w] for w in words if w in wv]
    if len(vectors) == 0:
        return np.zeros(wv.vector_size)
    return np.mean(vectors, axis=0)


def word2vec_embedding(sentences, vector_size=100, window=5, min_count=5):
    """Train Word2Vec on the reviews, then turn every review into one vector.

    Args:
        sentences (list of list of str): All the reviews, each one split into words,
            e.g. [["time", "love"], ["greasy", "smell", "bad"]].
        vector_size (int, optional): Number of values in each word vector. Defaults to 100.
        window (int, optional): Number of neighbouring words looked at on each side
            during training. Defaults to 5.
        min_count (int, optional): Ignore words seen fewer than min_count times. Defaults to 5.

    Returns:
        tuple:
            - wv (KeyedVectors): The word vectors, e.g. wv["acne"] gives 100 numbers.
            - X (np.ndarray): One vector per review, shape (number of reviews, vector_size),
              in the same order as `sentences`.
    """
    word2vec = Word2Vec(sentences=sentences, vector_size=vector_size, window=window, min_count=min_count)
    wv = word2vec.wv
    X = np.array([review_vector(words, wv) for words in sentences])
    return wv, X


# Aspect lexicons built from Word2Vec neighbours: an aspect = an effect of the product, never a skin type
aspect_words = {
    "acne": ["acne","breakout","oilyacne","blemish","pimple","hormonal","ance","cystic","whitehead","zit","postacne"],
    "greasy_finish": ["greasy","grease","shiny","oiliness","film","residue","matte","dewy","nongreasy"],
    "hydration": ["flaky","flakey","flake","flakiness","scaly","dehydrate","dehydration","crack","rough","patchy","parch","dryness","tightness",
                  "hydrate","hydration","moisture","moisturize","moist","nourish","nourishment","strip","barrier"],
    "softness": ["smooth","soft","silky","supple"],
    "sensitivity": ["irritation","irritate","reaction","react","adverse","discomfort","redness","sting","burn","rosacea",
                    "gentle","harsh","mild","abrasive","nonirritating"],
    "wrinkles": ["wrinkle","line","crow","elasticity","firmness","firm","sag","age","plump"],
    "dark_spots": ["hyperpigmentation","discoloration","pigmentation","hyper","scar","freckle","mark","pih","uneven","sunspot","melasma"],
    "glow": ["glow","glowy","radiant","radiance","bright","brighten","dull","dullness"],
    "pores": ["pore","blackhead","sebum","congestion","bump","retextured","milium"],
    "dark_circles": ["puffy","puffiness","darkness","bag","baggy","circle","depuff","undereye","hood","tire"],
    "smell": ["smell","scent","perfume","odor","fragrance","aroma","overpower","linger","unscented"],
    "texture": ["sticky","tacky","stickiness","heavy","thick","thin","waxy","slimy","slippery","lightweight","absorb","soak","sink","weigh","cakey","pilling","creamy"],
    "price": ["expensive","pricey","pricy","cost","cheap","price","buck","overprice","splurge","steep","money","dollar","costly","affordable","inexpensive"],
}


def has_aspect(review_words, lexicon):
    """Check if ONE review talks about one aspect.

    Args:
        review_words (list of str): The words of one review, e.g. ["greasy", "smell", "bad"].
        lexicon (list of str): The words of one aspect, e.g. aspect_words["smell"].

    Returns:
        bool: True if the review contains at least one word of the lexicon, otherwise False.
    """
    for word in review_words:
        if word in lexicon:
            return True
    return False


def add_aspect_columns(reviews, sentences):
    """Add one True/False column per aspect to the reviews table.

    A review can talk about several aspects, so several columns can be True on the same row.

    Args:
        reviews (pd.DataFrame): The reviews table, one row per review (e.g. `sample`).
        sentences (list of list of str): The same reviews split into words,
            in the SAME order as the rows of `reviews`.

    Returns:
        pd.DataFrame: The same table with 13 new columns (one per key of `aspect_words`).
    """
    for aspect, lexicon in aspect_words.items():
        reviews[aspect] = [has_aspect(review_words, lexicon) for review_words in sentences]
    return reviews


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

    For each aspect: % of reviews mentioning it in the cluster where it is the most present,
    minus % in the cluster where it is the least present. The score is the average of these gaps.
    Only compare scores computed with the same number of clusters.

    Args:
        reviews (pd.DataFrame): The reviews that were clustered, with the 13 aspect columns
            (output of `add_aspect_columns`, filtered the same way as the clustering input).
        labels (np.ndarray): The cluster of each review (e.g. `kmeans.labels_`),
            in the same order as the rows of `reviews`.

    Returns:
        float: Average gap in percentage points (higher = more specialised clusters).
    """
    reviews = reviews.copy()
    reviews["cluster"] = labels
    table = reviews.groupby("cluster")[list(aspect_words.keys())].mean() * 100
    return (table.max() - table.min()).mean().round(1)
