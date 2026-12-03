from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import numpy as np
from gensim.models import Word2Vec


# Words found in almost every review, removed after preprocessing
extra_stopwords = ["skin", "product", "use", "ive", "im", "really", "get", "go", "make", "try"]


def remove_extra_stopwords(text):
    """Remove the extra stopwords from a preprocessed review"""
    return ' '.join(w for w in text.split() if w not in extra_stopwords)


def tfidf_embedding(texts, ngram_range=(1, 2), min_df=5, max_df=0.8):
    """TF-IDF on single words and word pairs: returns the vectorizer and the matrix"""
    vectorizer = TfidfVectorizer(ngram_range=ngram_range, min_df=min_df, max_df=max_df)
    X = vectorizer.fit_transform(texts)
    return vectorizer, X


def lda_topics(X, n_topics=8):
    """Fit an LDA on the TF-IDF matrix to find topics in the reviews"""
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
    lda.fit(X)
    return lda


def print_topics(model, vectorizer):
    """Print the top 10 words of each topic (from the LDA exercise)"""
    words = vectorizer.get_feature_names_out()
    for idx, topic in enumerate(model.components_):
        print("Topic %d:" % idx)
        print([words[i] for i in topic.argsort()[:-10 - 1:-1]])


def review_vector(words, wv):
    """One vector per review: the average of its known word vectors (zeros if none)"""
    vectors = [wv[w] for w in words if w in wv]
    if len(vectors) == 0:
        return np.zeros(wv.vector_size)
    return np.mean(vectors, axis=0)


def word2vec_embedding(sentences, vector_size=100, window=5, min_count=5):
    """Train Word2Vec once, then one vector per review: returns the word vectors and the matrix"""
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
    """True if the review contains at least one word of the aspect lexicon"""
    for word in review_words:
        if word in lexicon:
            return True
    return False


def add_aspect_columns(reviews, sentences):
    """Add one True/False column per aspect (a review can talk about several aspects)"""
    for aspect, words in aspect_words.items():
        reviews[aspect] = [has_aspect(review_words, words) for review_words in sentences]
    return reviews
