from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# Words found in almost every review, removed after preprocessing
extra_stopwords = ["skin", "product", "use", "ive", "im", "really", "get", "go", "make", "try"]


def remove_extra_stopwords(text):
    """Remove the extra stopwords from a preprocessed review"""
    return ' '.join(w for w in text.split() if w not in extra_stopwords)


def tfidf_embedding(texts):
    """TF-IDF on single words and word pairs: returns the vectorizer and the matrix"""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.8)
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
