from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import nltk
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')




def preprocessing(cleaned_sentence, remove_stopwords = True, lemmatized = True):

    """Preprocesses a sentence by tokenizing, optionally removing stop words,
    and optionally lemmatizing tokens.

    Args:
        cleaned_sentence (str): Input sentence to be processed.
        remove_stopwords (bool, optional): Whether to filter out English stop
            words (preserving negations such as "not", "no", and "nor").
            Defaults to True.
        lemmatized (bool, optional): Whether to lemmatize tokens sequentially
            as verbs ("v"), nouns ("n"), and adjectives ("a") using WordNet.
            Defaults to True.

    Returns:
        str: Space-joined preprocessed sentence.
    """

    tokenized_sentence = word_tokenize(cleaned_sentence) ## tokenize
    stop_words = set(stopwords.words('english')) - {"not", "no", "nor"} ## define stopwords

    if remove_stopwords :
        tokenized_sentence_cleaned = [ ## remove stopwords
        w for w in tokenized_sentence if not (w in stop_words)
        ]

    lemmatizer = WordNetLemmatizer()

    if lemmatized :
        lemmatized_v = [
           lemmatizer.lemmatize(word, pos = "v")
           for word in tokenized_sentence_cleaned
        ]

        lemmatized_n = [
           lemmatizer.lemmatize(word, pos = "n")
            for word in lemmatized_v
        ]

        lemmatized_a = [
           lemmatizer. lemmatize(word, pos = "a")
           for word in lemmatized_n
        ]



    preprocessed_sentence = ' '.join(word for word in lemmatized_a)

    return preprocessed_sentence
