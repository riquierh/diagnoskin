
#Imports
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer



#Functions

"""Function to preprocess sentences"""
def preprocessing(cleaned_sentence, remove_stopwords = True, lemmatized = True):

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
