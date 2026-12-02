
#Imports
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer



#Functions

"""Function to preprocess sentences"""
def preprocessing(cleaned_sentence, stopword_keep = True, lemmatized = True):

    tokenized_sentence = word_tokenize(cleaned_sentence) ## tokenize
    stop_words = set(stopwords.words('english')) ## define stopwords

    if stopword_keep :
        tokenized_sentence_cleaned = [ ## remove stopwords
        w for w in tokenized_sentence if not (w in stop_words)
        ]


    if lemmatized :
        lemmatized_v = [
           WordNetLemmatizer().lemmatize(word, pos = "v")
           for word in tokenized_sentence_cleaned
        ]

        lemmatized_n = [
           WordNetLemmatizer().lemmatize(word, pos = "n")
            for word in lemmatized_v
        ]

        lemmatized_a = [
           WordNetLemmatizer(). lemmatize(word, pos = "a")
           for word in lemmatized_n
        ]



    preprocessed_sentence = ' '.join(word for word in lemmatized_a)

    return preprocessed_sentence
