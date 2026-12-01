import pandas as pd
import string
from diagnoskin.load_data_texts import load_data_csv


def clean_reviews(reviews):



    # Suppress exact copies
    reviews = reviews.drop_duplicates()

    # Clé produit = brand + name : groups unique products under 2 IDs les produits enregistrés sous 2 identifiants
    reviews["produit"] = reviews["brand_name"] + " | " + reviews["product_name"]

    # Suppress double reviews under 2 IDs
    reviews = reviews.drop_duplicates(subset=["author_id", "produit", "review_text"])

    return reviews


"""Function for Cleaning Sentences"""

def format_reviews(sentence,remove_ponc = True):

    #add other punctuations that we need
    string.punctuation = string.punctuation + '“'

    # Basic cleaning
    sentence = sentence.strip() ## remove whitespaces
    sentence = sentence.lower() ## lowercase
    sentence = ''.join(char for char in sentence if not char.isdigit()) ## remove numbers

    # Advanced cleaning
    if remove_ponc :
        for punctuation in string.punctuation:
            sentence = sentence.replace(punctuation, '') ## remove punctuation


    return sentence
