import pandas as pd
from diagnoskin.data import load_data_csv
import string


def nettoyer_avis(avis):



    # Suppression des copies exactes
    avis = avis.drop_duplicates()

    # Clé produit = marque + nom : regroupe les produits enregistrés sous 2 identifiants
    avis["produit"] = avis["brand_name"] + " | " + avis["product_name"]

    # Suppression des avis affichés sous les 2 identifiants d'un même produit
    avis = avis.drop_duplicates(subset=["author_id", "produit", "review_text"])

    return avis


"""Function for Cleaning Sentences"""

def clean_sentence(sentence,remove_ponc = True):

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
