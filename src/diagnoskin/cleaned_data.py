import pandas as pd

from diagnoskin.data import load_data_csv


def nettoyer_avis(avis):



    # Suppression des copies exactes
    avis = avis.drop_duplicates()

    # Clé produit = marque + nom : regroupe les produits enregistrés sous 2 identifiants
    avis["produit"] = avis["brand_name"] + " | " + avis["product_name"]

    # Suppression des avis affichés sous les 2 identifiants d'un même produit
    avis = avis.drop_duplicates(subset=["author_id", "produit", "review_text"])

    return avis
