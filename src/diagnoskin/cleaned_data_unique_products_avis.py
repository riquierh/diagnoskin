import pandas as pd


def nettoyer_avis(fichier_1, fichier_2):
    # Chargement des colonnes utiles des 2 fichiers
    colonnes = ["product_id", "author_id", "rating", "review_text", "skin_type", "product_name", "brand_name"]
    avis = pd.concat([pd.read_parquet(fichier_1, columns=colonnes), pd.read_parquet(fichier_2, columns=colonnes)])

    # Suppression des copies exactes
    avis = avis.drop_duplicates()

    # Clé produit = marque + nom : regroupe les produits enregistrés sous 2 identifiants
    avis["produit"] = avis["brand_name"] + " | " + avis["product_name"]

    # Suppression des avis affichés sous les 2 identifiants d'un même produit
    avis = avis.drop_duplicates(subset=["author_id", "produit", "review_text"])

    return avis
