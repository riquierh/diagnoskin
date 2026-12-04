import pandas as pd
import string
from diagnoskin.data import load_data_csv


def clean_reviews(reviews, merge_minis=True):
    """Remove duplicated reviews and build one key per product.

    Sephora shows the SAME reviews on the mini and the full-size page of a product
    (e.g. Murad Acne Control: the 2,445 reviews of the mini all appear on the full-size page).
    With merge_minis=True, "Mini" is removed from the name before building the key: the copies
    then have the same author, product and text, and drop_duplicates removes them.

    Args:
        reviews (pd.DataFrame): Raw reviews (output of `load_data_csv`), with the columns
            "author_id", "brand_name", "product_name" and "review_text".
        merge_minis (bool, optional): If True, a mini and its full-size product count as one
            product and their shared reviews are kept once. If False, they stay two products
            and the same reviews are counted twice. Defaults to True.

    Returns:
        pd.DataFrame: The reviews without duplicates, with a new column "products"
            = brand + " | " + product name, e.g. "Murad | Acne Control Clarifying Cleanser".
    """
    # Suppress exact copies
    reviews = reviews.drop_duplicates()

    # Product key = brand + name; without "Mini" if the mini and the full size become one product
    if merge_minis:
        reviews["products"] = reviews["brand_name"] + " | " + reviews["product_name"].str.replace("Mini ", "")
    else:
        reviews["products"] = reviews["brand_name"] + " | " + reviews["product_name"]

    # Suppress the same review shown under 2 products (2 IDs, or mini + full size)
    reviews = reviews.drop_duplicates(subset=["author_id", "products", "review_text"])

    return reviews

"""Function for Cleaning Sentences"""

def format_reviews(sentence,remove_ponc = True):

    #add other punctuations that we need
    string.punctuation = string.punctuation + '“' + "’"

    # Basic cleaning
    sentence = sentence.strip() ## remove whitespaces
    sentence = sentence.lower() ## lowercase
    sentence = ''.join(char for char in sentence if not char.isdigit()) ## remove numbers

    # Advanced cleaning
    if remove_ponc :
        for punctuation in string.punctuation:
            sentence = sentence.replace(punctuation, '') ## remove punctuation


    return sentence
