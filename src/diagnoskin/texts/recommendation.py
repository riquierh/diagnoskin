import pandas as pd
from diagnoskin.texts.cleaning import remove_kits


def top_products(reviews, skin_type, aspect, min_reviews=5, top=5, k=20, min_lift=2):
    """Rank the products for one skin type and one concern, from the reviews only.

    1. Keep only products bought FOR this aspect: their reviews mention it at least
       min_lift times more than the average review.
    2. Keep the reviews written by this skin type that mention the aspect.
    3. Rank products with a corrected score: each product gets k extra "average" reviews,
       so a product with few reviews cannot beat a product with many good reviews.

    Args:
        reviews (pd.DataFrame): One row per review, with the columns "products", "skin_type",
            "rating" and the 13 aspect columns (output of `add_aspect_columns`).
        skin_type (str): "oily", "dry", "combination", "normal" or "unknown".
        aspect (str): One key of `aspect_words`, e.g. "acne".
        min_reviews (int, optional): Minimum number of selected reviews per product. Defaults to 5.
        top (int, optional): Number of products returned. Defaults to 5.
        k (int, optional): Number of "average" reviews added to each product. Defaults to 20.
        min_lift (float, optional): How many times more than average a product's reviews
            must mention the aspect. Defaults to 2.

    Returns:
        pd.DataFrame: One row per product, best first, with the columns "count" (selected reviews),
            "mean" (average rating), "score" (corrected score) and "times_average".
    """
    lift = reviews.groupby("products")[aspect].mean() / reviews[aspect].mean()
    focused_products = lift[lift >= min_lift].index
    selected = reviews[(reviews["skin_type"] == skin_type) & (reviews[aspect]) & (reviews["products"].isin(focused_products))]
    table = selected.groupby("products")["rating"].agg(["count", "mean"])
    table = table[table["count"] >= min_reviews]
    overall_mean = selected["rating"].mean()
    table["score"] = (table["count"] * table["mean"] + k * overall_mean) / (table["count"] + k)
    table["times_average"] = lift[table.index]
    return table.sort_values("score", ascending=False).head(top).round(2)


def recommend(reviews, skin_type, aspects, top=3, include_kits=False):
    """Recommend the top products for one skin type and one or several aspects.

    0. If include_kits is False, remove the sets and kits (`remove_kits`).
    1. Rank the products for each aspect with `top_products` (2 spare products per aspect).
    2. Take the products in turns: the best of each aspect first, then the second best, etc.,
       so one aspect with better ratings cannot take all the places.
    3. Keep each product once, and remove products listed under 2 names
       (same number of reviews and same average rating).

    Args:
        reviews (pd.DataFrame): One row per review, with "products", "skin_type", "rating"
            and the 13 aspect columns (output of `add_aspect_columns`).
        skin_type (str): "oily", "dry", "combination", "normal" or "unknown".
        aspects (list): Keys of `aspect_words` found in the user's sentence, e.g. ["acne", "pores"].
        top (int, optional): Number of products asked by the user. Defaults to 3.
        include_kits (bool, optional): If True, sets and kits can be recommended
            (e.g. to try a brand). Defaults to False.

    Returns:
        pd.DataFrame: At most `top` products, with the columns "products", "count", "mean",
            "score", "times_average", "aspect" (the aspect that selected the product)
            and "rank" (its place in the ranking of this aspect).
    """
    if not include_kits:
        reviews = remove_kits(reviews)
    tables = []
    for aspect in aspects:
        table = top_products(reviews, skin_type, aspect, min_reviews=10, top=top + 2)
        table["aspect"] = aspect
        table["rank"] = range(1, len(table) + 1)
        tables.append(table)
    result = pd.concat(tables).reset_index()
    result = result.sort_values(["rank", "score"], ascending=[True, False])
    result = result.drop_duplicates(subset="products")
    result = result.drop_duplicates(subset=["count", "mean"])
    return result.head(top).reset_index(drop=True)
