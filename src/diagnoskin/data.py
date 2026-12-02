import pandas as pd

def load_data_csv(drop= True) :
    df1 = pd.read_parquet("~/code/riquierh/diagnoskin/raw_data/data/train-00000-of-00002.parquet")
    df2 = pd.read_parquet("~/code/riquierh/diagnoskin/raw_data/data/train-00001-of-00002.parquet")
    df = pd.concat([df1, df2], ignore_index=True)

    #drop the less important columns
    if drop:
        df = df.drop(columns=["product_id", "author_id", "n_ingredients", "safe",
                 "restricted", "banned", "has_restricted", "dominant_safety",
                 "primary_aspect"])

    return df
