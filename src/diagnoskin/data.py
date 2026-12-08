import pandas as pd
from diagnoskin.cloud_utils import download_blob_recursive
import os

def load_data_csv(drop= True) :
    df1 = pd.read_parquet("~/code/riquierh/diagnoskin/raw_data/data/train-00000-of-00002.parquet")
    df2 = pd.read_parquet("~/code/riquierh/diagnoskin/raw_data/data/train-00001-of-00002.parquet")
    df = pd.concat([df1, df2], ignore_index=True)

    #drop the less important columns
    if drop:
        df = df.drop(columns=["n_ingredients", "safe",
                 "restricted", "banned", "has_restricted", "dominant_safety",
                 "primary_aspect"])
    
    return df


def download_all_data() :
    project_folder_path = os.path.expanduser("~/code/riquierh/diagnoskin/")

    if not os.path.exists(project_folder_path) :
        print(f"make sure that your project folder exists : {project_folder_path}")
        exit()

    raw_data_path = os.path.join(project_folder_path,"raw_data")

    if os.path.exists(raw_data_path) :
        print("your data_folder already exists, please check it , we will do nothing now")
        print("if you want redownload the data, please delete the raw_data folder")
        return True

    download_blob_recursive(prefix = "raw_data/",output_folder=project_folder_path)
    return True

if __name__ == "__main__":
    download_all_data()
