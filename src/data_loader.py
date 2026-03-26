import pandas as pd
from sklearn.datasets import fetch_california_housing

def load_dataset(save_path="data/dataset.csv"):

    data = fetch_california_housing(as_frame=True)
    df = data.frame

    df.to_csv(save_path, index=False)

    return df
