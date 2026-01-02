import os
import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def load_movies(movies_csv_path: str):
    return pd.read_csv(movies_csv_path)


def load_ratings(ratings_csv_path: str):
    return pd.read_csv(ratings_csv_path)


def extract_year(title: str):
    m = re.search(r"\((\d{4})\)$", title.strip())
    return int(m.group(1)) if m else np.nan


def preprocess_movies(movies_df: pd.DataFrame):
    df = movies_df.copy()
    df["year"] = df["title"].apply(extract_year)
    # split genres into one-hot
    df["genres_list"] = df["genres"].fillna("(no genres listed)").apply(lambda s: s.split("|") if s else [])
    genres = sorted({g for lst in df["genres_list"] for g in lst if g})
    for g in genres:
        df[f"genre__{g}"] = df["genres_list"].apply(lambda lst: 1 if g in lst else 0)
    return df


def build_user_item_matrix(ratings_df: pd.DataFrame, fill_value: float = 0.0):
    # returns DataFrame with users as rows and movieIds as columns
    ui = ratings_df.pivot(index="userId", columns="movieId", values="rating")
    return ui.fillna(fill_value)


def simple_train_test_split(ratings_df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    train, test = train_test_split(ratings_df, test_size=test_size, random_state=random_state)
    return train.reset_index(drop=True), test.reset_index(drop=True)
