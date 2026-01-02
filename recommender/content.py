"""Content-based recommendations using movie metadata (genres, year).
"""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def build_item_features(movies_df: pd.DataFrame):
    # Expect preprocess_movies output with genre__ columns and year
    feat_cols = [c for c in movies_df.columns if c.startswith("genre__")]
    if "year" in movies_df.columns:
        feat_cols = feat_cols + ["year"]
    feats = movies_df.set_index("movieId")[feat_cols].fillna(0)
    # normalize year
    if "year" in feats.columns:
        feats["year"] = (feats["year"] - feats["year"].mean()) / (feats["year"].std() + 1e-8)
    return feats


def item_similarity_from_features(item_features: pd.DataFrame):
    sim = pd.DataFrame(cosine_similarity(item_features), index=item_features.index, columns=item_features.index)
    return sim


def recommend_content_for_user(user_id: int, user_item_df: pd.DataFrame, item_sim: pd.DataFrame, k: int = 10):
    user_row = user_item_df.loc[user_id]
    rated = user_row[user_row > 0]
    if rated.empty:
        return pd.Series(0, index=user_item_df.columns)
    # score candidate item by similarity to rated items weighted by rating
    numer = item_sim.loc[:, rated.index].dot(rated.values)
    denom = item_sim.loc[:, rated.index].abs().sum(axis=1).replace(0, np.nan)
    scores = (numer / denom).fillna(0)
    scores = scores.reindex(user_item_df.columns)
    scores = scores[user_row == 0]
    return scores.sort_values(ascending=False).head(k)
