"""Item-based collaborative filtering (simple, memory-based).
"""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def item_similarity(user_item_df: pd.DataFrame):
    # user_item_df: users x items
    item_user = user_item_df.T.fillna(0.0)
    sim = pd.DataFrame(cosine_similarity(item_user), index=item_user.index, columns=item_user.index)
    return sim


def predict_user_ratings(user_id: int, user_item_df: pd.DataFrame, item_sim: pd.DataFrame):
    # Predict ratings for all items for a single user using weighted sum of similarities
    user_row = user_item_df.loc[user_id]
    rated = user_row[user_row > 0]
    if rated.empty:
        return pd.Series(0, index=user_item_df.columns)

    sims = item_sim
    numer = sims.loc[:, rated.index].dot(rated.values)
    denom = sims.loc[:, rated.index].abs().sum(axis=1).replace(0, np.nan)
    preds = numer / denom
    preds = preds.fillna(0)
    preds = preds.reindex(user_item_df.columns)
    return preds


def recommend_items_for_user(user_id: int, user_item_df: pd.DataFrame, item_sim: pd.DataFrame, k: int = 10):
    preds = predict_user_ratings(user_id, user_item_df, item_sim)
    # Do not recommend already-rated items
    already = user_item_df.loc[user_id]
    preds = preds[already == 0]
    topk = preds.sort_values(ascending=False).head(k)
    return topk
