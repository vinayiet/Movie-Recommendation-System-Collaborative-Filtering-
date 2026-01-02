import numpy as np
import pandas as pd


def rmse(true_ratings: pd.Series, pred_ratings: pd.Series):
    assert len(true_ratings) == len(pred_ratings)
    return np.sqrt(np.mean((true_ratings.values - pred_ratings.values) ** 2))


def precision_at_k(recommended_ids, test_ratings_df: pd.DataFrame, user_id: int, k: int = 10, threshold: float = 4.0):
    # recommended_ids: iterable of movieIds (ordered)
    user_test = test_ratings_df[test_ratings_df["userId"] == user_id]
    if user_test.empty:
        return 0.0
    relevant = set(user_test[user_test["rating"] >= threshold]["movieId"].values)
    if not relevant:
        return 0.0
    recommended_topk = list(recommended_ids)[:k]
    hits = sum(1 for mid in recommended_topk if mid in relevant)
    return hits / k
