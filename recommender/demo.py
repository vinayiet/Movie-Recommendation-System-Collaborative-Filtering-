import argparse
import os
from .data import load_movies, load_ratings, preprocess_movies, build_user_item_matrix, simple_train_test_split
from .cf_item import item_similarity, recommend_items_for_user
from .content import build_item_features, item_similarity_from_features, recommend_content_for_user


def demo(user: int = 1, k: int = 10, base_path: str = "/Users/vinaysharma/Downloads/ml-latest-small"):
    movies_csv = os.path.join(base_path, "movies.csv")
    ratings_csv = os.path.join(base_path, "ratings.csv")
    print("Loading data...")
    movies = load_movies(movies_csv)
    ratings = load_ratings(ratings_csv)
    movies_p = preprocess_movies(movies)
    print("Building user-item matrix...")
    train, test = simple_train_test_split(ratings, test_size=0.2)
    ui = build_user_item_matrix(train, fill_value=0.0)
    # ensure user exists
    if user not in ui.index:
        print(f"User {user} not found in training data.")
        return

    print("Computing item-item similarity (collaborative)...")
    sim = item_similarity(ui)
    recs_cf = recommend_items_for_user(user, ui, sim, k=k)

    # content-based
    print("Building content features and similarity...")
    item_feats = build_item_features(movies_p)
    item_sim = item_similarity_from_features(item_feats)
    recs_content = recommend_content_for_user(user, ui, item_sim, k=k)

    print("Top recommendations (item-based CF):")
    for mid, score in recs_cf.items():
        title = movies.loc[movies["movieId"] == mid, "title"].values
        print(f"{mid}\t{title[0] if len(title)>0 else 'Unknown'}\t{score:.3f}")

    print("\nTop recommendations (content-based):")
    for mid, score in recs_content.items():
        title = movies.loc[movies["movieId"] == mid, "title"].values
        print(f"{mid}\t{title[0] if len(title)>0 else 'Unknown'}\t{score:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--user", type=int, default=1)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--data", type=str, default="/Users/vinaysharma/Downloads/ml-latest-small")
    args = p.parse_args()
    demo(user=args.user, k=args.k, base_path=args.data)
