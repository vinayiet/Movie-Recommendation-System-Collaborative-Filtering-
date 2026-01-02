from flask import Flask, render_template, request
import os
from .data import load_movies, load_ratings, preprocess_movies, build_user_item_matrix
from .cf_item import item_similarity, recommend_items_for_user
from .content import build_item_features, item_similarity_from_features, recommend_content_for_user

app = Flask(__name__, template_folder=os.path.join(os.path.dirname(__file__), 'templates'))

# On startup load data (use full ratings for interactive demo so more users exist)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MOVIES_CSV = os.path.join(BASE_DIR, 'movies.csv')
RATINGS_CSV = os.path.join(BASE_DIR, 'ratings.csv')

movies = load_movies(MOVIES_CSV)
ratings = load_ratings(RATINGS_CSV)
movies_p = preprocess_movies(movies)
# Use full ratings to build the UI matrix (so users are more likely present)
ui = build_user_item_matrix(ratings, fill_value=0.0)

# Precompute content features & similarity
item_feats = build_item_features(movies_p)
content_sim = item_similarity_from_features(item_feats)


@app.route('/')
def index():
    # offer a short sample of users to choose from
    sample_users = list(ui.index[:50])
    return render_template('index.html', sample_users=sample_users)


@app.route('/recommend', methods=['POST'])
def recommend():
    try:
        user_id = int(request.form.get('user_id'))
    except Exception:
        return render_template('error.html', message='Invalid user id')
    k = int(request.form.get('k', 10))

    # Collaborative recommendations
    item_sim = item_similarity(ui)
    try:
        recs_cf = recommend_items_for_user(user_id, ui, item_sim, k=k)
    except Exception as e:
        recs_cf = []

    # Content recommendations
    try:
        recs_content = recommend_content_for_user(user_id, ui, content_sim, k=k)
    except Exception as e:
        recs_content = []

    def to_rows(series_or_obj):
        # series: index=movieId, values=score
        if hasattr(series_or_obj, 'items'):
            items = list(series_or_obj.items())
        else:
            items = []
        rows = []
        for mid, score in items:
            title = movies.loc[movies['movieId'] == mid, 'title'].values
            rows.append({'movieId': int(mid), 'title': title[0] if len(title) > 0 else 'Unknown', 'score': float(score)})
        return rows

    rows_cf = to_rows(recs_cf)
    rows_content = to_rows(recs_content)

    return render_template('results.html', user_id=user_id, rows_cf=rows_cf, rows_content=rows_content)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)
