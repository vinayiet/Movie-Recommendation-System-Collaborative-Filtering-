# Small MovieLens recommender

This folder contains a small recommender package implemented against the MovieLens `ml-latest-small` dataset.

Files added
- `recommender/` — package with simple item-based CF and content-based baselines, data loaders, eval helpers and a demo runner.
- `requirements.txt` — minimal Python deps (pandas, numpy, scikit-learn).

Quick start

1. Create a virtualenv and install requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run the demo for user 1:

```bash
python3 recommender/demo.py --user 1 --k 10 --data $(pwd)
```
