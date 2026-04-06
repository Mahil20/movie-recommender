"""
Download and preprocess the TMDB 5000 Movie Dataset from Kaggle.
Run this script ONCE before starting the app.

Dataset: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
"""

import subprocess
import sys
import os
import json
import ast
import pandas as pd

DATASET = "tmdb/tmdb-movie-metadata"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
PROCESSED_PATH = os.path.join(DATA_DIR, "movies_processed.csv")


def install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])


def ensure_packages():
    try:
        import kaggle  # noqa
    except ImportError:
        print("Installing kaggle...")
        install("kaggle")
    try:
        import pandas  # noqa
    except ImportError:
        print("Installing pandas...")
        install("pandas")


def download_dataset():
    import kaggle  # noqa — needs KAGGLE_USERNAME & KAGGLE_KEY env vars / ~/.kaggle/kaggle.json
    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"Downloading {DATASET} from Kaggle...")
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(DATASET, path=DATA_DIR, unzip=True)
    print("Download complete!")


def safe_parse_list(text, key="name"):
    """Parse a JSON/Python-literal list-of-dicts and return space-joined names."""
    try:
        items = ast.literal_eval(text)
        return " ".join(d[key] for d in items if key in d)
    except Exception:
        return ""


def safe_parse_cast(text, max_actors=5):
    try:
        items = ast.literal_eval(text)
        return " ".join(d["name"] for d in items[:max_actors] if "name" in d)
    except Exception:
        return ""


def safe_parse_director(text):
    try:
        items = ast.literal_eval(text)
        for d in items:
            if d.get("job") == "Director":
                return d.get("name", "")
    except Exception:
        pass
    return ""


def preprocess():
    movies_path = os.path.join(DATA_DIR, "tmdb_5000_movies.csv")
    credits_path = os.path.join(DATA_DIR, "tmdb_5000_credits.csv")

    if not os.path.exists(movies_path) or not os.path.exists(credits_path):
        raise FileNotFoundError(
            "Dataset files not found! Run download first.\n"
            f"Expected: {movies_path}\n        {credits_path}"
        )

    print("Loading CSVs...")
    movies = pd.read_csv(movies_path)
    credits = pd.read_csv(credits_path)

    # Merge on title
    credits.rename(columns={"movie_id": "id"}, inplace=True)
    df = movies.merge(credits[["id", "cast", "crew"]], on="id", how="left")

    print("Preprocessing features...")
    df["genres_clean"]   = df["genres"].apply(safe_parse_list)
    df["keywords_clean"] = df["keywords"].apply(safe_parse_list)
    df["cast_clean"]     = df["cast"].apply(safe_parse_cast)
    df["director"]       = df["crew"].apply(safe_parse_director)

    # Keep useful columns
    df = df[[
        "id", "title", "release_date", "vote_average", "vote_count",
        "overview", "genres_clean", "keywords_clean", "cast_clean", "director",
        "popularity", "runtime"
    ]].copy()

    # Drop rows with no title or overview
    df.dropna(subset=["title", "overview"], inplace=True)

    # Parse year from release_date
    df["year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year.fillna(0).astype(int)

    # Filter: at least 50 votes & known year
    df = df[(df["vote_count"] >= 50) & (df["year"] > 1900)]

    df.rename(columns={
        "vote_average": "rating",
        "genres_clean": "genres",
        "keywords_clean": "keywords",
        "cast_clean": "cast",
    }, inplace=True)

    # Fill NaNs
    for col in ["genres", "keywords", "cast", "director", "overview"]:
        df[col] = df[col].fillna("")

    df.reset_index(drop=True, inplace=True)
    df.to_csv(PROCESSED_PATH, index=False)
    print(f"Saved {len(df)} movies → {PROCESSED_PATH}")
    return df


if __name__ == "__main__":
    ensure_packages()

    if not os.path.exists(PROCESSED_PATH):
        raw_movies = os.path.join(DATA_DIR, "tmdb_5000_movies.csv")
        if not os.path.exists(raw_movies):
            download_dataset()
        preprocess()
    else:
        print(f"Processed data already exists at {PROCESSED_PATH}")
        print("Delete it and re-run to refresh.")
