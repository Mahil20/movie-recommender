import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
PROCESSED_PATH = os.path.join(DATA_DIR, "movies_processed.csv")

# Emoji poster fallback by genre
GENRE_EMOJI = {
    "action": "💥", "adventure": "🗺️", "animation": "🎨",
    "comedy": "😂", "crime": "🔫", "documentary": "🎥",
    "drama": "🎭", "fantasy": "🧙", "horror": "😱",
    "music": "🎵", "mystery": "🔍", "romance": "❤️",
    "science fiction": "🚀", "sci-fi": "🚀", "thriller": "⚡",
    "war": "⚔️", "western": "🤠",
}


def get_emoji(genres_str):
    g = genres_str.lower()
    for key, emoji in GENRE_EMOJI.items():
        if key in g:
            return emoji
    return "🎬"


def build_feature_string(row):
    return " ".join([
        (row.get("genres", "") + " ") * 3,
        (row.get("keywords", "") + " ") * 2,
        row.get("overview", ""),
        (row.get("cast", "") + " ") * 2,
        (row.get("director", "") + " ") * 3,
    ]).lower()


class MovieRecommender:
    def __init__(self):
        self.df = self._load_data()
        self._build_index()

    def _load_data(self):
        if os.path.exists(PROCESSED_PATH):
            print(f"[Recommender] Loading Kaggle dataset from {PROCESSED_PATH}")
            df = pd.read_csv(PROCESSED_PATH)
        else:
            print("[Recommender] Kaggle dataset not found — using built-in sample data")
            from movies_data import MOVIES
            df = pd.DataFrame(MOVIES)

        for col in ["genres", "keywords", "cast", "director", "overview"]:
            if col not in df.columns:
                df[col] = ""
            df[col] = df[col].fillna("")

        df["poster"] = df.apply(
            lambda r: r.get("poster", get_emoji(r["genres"])) if "poster" in df.columns else get_emoji(r["genres"]),
            axis=1
        )
        if "poster_url" not in df.columns:
            df["poster_url"] = ""
        df["rating"] = pd.to_numeric(df.get("rating", 0), errors="coerce").fillna(0).round(1)
        df["year"] = pd.to_numeric(df.get("year", 0), errors="coerce").fillna(0).astype(int)
        df.reset_index(drop=True, inplace=True)
        return df

    def _build_index(self):
        print(f"[Recommender] Building TF-IDF index on {len(self.df)} movies…")
        corpus = self.df.apply(build_feature_string, axis=1).tolist()
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=20000)
        tfidf_matrix = vectorizer.fit_transform(corpus)
        self.sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
        print("[Recommender] Index ready ✓")

    def get_movie_detail(self, title):
        matches = self.df[self.df["title"].str.lower() == title.lower()]
        if matches.empty:
            return None
        row = matches.iloc[0]
        return {
            "title": row["title"],
            "year": int(row["year"]),
            "genres": row["genres"],
            "rating": float(row["rating"]),
            "poster": row["poster"],
            "poster_url": str(row.get("poster_url", "")),
            "overview": str(row.get("overview", "")),
            "director": str(row.get("director", "")),
            "cast": str(row.get("cast", "")),
        }

    def get_recommendations(self, title, top_n=8):
        matches = self.df[self.df["title"].str.lower() == title.lower()]
        if matches.empty:
            return []
        idx = matches.index[0]
        scores = list(enumerate(self.sim_matrix[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        scores = [s for s in scores if s[0] != idx][:top_n]

        results = []
        for i, score in scores:
            row = self.df.iloc[i]
            overview = str(row.get("overview", ""))
            results.append({
                "title": row["title"],
                "year": int(row["year"]),
                "genres": row["genres"],
                "rating": float(row["rating"]),
                "poster": row["poster"],
                "poster_url": str(row.get("poster_url", "")),
                "overview": overview[:150] + ("…" if len(overview) > 150 else ""),
                "director": str(row.get("director", "")),
                "cast": str(row.get("cast", "")),
                "score": round(float(score) * 100, 1),
            })
        return results

    def search(self, query, limit=10):
        q = query.lower().strip()
        if not q:
            return []
        mask = self.df["title"].str.lower().str.contains(q, na=False, regex=False)
        hits = self.df[mask].head(limit)
        return [
            {
                "title": r["title"],
                "year": int(r["year"]),
                "poster": r["poster"],
                "poster_url": str(r.get("poster_url", "")),
            }
            for _, r in hits.iterrows()
        ]

    def get_all_titles(self):
        return [
            {"title": r["title"], "year": int(r["year"]), "poster": r["poster"]}
            for _, r in self.df.iterrows()
        ]

    def get_featured(self, n=6):
        top = self.df.nlargest(n, "rating")
        return [
            {
                "title": r["title"], "year": int(r["year"]),
                "genres": r["genres"], "rating": float(r["rating"]),
                "poster": r["poster"],
                "poster_url": str(r.get("poster_url", "")),
                "overview": str(r.get("overview", ""))[:120] + "…",
            }
            for _, r in top.iterrows()
        ]


# Singleton — built once at import time
recommender = MovieRecommender()
