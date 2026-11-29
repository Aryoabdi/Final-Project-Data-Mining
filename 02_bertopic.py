"""
02_bertopic.py
Pipeline Pemodelan Topik BERTopic untuk Percakapan Publik Program MBG di Twitter/X.

Menggunakan `data_tweet_mbg_preprocessed_v2.csv`:
- `clean_text`        -> input embedding (`paraphrase-multilingual-MiniLM-L12-v2`)
- `clean_text_nostop` -> input representasi kata kunci (c-TF-IDF) dengan stopword domain
"""

import numpy as np
import pandas as pd
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

IN_PATH = "data_tweet_mbg_preprocessed_v2.csv"
OUT_CSV = "hasil_bertopic.csv"
OUT_TOT = "topics_over_time.csv"
OUT_MODEL = "model_bertopic_mbg"

STOP_DOMAIN = [
    "mbg", "makan", "bergizi", "gratis", "program", "siswa", "anak",
    "yang", "dan", "di", "ini", "itu", "untuk", "dengan", "tidak",
]


def main():
    df = pd.read_csv(IN_PATH, parse_dates=["created_at_dt"])
    print(f"Memuat {len(df):,} tweet dari {IN_PATH}")

    # Embedding memakai clean_text (kalimat utuh)
    docs = df["clean_text"].astype(str).tolist()
    embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    embeddings = embedder.encode(docs, show_progress_bar=True)

    # UMAP & HDBSCAN
    umap_model = UMAP(
        n_neighbors=15,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=42,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=30,
        min_samples=10,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )

    topic_model = BERTopic(
        embedding_model=embedder,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        calculate_probabilities=False,
        verbose=True,
    )
    topics, _ = topic_model.fit_transform(docs, embeddings)

    # Kata kunci topik dari clean_text_nostop + stopword domain (tanpa mengubah klaster)
    vectorizer = CountVectorizer(
        ngram_range=(1, 2),
        min_df=5,
        stop_words=STOP_DOMAIN,
    )
    docs_nostop = df["clean_text_nostop"].fillna("").astype(str).tolist()
    topic_model.update_topics(docs_nostop, vectorizer_model=vectorizer)

    df["topic"] = topics
    print("\n--- Informasi Topik (Top 15) ---")
    print(topic_model.get_topic_info().head(15).to_string())
    print("Proporsi outlier (-1):", round((df["topic"] == -1).mean(), 3))

    # Topics over time (per bulan)
    timestamps = df["created_at_dt"].dt.tz_localize(None).tolist()
    tot = topic_model.topics_over_time(docs, timestamps, nr_bins=6)
    tot.to_csv(OUT_TOT, index=False, encoding="utf-8-sig")

    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    np.save("umap_embeddings.npy", topic_model.umap_model.embedding_)
    topic_model.save(OUT_MODEL)
    print(f"\nSelesai. Output: {OUT_CSV}, {OUT_TOT}, umap_embeddings.npy, dan model {OUT_MODEL}/")


if __name__ == "__main__":
    main()
