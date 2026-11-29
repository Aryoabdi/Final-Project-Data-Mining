"""
03_evaluasi_analisis.py
Evaluasi Model BERTopic (Coherence c_v, Silhouette Score pada ruang UMAP, proporsi outlier),
perbandingan dengan model baseline (K-Means & NMF pada TF-IDF), serta analisis tambahan
(Media vs Warga dan Engagement per topik).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bertopic import BERTopic
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

RESULT_CSV = "hasil_bertopic.csv"
UMAP_NPY = "umap_embeddings.npy"
MODEL_DIR = "model_bertopic_mbg"

STOP_DOMAIN = [
    "mbg", "makan", "bergizi", "gratis", "program", "siswa", "anak",
    "yang", "dan", "di", "ini", "itu", "untuk", "dengan", "tidak",
]


def compute_coherence(topic_words_list: list[list[str]], tokens: list[list[str]], dictionary: Dictionary) -> float:
    """Hitung rata-rata Coherence c_v untuk daftar kata kunci tiap topik."""
    valid_topics = []
    for words in topic_words_list:
        single_words = [w for w in words if w in dictionary.token2id]
        if len(single_words) >= 3:
            valid_topics.append(single_words)
    if not valid_topics:
        return float("nan")
    cm = CoherenceModel(
        topics=valid_topics,
        texts=tokens,
        dictionary=dictionary,
        coherence="c_v",
    )
    return float(cm.get_coherence())


def main():
    df = pd.read_csv(RESULT_CSV)
    topic_model = BERTopic.load(MODEL_DIR)

    # 1. Proporsi outlier BERTopic
    outlier_rate = (df["topic"] == -1).mean()
    n_topics = df.loc[df["topic"] != -1, "topic"].nunique()
    print("=== EVALUASI BERTOPIC ===")
    print(f"Jumlah topik (non-outlier) : {n_topics}")
    print(f"Proporsi outlier (-1)      : {outlier_rate:.3f} ({(df['topic'] == -1).sum():,} tweet)")

    # 2. Coherence c_v BERTopic
    docs_nostop = df["clean_text_nostop"].fillna("").astype(str).tolist()
    tokens = [d.split() for d in docs_nostop]
    dictionary = Dictionary(tokens)

    bertopic_words = []
    for t in sorted(set(df["topic"]) - {-1}):
        words = [w for w, _ in topic_model.get_topic(t)][:10]
        bertopic_words.append(words)

    cv_bertopic = compute_coherence(bertopic_words, tokens, dictionary)
    print(f"Coherence c_v (BERTopic)   : {cv_bertopic:.4f}")

    # 3. Silhouette Score pada ruang UMAP (abaikan outlier -1)
    sil_bertopic = float("nan")
    umap_path = Path(UMAP_NPY)
    if umap_path.exists():
        umap_emb = np.load(umap_path)
        mask = (df["topic"] != -1).to_numpy()
        if mask.sum() > n_topics and n_topics >= 2:
            sil_bertopic = float(silhouette_score(umap_emb[mask], df.loc[mask, "topic"]))
            print(f"Silhouette Score (UMAP)    : {sil_bertopic:.4f}")
    else:
        print(f"File {UMAP_NPY} tidak ditemukan; Silhouette Score UMAP dilewati.")

    # 4. Pembanding: K-Means & NMF pada TF-IDF dengan jumlah topik disamakan
    if n_topics >= 2:
        print(f"\n=== PERBANDINGAN MODEL (k = {n_topics} topik) ===")
        tfidf_vec = TfidfVectorizer(max_features=5000, min_df=5, stop_words=STOP_DOMAIN)
        X_tfidf = tfidf_vec.fit_transform(docs_nostop)
        feature_names = np.array(tfidf_vec.get_feature_names_out())

        # K-Means
        km = KMeans(n_clusters=n_topics, random_state=42, n_init=10)
        km_labels = km.fit_predict(X_tfidf)
        km_words = [
            feature_names[km.cluster_centers_[i].argsort()[::-1][:10]].tolist()
            for i in range(n_topics)
        ]
        cv_km = compute_coherence(km_words, tokens, dictionary)
        sil_km = float(silhouette_score(X_tfidf, km_labels))

        # NMF
        nmf = NMF(n_components=n_topics, random_state=42, max_iter=300)
        W = nmf.fit_transform(X_tfidf)
        nmf_labels = W.argmax(axis=1)
        nmf_words = [
            feature_names[nmf.components_[i].argsort()[::-1][:10]].tolist()
            for i in range(n_topics)
        ]
        cv_nmf = compute_coherence(nmf_words, tokens, dictionary)
        sil_nmf = float(silhouette_score(X_tfidf, nmf_labels)) if len(set(nmf_labels)) >= 2 else float("nan")

        comp = pd.DataFrame([
            {"Model": "BERTopic (UMAP + HDBSCAN)", "Jumlah Topik": n_topics, "Coherence c_v": round(cv_bertopic, 4), "Silhouette": round(sil_bertopic, 4), "Outlier": round(outlier_rate, 3)},
            {"Model": "K-Means (TF-IDF)",          "Jumlah Topik": n_topics, "Coherence c_v": round(cv_km, 4),       "Silhouette": round(sil_km, 4),       "Outlier": 0.000},
            {"Model": "NMF (TF-IDF)",              "Jumlah Topik": n_topics, "Coherence c_v": round(cv_nmf, 4),      "Silhouette": round(sil_nmf, 4),      "Outlier": 0.000},
        ])
        print(comp.to_string(index=False))

    # 5. Analisis Media vs Warga
    if "is_media" in df.columns:
        print("\n--- Distribusi Topik: Media vs Warga (proporsi per kolom) ---")
        tab = pd.crosstab(df["topic"], df["is_media"], normalize="columns")
        print(tab.round(3).to_string())

    # 6. Rata-rata Engagement per Topik
    eng_cols = [c for c in ["favorite_count", "retweet_count", "reply_count"] if c in df.columns]
    if eng_cols:
        print("\n--- Rata-rata Engagement per Topik ---")
        eng = df.groupby("topic")[eng_cols].mean()
        print(eng.round(2).to_string())


if __name__ == "__main__":
    main()
