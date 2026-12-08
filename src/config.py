"""Konfigurasi terpusat untuk path dataset, model, output, dan hyperparameter pipeline."""

from pathlib import Path

# Akar proyek (Final-Project-Data-Mining/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Direktori data
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Direktori model & output
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

# File input & output utama
RAW_DATA_PATH = DATA_RAW_DIR / "data_tweet_mbg_raw.csv"
PROCESSED_DATA_PATH = DATA_PROCESSED_DIR / "data_tweet_mbg_preprocessed_v2.csv"
BERTOPIC_INITIAL_RESULT_PATH = RESULTS_DIR / "hasil_bertopic_awal.csv"
BERTOPIC_RESULT_PATH = RESULTS_DIR / "hasil_bertopic.csv"
TOPICS_OVER_TIME_PATH = RESULTS_DIR / "topics_over_time.csv"
HIERARCHICAL_TOPICS_PATH = RESULTS_DIR / "hierarchical_topics.csv"
REDUCTION_EVAL_PATH = RESULTS_DIR / "evaluasi_reduksi_topik.csv"
MODEL_COMPARISON_PATH = RESULTS_DIR / "perbandingan_model.csv"
UMAP_EMBEDDINGS_PATH = MODELS_DIR / "umap_embeddings.npy"
BERTOPIC_INITIAL_MODEL_DIR = MODELS_DIR / "model_bertopic_awal"
BERTOPIC_MODEL_DIR = MODELS_DIR / "model_bertopic_mbg"

# Daftar awal akun media untuk memisahkan berita dan opini warga
AKUN_MEDIA = {
    "kompascom", "tribunnews", "RadioElshinta", "SINDOnews", "mediaindonesia",
    "Metro_TV", "inilahdotcom", "pikiran_rakyat", "hariankompas",
    "officialfgmedia", "detikcom", "cnbcindonesia", "CNNIndonesia",
    "antaranews", "kumparan", "tempodotco", "Beritasatu", "liputan6dotcom",
}

# Stopword spesifik domain program MBG untuk representasi kata kunci (c-TF-IDF & TF-IDF)
STOP_DOMAIN = [
    "mbg", "makan", "bergizi", "gratis", "program", "siswa", "anak",
    "yang", "dan", "di", "ini", "itu", "untuk", "dengan", "tidak",
]

# Konfigurasi model & hyperparameter default
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_MIN_WORDS = 10
DEFAULT_COSINE_THRESHOLD = 0.90
TARGET_NR_TOPICS = 13  # 12 topik non-outlier + 1 outlier (-1)
REDUCTION_CANDIDATES = [15, 13, 12, 10, "auto"]
RANDOM_STATE = 42


def ensure_directories() -> None:
    """Pastikan seluruh direktori output dan model tersedia sebelum menyimpan artefak."""
    for directory in (DATA_PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
