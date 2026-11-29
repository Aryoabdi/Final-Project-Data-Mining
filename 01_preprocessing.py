"""
01_preprocessing.py
Tahap Preprocessing Data Tweet Program MBG untuk Pemodelan Topik BERTopic.

Perbaikan yang diterapkan (sesuai rancangan metodologi):
1. Near-duplicate removal berbasis kemiripan kosinus TF-IDF (threshold >= 0.90),
   dengan mempertahankan tweet paling awal (berdasarkan waktu WIB).
2. Penandaan akun media (`is_media`) untuk memisahkan berita dan opini warga.
3. Penghapusan tweet terlalu pendek (`word_count < 10`) agar tidak menjadi outlier (-1).
4. Pemisahan fungsi dua kolom teks:
   - `clean_text`        : kalimat utuh untuk embedding BERTopic
   - `clean_text_nostop` : tanpa stopword untuk representasi kata kunci (c-TF-IDF)
5. Pembersihan kolom kosong (`location`) & konversi waktu UTC -> WIB (`Asia/Jakarta`),
   serta penambahan kolom `bulan` (`YYYY-MM`).
6. Filter khusus tweet berbahasa Indonesia (`lang` in `['in', 'id']`).
"""

import argparse
import html
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    HAS_SASTRAWI = True
except ImportError:
    HAS_SASTRAWI = False

RAW_PATH = (
    "Data tweet skripsi program mbg  - data_tweet_raw_combined_belumfix - "
    "Data tweet skripsi program mbg  - data_tweet_raw_combined_belumfix.csv"
)
OUT_PATH = "data_tweet_mbg_preprocessed_v2.csv"

# Daftar awal akun media (wajib diverifikasi manual dari daftar top username)
AKUN_MEDIA = {
    "kompascom", "tribunnews", "RadioElshinta", "SINDOnews", "mediaindonesia",
    "Metro_TV", "inilahdotcom", "pikiran_rakyat", "hariankompas",
    "officialfgmedia", "detikcom", "cnbcindonesia", "CNNIndonesia",
    "antaranews", "kumparan", "tempodotco", "Beritasatu", "liputan6dotcom",
}

# Fallback stopword Bahasa Indonesia jika Sastrawi belum terpasang
FALLBACK_STOPWORDS = {
    "ada", "adalah", "adanya", "adapun", "agak", "agaknya", "agar", "akan",
    "akankah", "akhir", "akhiri", "akhirnya", "aku", "akulah", "amat", "anda",
    "antar", "antara", "antaranya", "apa", "apaan", "apabila", "apakah",
    "apalagi", "atas", "atau", "ataukah", "ataupun", "awal", "awalnya",
    "bagai", "bagaikan", "bagaimana", "bagi", "bagian", "bahkan", "bahwa",
    "baik", "bakal", "balik", "banyak", "bapak", "baru", "bawah", "beberapa",
    "begini", "begitu", "bekerja", "belakang", "belakangan", "belum", "benar",
    "berada", "berakhir", "berapa", "berarti", "berawal", "berbagai", "beri",
    "berikan", "berikut", "berikutnya", "berjumlah", "berkata", "berlalu",
    "berlangsung", "bermaksud", "bermula", "bersama", "bertanya", "besar",
    "betul", "biasa", "biasanya", "bila", "bisa", "boleh", "buat", "bukan",
    "bulan", "cara", "cukup", "cuma", "dahulu", "dalam", "dan", "dapat",
    "dari", "daripada", "datang", "dekat", "demi", "demikian", "dengan",
    "depan", "di", "dia", "diantara", "diberi", "diberikan", "dibuat",
    "didapat", "digunakan", "dikatakan", "diketahui", "dilakukan", "dilihat",
    "dimaksud", "diminta", "dimulai", "dini", "dipastikan", "diperlukan",
    "diri", "dirinya", "disampaikan", "disebut", "disebutkan", "disini",
    "ditambahkan", "ditanya", "ditujukan", "ditunjukkan", "diungkapkan",
    "dong", "dua", "dulu", "empat", "enggak", "entah", "guna", "gunakan",
    "hal", "hampir", "hanya", "hari", "harus", "hendak", "hingga", "ia",
    "ialah", "ibu", "ikut", "ingat", "ingin", "ini", "inilah", "itu", "itulah",
    "jadi", "jangan", "jauh", "jawab", "jelas", "jika", "jikalau", "juga",
    "jumlah", "justru", "kala", "kalau", "kalian", "kami", "kamu", "kan",
    "kapan", "karena", "kasus", "kata", "katanya", "ke", "keadaan", "kecil",
    "kedua", "keduanya", "kelihatan", "keluar", "kembali", "kemudian",
    "kenapa", "kepada", "ketika", "kini", "kira", "kita", "kok", "kurang",
    "lagi", "lah", "lain", "lainnya", "lalu", "lama", "lanjut", "lebih",
    "lewat", "lima", "luar", "macam", "maka", "makin", "malah", "mampu",
    "mana", "masa", "masalah", "masih", "masing", "mau", "maupun",
    "melainkan", "melakukan", "melalui", "melihat", "memang", "memastikan",
    "memberi", "memberikan", "membuat", "memerlukan", "meminta", "mempunyai",
    "memulai", "mendapat", "mendapatkan", "mengapa", "mengatakan",
    "mengenai", "mengetahui", "menggunakan", "mengingat", "mengungkapkan",
    "menjadi", "menjawab", "menjelaskan", "menuju", "menunjukkan", "menurut",
    "menyampaikan", "menyatakan", "menyebutkan", "merasa", "mereka",
    "merupakan", "meski", "meskipun", "minta", "mirip", "misal", "misalnya",
    "mulai", "mungkin", "nah", "naik", "namun", "nanti", "nya", "oleh",
    "pada", "padahal", "pak", "paling", "panjang", "pantas", "para", "pasti",
    "penting", "per", "perlu", "pernah", "pertama", "pihak", "pula", "pun",
    "punya", "rasa", "rasanya", "saat", "saatnya", "saja", "saling", "sama",
    "sambil", "sampai", "sana", "sangat", "satu", "saya", "sebab", "sebagai",
    "sebagaimana", "sebagian", "sebaiknya", "sebaliknya", "sebanyak",
    "sebelum", "sebelumnya", "sebenarnya", "sebuah", "sebut", "secara",
    "sedang", "sedangkan", "sedikit", "segala", "segera", "seharusnya",
    "sehingga", "sejak", "sejumlah", "sekadar", "sekali", "sekaligus",
    "sekarang", "sekitar", "selain", "selalu", "selama", "selanjutnya",
    "seluruh", "semakin", "sementara", "sempat", "semua", "semuanya",
    "sendiri", "seolah", "seorang", "sepanjang", "seperti", "sering",
    "serta", "seseorang", "sesuatu", "sesudah", "setelah", "setiap", "siap",
    "siapa", "sih", "sini", "soal", "soalnya", "suatu", "sudah", "supaya",
    "tadi", "tahu", "tahun", "tak", "tambah", "tampak", "tanpa", "tanya",
    "tapi", "telah", "tempat", "tengah", "tentang", "tentu", "tentunya",
    "tepat", "terakhir", "terdapat", "terdiri", "terhadap", "terjadi",
    "terlalu", "terlihat", "termasuk", "ternyata", "tersebut", "tertentu",
    "terus", "terutama", "tetap", "tetapi", "tiap", "tiba", "tidak", "tiga",
    "tinggi", "toh", "turut", "ujar", "ujarnya", "umum", "ungkap", "untuk",
    "usai", "waktu", "walau", "walaupun", "yaitu", "yakin", "yakni", "yang",
    "nih", "deh", "ya", "yuk",
}


def get_stopwords() -> set[str]:
    """Ambil daftar stopword umum Bahasa Indonesia (utamakan Sastrawi)."""
    if HAS_SASTRAWI:
        return set(StopWordRemoverFactory().get_stop_words())
    return FALLBACK_STOPWORDS


def clean_text(text: str) -> str:
    """Membersihkan teks tweet sambil menjaga struktur kalimat untuk embedding."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)  # URL
    text = re.sub(r"@\w+", " ", text)                    # mention
    text = text.replace("#", " ")                        # hashtag: hapus '#' saja
    text = re.sub(r"\bRT\b", " ", text)                  # prefix RT jika ada
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)             # tanda baca, emoji, simbol
    text = re.sub(r"\s+", " ", text).strip()
    return text


def print_eda_summary(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> None:
    """Mencetak ringkasan Data Understanding (EDA) untuk sinkronisasi dengan laporan."""
    print("\n=== DATA UNDERSTANDING (EDA) ===")
    print(f"Rentang waktu (WIB) : {df_clean['created_at_dt'].min()} s.d. {df_clean['created_at_dt'].max()}")

    if "lang" in df_raw.columns:
        print("\nDistribusi bahasa data mentah (Top 5):")
        print(df_raw["lang"].value_counts(dropna=False).head(5).to_string())

    missing_cols = df_raw.isna().sum()
    missing_cols = missing_cols[missing_cols > 0]
    if not missing_cols.empty:
        print("\nKolom dengan missing values (data mentah):")
        print(missing_cols.to_string())

    print("\nJumlah tweet bersih per bulan:")
    print(df_clean["bulan"].value_counts().sort_index().to_string())

    print("\nStatistik panjang kata (word_count) setelah preprocessing:")
    print(df_clean["word_count"].describe().round(2).to_string())


def run_preprocessing(
    raw_path: Path,
    out_path: Path,
    min_words: int = 10,
    cosine_threshold: float = 0.90,
) -> pd.DataFrame:
    df_raw = pd.read_csv(raw_path)
    df = df_raw.copy()
    print(f"[1] Awal (raw)                            : {len(df):,} baris, {df.shape[1]} kolom")

    # 6. Hapus kolom kosong & konversi waktu UTC -> WIB
    if "location" in df.columns:
        df = df.drop(columns=["location"])
    df["created_at_dt"] = (
        pd.to_datetime(df["created_at"], utc=True, errors="coerce")
        .dt.tz_convert("Asia/Jakarta")
    )
    df["bulan"] = df["created_at_dt"].dt.strftime("%Y-%m")

    # Hapus full_text kosong & duplikat dasar
    df = df.dropna(subset=["full_text"]).copy()
    if "id_str" in df.columns:
        df = df.drop_duplicates(subset="id_str", keep="first")
    print(f"[2] Setelah hapus duplikat id_str         : {len(df):,}")

    df = df.drop_duplicates(subset="full_text", keep="first")
    print(f"[3] Setelah hapus duplikat full_text      : {len(df):,}")

    # Filter khusus bahasa Indonesia ('in' / 'id')
    if "lang" in df.columns:
        df = df[df["lang"].isin(["in", "id"])].copy()
        print(f"[4] Setelah filter bahasa Indonesia       : {len(df):,}")

    # Pembersihan teks
    df["clean_text"] = df["full_text"].apply(clean_text)

    sw_umum = get_stopwords()
    sw_source = "Sastrawi" if HAS_SASTRAWI else "fallback bawaan"
    print(f"    Stopword umum menggunakan             : {sw_source} ({len(sw_umum)} kata)")
    df["clean_text_nostop"] = df["clean_text"].apply(
        lambda t: " ".join(w for w in t.split() if w not in sw_umum)
    )
    df["word_count"] = df["clean_text"].str.split().str.len()

    # 3. Buang tweet terlalu pendek
    sebelum = len(df)
    df = df[df["word_count"] >= min_words].copy()
    print(f"[5] Tweet < {min_words} kata dibuang              : {sebelum - len(df):,} (sisa {len(df):,})")

    # 1. Near-duplicate berbasis kemiripan kosinus (pertahankan yang paling awal)
    df = df.sort_values("created_at_dt").reset_index(drop=True)
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    X = tfidf.fit_transform(df["clean_text"])
    sim = cosine_similarity(X)
    np.fill_diagonal(sim, 0)

    hapus = set()
    sample_pairs = []
    for i in range(len(df)):
        if i in hapus:
            continue
        mirip = np.where(sim[i, i + 1:] >= cosine_threshold)[0] + i + 1
        for j in mirip:
            if len(sample_pairs) < 5:
                sample_pairs.append((i, int(j), float(sim[i, j])))
        hapus.update(mirip.tolist())

    print(f"[6] Near-duplicate dibuang (cos >= {cosine_threshold:.2f}) : {len(hapus):,}")
    df = df.drop(index=list(hapus)).reset_index(drop=True)

    # 2. Penanda akun media
    if "username" in df.columns:
        df["is_media"] = df["username"].isin(AKUN_MEDIA)
        print(f"[7] Akhir                                 : {len(df):,} baris, {df.shape[1]} kolom")
        print(f"    Proporsi akun media                   : {df['is_media'].mean():.3f} ({df['is_media'].sum():,} tweet)")
    else:
        print(f"[7] Akhir                                 : {len(df):,} baris, {df.shape[1]} kolom")

    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\nOutput tersimpan ke: {out_path.resolve()}")

    print_eda_summary(df_raw, df)

    if "username" in df.columns:
        print("\n--- Top 40 Username (untuk verifikasi manual AKUN_MEDIA) ---")
        print(df["username"].value_counts().head(40).to_string())

    return df


def main():
    parser = argparse.ArgumentParser(description="Preprocessing data tweet MBG v2 untuk BERTopic.")
    parser.add_argument("-i", "--input", default=RAW_PATH, help="Path dataset mentah.")
    parser.add_argument("-o", "--output", default=OUT_PATH, help="Path output CSV v2.")
    parser.add_argument("--min-words", type=int, default=10, help="Batas minimal jumlah kata (default: 10).")
    parser.add_argument("--threshold", type=float, default=0.90, help="Threshold cosine similarity near-duplicate (default: 0.90).")
    args = parser.parse_args()

    run_preprocessing(
        raw_path=Path(args.input),
        out_path=Path(args.output),
        min_words=args.min_words,
        cosine_threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
