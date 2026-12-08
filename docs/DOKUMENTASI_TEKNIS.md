# Dokumentasi Teknis — Topic Modeling Program MBG (BERTopic)

Dokumentasi teknis untuk proyek **Identifikasi Topik Percakapan Publik terhadap Program Makan Bergizi Gratis (MBG) di Twitter/X Menggunakan BERTopic**.

---

## 1. Arsitektur & Struktur Repository

```text
Final-Project-Data-Mining/
├── data/
│   ├── raw/data_tweet_mbg_raw.csv              # Dataset mentah (6.229 baris × 15 kolom)
│   └── processed/data_tweet_mbg_preprocessed_v2.csv
├── docs/
│   ├── DOKUMENTASI_TEKNIS.md                   # Spesifikasi teknis, arsitektur & konfigurasi
│   └── DOKUMENTASI_HASIL.md                    # Hasil eksperimen, evaluasi & analisis
├── models/
│   ├── model_bertopic_awal/                    # Model BERTopic awal (28 topik, sebelum reduksi)
│   ├── model_bertopic_mbg/                     # Model BERTopic final tereduksi (12 topik, safetensors)
│   ├── umap_2d.npy                             # Proyeksi UMAP 2D terkomputasi awal (5.013 × 2, ~40 KB)
│   └── umap_embeddings.npy                     # Koordinat UMAP 5D (5.013 × 5)
├── notebooks/
│   ├── 01_preprocessing.ipynb                  # Tahap 1: Preprocessing, EDA & visualisasi inline
│   ├── 02_bertopic.ipynb                       # Tahap 2: Pemodelan awal BERTopic (28 topik non-outlier)
│   ├── 03_evaluasi_analisis.ipynb              # Tahap 3: Evaluasi awal, reduksi topik (28→12), baseline & analisis implikasi
│   └── 04_visualisasi.ipynb                  # Tahap 4: Dashboard 11 visualisasi lengkap (inline & PNG)
├── outputs/
│   ├── figures/                                # Output 11 grafik PNG dari 04_visualisasi.ipynb
│   └── results/
│       ├── hasil_bertopic_awal.csv             # Dataset berlabel topic_awal (sebelum reduksi)
│       ├── evaluasi_reduksi_topik.csv          # Perbandingan metrik model awal vs skenario nr_topics
│       ├── hasil_bertopic.csv                  # Dataset final berlabel topic_awal & topic
│       ├── hierarchical_topics.csv             # Struktur pohon penggabungan hierarkis
│       ├── topics_over_time.csv                # Tren frekuensi topik (6 interval)
│       └── perbandingan_model.csv              # Ringkasan metrik BERTopic vs K-Means vs NMF
├── src/
│   ├── __init__.py
│   ├── config.py                               # Path terpusat, konstanta & hyperparameter
│   ├── dashboard_data.py                       # Loader artefak ringan & ringkasan klaster untuk Streamlit
│   └── text_utils.py                           # Utilitas cleaning teks & stopword Bahasa Indonesia
├── .streamlit/
│   └── config.toml                             # Tema dark obsidian & konfigurasi server Streamlit
├── app.py                                      # Aplikasi dashboard interaktif Streamlit (MBG Pulse)
├── .gitignore
├── README.md
├── requirements.txt                            # Dependensi runtime ringan untuk Streamlit Cloud
└── requirements-notebooks.txt                  # Dependensi lengkap untuk menjalankan notebook 01–04
```

---

## 2. Lingkungan & Dependensi

- **Python**: Diuji pada `Python 3.12.16` (direkomendasikan **Python 3.10–3.12 64-bit** agar wheel `torch`, `hdbscan`, `umap-learn`, dan `gensim` tersedia tanpa kompilasi C++ di Windows/macOS).
- **Pemisahan Dependensi**:
  - `requirements.txt` *(Runtime Dashboard Streamlit — ringan untuk Streamlit Community Cloud)*: `streamlit`, `plotly`, `pandas`, `numpy`, `scikit-learn`, `scipy`, `safetensors`.
  - `requirements-notebooks.txt` *(Pipeline Training Notebook lengkap)*: mewarisi `-r requirements.txt` ditambah `bertopic==0.17.4`, `sentence-transformers==6.3.0`, `umap-learn==0.6.0`, `hdbscan==0.8.44`, `gensim==4.4.0`, `Sastrawi==1.0.1`, `torch==2.15.0`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `ipykernel==7.4.0`, `jupyterlab==4.6.6`, `nbformat==5.11.1`.

---

## 3. Modul Bersama (`src/`)

### `src/config.py`
Menyimpan seluruh konfigurasi terpusat menggunakan `pathlib.Path` (`PROJECT_ROOT = Path(__file__).resolve().parent.parent`):
- **Path Data & Artefak**: `RAW_DATA_PATH`, `PROCESSED_DATA_PATH`, `BERTOPIC_INITIAL_RESULT_PATH`, `BERTOPIC_RESULT_PATH`, `REDUCTION_EVAL_PATH`, `TOPICS_OVER_TIME_PATH`, `HIERARCHICAL_TOPICS_PATH`, `MODEL_COMPARISON_PATH`, `UMAP_EMBEDDINGS_PATH`, `BERTOPIC_INITIAL_MODEL_DIR`, `BERTOPIC_MODEL_DIR`.
- **Konstanta Domain**:
  - `AKUN_MEDIA`: set berisi **18 akun media berita** (`kompascom`, `tribunnews`, `RadioElshinta`, `SINDOnews`, `mediaindonesia`, `Metro_TV`, `inilahdotcom`, `pikiran_rakyat`, `hariankompas`, `officialfgmedia`, `detikcom`, `cnbcindonesia`, `CNNIndonesia`, `antaranews`, `kumparan`, `tempodotco`, `Beritasatu`, `liputan6dotcom`).
  - `STOP_DOMAIN`: **15 kata stopword domain** (`mbg`, `makan`, `bergizi`, `gratis`, `program`, `siswa`, `anak`, `yang`, `dan`, `di`, `ini`, `itu`, `untuk`, `dengan`, `tidak`).
- **Hyperparameter Default**:
  - `EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"`
  - `DEFAULT_MIN_WORDS = 10`
  - `DEFAULT_COSINE_THRESHOLD = 0.90`
  - `TARGET_NR_TOPICS = 13` *(12 topik non-outlier + 1 outlier `-1`)*
  - `REDUCTION_CANDIDATES = [15, 13, 12, 10, "auto"]`
  - `RANDOM_STATE = 42`
- **`ensure_directories()`**: otomatis membuat `data/processed`, `models`, `outputs/results`, dan `outputs/figures` jika belum ada.

### `src/text_utils.py`
- `clean_text(text: str) -> str`: `html.unescape` → normalisasi Unicode `NFKC` → hapus URL (`https?://...`, `www....`), mention (`@\w+`), simbol `#`, prefix `\bRT\b` → lowercasing → pertahankan `[a-z0-9\s]` → rapikan spasi.
- `get_stopwords() -> tuple[set[str], str]`: menggunakan `Sastrawi.StopWordRemover` (**123 stopword**), dengan `FALLBACK_STOPWORDS` jika Sastrawi tidak terpasang.
- `remove_stopwords(text: str, stopwords: set[str]) -> str`: menyaring kata stopword untuk menghasilkan teks representasi kata kunci.

### `src/dashboard_data.py`
- `load_dashboard_bundle() -> DashboardBundle`: memuat seluruh artefak ringan (`hasil_bertopic.csv`, `evaluasi_reduksi_topik.csv`, `hierarchical_topics.csv`, `perbandingan_model.csv`, `topics_over_time.csv`, `models/umap_2d.npy`, `models/model_bertopic_mbg/*`, serta metadata 28 topik awal) tanpa memuat PyTorch atau Sentence-Transformers di runtime.
- `build_topic_summary_table()`, `compute_mds_coords()`, dan `compute_cosine_similarity_matrix()`: menyediakan ringkasan 12 topik, proyeksi *Intertopic Distance Map 2D* (MDS), dan matriks kemiripan kosinus (`28×28`) untuk tampilan interaktif.

---

## 4. Alur Teknis Pipeline Notebook & Deployment Streamlit

### Tahap 1 — `notebooks/01_preprocessing.ipynb`
1. **Metadata & Zona Waktu**: Hapus kolom `location`; konversi `created_at` (UTC) → `created_at_dt` (`Asia/Jakarta`) dan ekstrak `bulan` (`YYYY-MM`).
2. **Deduplikasi & Filter Bahasa**: Drop `full_text` kosong, deduplikasi `id_str` & `full_text` (`keep="first"`), filter `lang` dalam `["in", "id"]`.
3. **Pemisahan Kolom Teks**:
   - `clean_text`: kalimat utuh (dengan stopword) sebagai input *sentence embedding* agar konteks semantik tetap terjaga.
   - `clean_text_nostop`: tanpa stopword Sastrawi sebagai input *c-TF-IDF* dan *baseline* TF-IDF.
4. **Filter Panjang & Near-Duplicate**:
   - Hapus tweet dengan `word_count < 10` untuk menekan risiko noise/outlier (`-1`).
   - Urutkan berdasarkan `created_at_dt` (pertahankan tweet paling awal), hitung `TfidfVectorizer(ngram_range=(1, 2), min_df=1)` + `cosine_similarity`, buang duplikat dengan kemiripan `>= 0.90`.
5. **Penandaan Akun & Output**: Tandai `is_media` dari `AKUN_MEDIA`, simpan ke `data/processed/data_tweet_mbg_preprocessed_v2.csv` (`utf-8-sig`), dan tampilkan **3 grafik EDA inline**.

### Tahap 2 — `notebooks/02_bertopic.ipynb` *(Pemodelan Awal Murni)*
1. **Sentence Embedding**: Encode `clean_text` menggunakan `SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")` → matriks `(5013, 384)`.
2. **Reduksi Dimensi (UMAP 5D)**: `UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42)`. Koordinat `umap_5d` disimpan ke `models/umap_embeddings.npy`.
3. **Clustering (HDBSCAN)**: `HDBSCAN(min_cluster_size=30, min_samples=10, metric="euclidean", cluster_selection_method="eom", prediction_data=True)` menghasilkan **28 topik awal** (`T0`–`T27`) + outlier `-1`.
4. **Representasi c-TF-IDF**: `update_topics(docs_nostop, vectorizer_model=CountVectorizer(ngram_range=(1, 2), min_df=5, stop_words=STOP_DOMAIN))` tanpa mengubah keanggotaan klaster. Label awal disimpan ke `topic_awal`.
5. **Inspeksi & Serialisasi Model Awal**: Menampilkan distribusi 28 topik awal, menyimpan `hasil_bertopic_awal.csv`, `umap_embeddings.npy`, serta model awal berformat `safetensors` ke `models/model_bertopic_awal/`.

### Tahap 3 — `notebooks/03_evaluasi_analisis.ipynb` *(Evaluasi, Reduksi Berbasis Evaluasi, Baseline & Implikasi)*
1. **Evaluasi Tahap 1 — Model Awal (`28` Topik, Sebelum Reduksi)**:
   - Evaluasi kuantitatif: proporsi outlier (`topic == -1`), *Coherence* `c_v` (Gensim `CoherenceModel`, top-10 kata kunci), *Topic Diversity* (proporsi kata kunci unik top-10 di seluruh topik), dan *Silhouette Score* pada ruang UMAP 5D (dokumen non-outlier).
   - Evaluasi diagnostik & kualitatif: `topic_model_awal.hierarchical_topics(docs_nostop)`, dendrogram hierarkis (*average linkage*, *cosine distance*), heatmap matriks kemiripan kosinus (`28×28`), serta inspeksi kata kunci 28 topik awal.
2. **Evaluasi Tahap 2 — Reduksi Topik Berbasis Evaluasi (`28 → 12`)**:
   - Menguji seluruh kandidat `REDUCTION_CANDIDATES = [15, 13, 12, 10, "auto"]` dari salinan bersih model awal, membandingkan *Coherence* `c_v`, *Topic Diversity*, dan *Silhouette Score* (`outputs/results/evaluasi_reduksi_topik.csv`).
   - Menerapkan `reduce_topics(docs_nostop, nr_topics=13)` (`12` topik non-outlier + `1` outlier `-1`), menampilkan peta penggabungan + validasi kualitatif sampel tweet, distribusi topik, grid `3×4` kata kunci c-TF-IDF, dan *Intertopic Distance Map 2D* (MDS), lalu menyimpan model final ke `models/model_bertopic_mbg/`, `hasil_bertopic.csv`, dan `hierarchical_topics.csv`.
3. **Evaluasi Tahap 3 — Pembanding Baseline (`k = 12` topik)**:
   - Matriks TF-IDF dari `TfidfVectorizer(max_features=5000, min_df=5, stop_words=STOP_DOMAIN)`.
   - `KMeans(n_clusters=12, random_state=42, n_init=10)` dan `NMF(n_components=12, random_state=42, max_iter=300)` dibandingkan pada *Coherence* `c_v`, *Topic Diversity*, *Silhouette Score*, dan *Outlier* (`outputs/results/perbandingan_model.csv`).
4. **Analisis Lanjutan & Implikasi Hasil Topik**:
   - *Topics Over Time* (`nr_bins=6`, disimpan ke `outputs/results/topics_over_time.csv`).
   - `pd.crosstab(df["topic"], df["is_media"], normalize="columns")` (Warga vs Media), rata-rata `favorite_count`, `retweet_count`, dan `reply_count` per topik, serta ringkasan implikasi kebijakan Program MBG.

### Tahap 4 — `notebooks/04_visualisasi.ipynb`
1. **Desain Offline & Cepat**: Membaca langsung artefak tersimpan (`data_tweet_mbg_raw.csv`, `data_tweet_mbg_preprocessed_v2.csv`, `hasil_bertopic.csv`, `topics_over_time.csv`, `perbandingan_model.csv`, `umap_embeddings.npy`, `topics.json`, `topic_embeddings.safetensors`) tanpa memuat model PyTorch.
2. **11 Grafik Terpadu (`SAVE_FIGURES = True`)**: Menghasilkan 11 visualisasi inline (`plt.show()`) sekaligus menyimpan PNG `150 DPI` ke `outputs/figures/` (`01_eda_funnel_bulanan.png` s.d. `11_engagement_per_topik.png`).

### Tahap 5 — Deployment Dashboard Interaktif (`app.py` & `.streamlit/config.toml`)
1. **Desain & Arsitektur Ringan**: Dashboard **MBG Pulse** memakai tema gelap *dark glassmorphism* (`#07070D` + aksen violet `#A78BFA`) dengan caching `@st.cache_resource` / `@st.cache_data` dan grafik interaktif **Plotly**.
2. **4 Halaman Sesuai Tujuan Penelitian (*Unsupervised Topic Modeling*)**:
   - **Dashboard**: 4 KPI *sparkline card* (*Total Tweet Bersih*, *Topik Non-Outlier*, *Coherence `c_v`*, *Topic Diversity*), daftar *Topik Prioritas MBG*, *Dinamika Topik Sepanjang Waktu* (mode *Tren Garis* & *Timeline Puncak*), tabel ringkasan 12 klaster, panel *Insight & Implikasi*, serta pencarian tweet instan.
   - **Eksplorasi Topik**: *Intertopic Distance Map 2D* (MDS), peta sebaran 5.013 dokumen (`models/umap_2d.npy`), grafik skor c-TF-IDF per topik, dan penelusuran tweet (filter akun media/warga & kata kunci).
   - **Evaluasi & Reduksi**: *trade-off* eksperimen reduksi (`28 → 12`), heatmap kemiripan kosinus `28×28` + tabel penggabungan hierarkis, serta perbandingan baseline **BERTopic vs K-Means vs NMF**.
   - **Media & Engagement**: perbandingan proporsi Media vs Warga, rata-rata *Likes/Retweet/Reply* per topik, dan heatmap intensitas 12 topik × 6 periode waktu.
3. **Kesiapan Streamlit Community Cloud**: `.gitignore` secara selektif mengizinkan artefak ringan (`~5,5 MB` total) dan `requirements.txt` hanya memuat dependensi runtime ringan agar proses build cepat dan hemat memori.

---

## 5. Kompatibilitas Lintas OS (macOS & Windows) & Reproduksibilitas

- **Path Lintas OS**: Seluruh script & notebook menggunakan `pathlib.Path` dan resolusi root otomatis (`cwd.parent if cwd.name == "notebooks" else cwd`), sehingga aman dijalankan dari root maupun folder `notebooks/` di macOS, Linux, dan Windows.
- **Isolasi Environment**: `.venv/` dan `.vscode/` diabaikan oleh `.gitignore` sehingga konfigurasi interpreter tiap OS tidak saling menimpa saat kolaborasi Git.
- **Panduan Windows**:
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  pip install --upgrade pip
  pip install -r requirements.txt
  python -m ipykernel install --user --name fp-data-mining --display-name "Python 3.12 (FP Data Mining)"
  ```
  *(Jika PowerShell memblokir aktivasi venv, jalankan `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.)*
- **Reproduksibilitas**: `RANDOM_STATE = 42` dikunci pada UMAP, K-Means, NMF, dan MDS. Catatan: saat pertama kali menjalankan `02_bertopic.ipynb`, koneksi internet diperlukan untuk mengunduh `paraphrase-multilingual-MiniLM-L12-v2` dari Hugging Face.