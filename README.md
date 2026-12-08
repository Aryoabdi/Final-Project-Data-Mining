# Identifikasi Topik Percakapan Publik terhadap Program Makan Bergizi Gratis (MBG) di Twitter/X Menggunakan BERTopic

Repository ini berisi kode, modul utilitas, dataset, dan Jupyter Notebook untuk **Final Project Data Mining** dengan task **Cluster Analysis (Topic Modeling)** menggunakan **BERTopic**.

---

## Struktur Folder

```text
Final-Project-Data-Mining/
├── data/
│   ├── raw/
│   │   └── data_tweet_mbg_raw.csv              # Dataset mentah scraping Twitter/X (6.229 baris, 15 kolom)
│   └── processed/
│       └── data_tweet_mbg_preprocessed_v2.csv  # Dataset bersih hasil preprocessing (5.013 baris, 20 kolom)
├── docs/
│   ├── DOKUMENTASI_TEKNIS.md                   # Dokumentasi teknis arsitektur, modul & hyperparameter
│   └── DOKUMENTASI_HASIL.md                    # Dokumentasi hasil preprocessing, 12 topik & evaluasi
├── notebooks/
│   ├── 01_preprocessing.ipynb                  # Pipeline preprocessing, EDA & visualisasi data
│   ├── 02_bertopic.ipynb                       # Pemodelan topik awal BERTopic (28 topik non-outlier)
│   ├── 03_evaluasi_analisis.ipynb              # Evaluasi awal, reduksi topik (28→12), baseline, tren waktu & implikasi
│   └── 04_visualisasi.ipynb                  # Dashboard 11 visualisasi lengkap (inline & ekspor PNG)
├── src/
│   ├── __init__.py
│   ├── config.py                               # Konfigurasi terpusat path, konstanta & hyperparameter
│   ├── dashboard_data.py                       # Loader artefak ringan & ringkasan topik untuk Streamlit
│   └── text_utils.py                           # Fungsi pembersihan teks & stopword Bahasa Indonesia (Sastrawi)
├── models/                                     # Penyimpanan model BERTopic & proyeksi UMAP
├── outputs/
│   ├── results/                                # Output CSV hasil klaster, evaluasi reduksi, tren & perbandingan model
│   └── figures/                                # Output 11 grafik PNG dari 04_visualisasi.ipynb
├── .streamlit/
│   └── config.toml                             # Tema dark obsidian & konfigurasi Streamlit
├── app.py                                      # Dashboard interaktif Streamlit (MBG Pulse)
├── .gitignore
├── README.md
├── requirements.txt                            # Dependensi ringan runtime Streamlit Cloud
└── requirements-notebooks.txt                  # Dependensi lengkap untuk menjalankan Jupyter Notebook
```

---

## Penjelasan File & Modul

| File / Folder | Keterangan |
| --- | --- |
| `data/raw/data_tweet_mbg_raw.csv` | Dataset mentah hasil scraping Twitter/X (semula bernama `Data tweet skripsi program mbg  - data_tweet_raw_combined_belumfix - Data tweet skripsi program mbg  - data_tweet_raw_combined_belumfix.csv`). |
| `data/processed/data_tweet_mbg_preprocessed_v2.csv` | Dataset bersih hasil `notebooks/01_preprocessing.ipynb` (5.013 baris, 20 kolom). |
| `src/config.py` | Menyimpan path terpusat (`RAW_DATA_PATH`, `PROCESSED_DATA_PATH`, `MODELS_DIR`, `RESULTS_DIR`, `FIGURES_DIR`), daftar `AKUN_MEDIA`, `STOP_DOMAIN`, dan hyperparameter default. |
| `src/text_utils.py` | Menyediakan `clean_text()`, `get_stopwords()` (Sastrawi + fallback), dan `remove_stopwords()`. |
| `notebooks/01_preprocessing.ipynb` | Konversi waktu UTC → WIB, hapus `location`, filter bahasa Indonesia (`in`/`id`), buat `clean_text` & `clean_text_nostop`, hapus tweet `< 10` kata, *near-duplicate removal* (`cosine >= 0.90`), penandaan `is_media`, serta grafik EDA. |
| `notebooks/02_bertopic.ipynb` | Tahap Modeling murni: embedding `paraphrase-multilingual-MiniLM-L12-v2`, reduksi dimensi UMAP 5D, clustering HDBSCAN, update kata kunci c-TF-IDF memakai `clean_text_nostop` + `STOP_DOMAIN`, lalu simpan model & hasil awal (`28` topik non-outlier). |
| `notebooks/03_evaluasi_analisis.ipynb` | Tahap Evaluasi & Analisis: evaluasi model awal (*Coherence* `c_v`, *Topic Diversity*, *Silhouette Score*, outlier, dendrogram & cosine heatmap), eksperimen & penerapan reduksi topik (`28 → 12`), validasi kualitatif, perbandingan baseline **K-Means** & **NMF**, *Topics Over Time*, analisis **Media vs Warga**, **Engagement**, dan implikasi hasil topik. |
| `notebooks/04_visualisasi.ipynb` | Dashboard visualisasi lengkap berisi 11 grafik (EDA, struktur 12 topik, dendrogram, heatmap, MDS intertopic map, sebaran 2D, *Topics Over Time*, perbandingan model, Media vs Warga, dan engagement) yang tampil inline sekaligus diekspor ke `outputs/figures/`. |
| `src/dashboard_data.py` | Memuat artefak ringan (CSV, `topics.json`, `topic_embeddings.safetensors`, `umap_2d.npy`), menghitung MDS 2D & kemiripan kosinus, serta menyusun ringkasan 12 topik untuk dashboard Streamlit. |
| `app.py` | Dashboard web interaktif **MBG Pulse** berbasis Streamlit & Plotly dengan tema *dark glassmorphism* berisi 4 halaman: *Dashboard*, *Eksplorasi Topik*, *Evaluasi & Reduksi*, dan *Media & Engagement*. |
| `requirements.txt` | Dependensi runtime ringan khusus untuk menjalankan & deploy `app.py` di Streamlit Community Cloud. |
| `requirements-notebooks.txt` | Dependensi lengkap (termasuk BERTopic, Sentence-Transformers, UMAP, HDBSCAN, Gensim, Sastrawi, JupyterLab) untuk menjalankan ulang seluruh notebook `01`–`04`. |

---

## Tutorial Menjalankan Project (Untuk Anggota Kelompok)

### 1. Clone Repository
```bash
git clone https://github.com/Aryoabdi/Final-Project-Data-Mining.git
cd Final-Project-Data-Mining
```

### 2. Siapkan Virtual Environment & Install Library
Disarankan menggunakan Python `3.10+` (proyek ini diuji pada Python `3.12`):
```bash
python3 -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install --upgrade pip
# Untuk menjalankan dashboard Streamlit saja:
pip install -r requirements.txt
# Untuk menjalankan ulang seluruh Jupyter Notebook (01 s.d. 04):
pip install -r requirements-notebooks.txt
python -m ipykernel install --user --name fp-data-mining --display-name "Python 3.12 (FP Data Mining)"
```

### 3. Jalankan Notebook Secara Berurutan
Buka JupyterLab atau VS Code:
```bash
jupyter lab
```
Pilih kernel **`Python 3.12 (FP Data Mining)`** lalu jalankan notebook secara berurutan:

1. **`notebooks/01_preprocessing.ipynb`**
   - Menghasilkan `data/processed/data_tweet_mbg_preprocessed_v2.csv` dan menampilkan grafik EDA langsung (*inline*) di notebook.
2. **`notebooks/02_bertopic.ipynb`**
   > **Catatan:** Saat pertama kali dijalankan, pastikan koneksi internet aktif karena model `paraphrase-multilingual-MiniLM-L12-v2` akan diunduh otomatis.
   - Menghasilkan artefak pemodelan awal: `outputs/results/hasil_bertopic_awal.csv`, `models/umap_embeddings.npy`, dan `models/model_bertopic_awal/` (`28` topik non-outlier + outlier `-1`).
3. **`notebooks/03_evaluasi_analisis.ipynb`**
   - Mengevaluasi model awal (*Coherence* `c_v`, *Topic Diversity*, *Silhouette Score*, outlier, dendrogram hierarki, dan heatmap kemiripan kosinus `28×28`).
   - Menjalankan eksperimen reduksi topik (`nr_topics = 15, 13, 12, 10, "auto"` → `outputs/results/evaluasi_reduksi_topik.csv`), menerapkan reduksi terpilih (`28 → 12` topik) dan menyimpan model/hasil final (`hasil_bertopic.csv`, `hierarchical_topics.csv`, `topics_over_time.csv`, `models/model_bertopic_mbg/`).
   - Membandingkan model final dengan **K-Means** & **NMF** (`outputs/results/perbandingan_model.csv`), serta menampilkan analisis *Topics Over Time*, **Media vs Warga**, **Engagement**, dan **Implikasi Hasil Topik**.
4. **`notebooks/04_visualisasi.ipynb`** *(opsional / dashboard lengkap)*
   - Menampilkan seluruh **11 visualisasi** terpadu dari tahap EDA, struktur 12 topik, *Topics Over Time*, hingga evaluasi & engagement secara inline dan menyimpan versi PNG resolusi tinggi ke `outputs/figures/`.

---

## Menjalankan & Deploy Dashboard Streamlit (`app.py`)

### 1. Jalankan Secara Lokal
Pastikan virtual environment aktif dan dependensi sudah terpasang (`pip install -r requirements.txt`), lalu jalankan:
```bash
streamlit run app.py
```
Dashboard akan terbuka otomatis di `http://localhost:8501` dengan 4 halaman interaktif yang selaras dengan tujuan penelitian: **Dashboard**, **Eksplorasi Topik**, **Evaluasi & Reduksi**, dan **Media & Engagement**.

### 2. Deploy ke Streamlit Community Cloud
Repository ini sudah disiapkan siap-deploy (`requirements.txt` berisi dependensi ringan tanpa PyTorch/Jupyter, dan artefak ringan pada `models/` & `outputs/results/` sudah diizinkan di `.gitignore`):
1. Buka [share.streamlit.io](https://share.streamlit.io), login dengan akun GitHub, klik **Create app** → **Deploy a public app from GitHub**.
2. Pilih repository `Aryoabdi/Final-Project-Data-Mining`, branch `main`, dan **Main file path**: `app.py`.
3. Klik **Deploy!** — aplikasi akan langsung membangun environment dari `requirements.txt` dan menyajikan 4 halaman dashboard secara otomatis.

---

## Dokumentasi Lengkap
- **[Dokumentasi Teknis](docs/DOKUMENTASI_TEKNIS.md)** — Arsitektur folder, detail modul `src/`, konfigurasi hyperparameter, alur teknis tiap notebook, serta panduan kompatibilitas Windows/macOS.
- **[Dokumentasi Hasil & Analisis](docs/DOKUMENTASI_HASIL.md)** — Statistik preprocessing/EDA, justifikasi reduksi topik (`28 → 12`), ringkasan 12 topik, evaluasi model (**BERTopic vs K-Means vs NMF**), tren waktu, serta analisis **Media vs Warga & Engagement**.

---

## Panduan Kolaborasi Git (Untuk Tim)

Sebelum mulai mengedit, selalu tarik pembaruan terbaru:
```bash
git pull origin main
```

Setelah selesai mengubah file:
```bash
git status
git add .
git commit -m "Deskripsi singkat perubahan yang dilakukan"
git push origin main
```
