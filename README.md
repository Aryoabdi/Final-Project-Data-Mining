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
│   ├── 02_bertopic.ipynb                       # Pemodelan topik BERTopic & Topics Over Time
│   ├── 03_evaluasi_analisis.ipynb              # Evaluasi (Coherence, Silhouette), Baseline & Analisis Media/Engagement
│   └── 04_visualisasi.ipynb                  # Dashboard 11 visualisasi lengkap (inline & ekspor PNG)
├── src/
│   ├── __init__.py
│   ├── config.py                               # Konfigurasi terpusat path, konstanta & hyperparameter
│   └── text_utils.py                           # Fungsi pembersihan teks & stopword Bahasa Indonesia (Sastrawi)
├── models/                                     # Penyimpanan model BERTopic & embedding UMAP (lokal)
├── outputs/
│   ├── results/                                # Output CSV hasil klaster, tren waktu & perbandingan model
│   └── figures/                                # Output 11 grafik PNG dari 04_visualisasi.ipynb
├── .gitignore
├── README.md
└── requirements.txt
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
| `notebooks/02_bertopic.ipynb` | Embedding `paraphrase-multilingual-MiniLM-L12-v2`, reduksi dimensi UMAP 5D, clustering HDBSCAN, update kata kunci c-TF-IDF memakai `clean_text_nostop` + `STOP_DOMAIN`, klasterisasi hierarkis & reduksi topik (`28 → 12` topik non-outlier), visualisasi topik (dendrogram, heatmap, intertopic map, sebaran 2D), serta *Topics Over Time*. |
| `notebooks/03_evaluasi_analisis.ipynb` | Evaluasi *Coherence* `c_v`, *Silhouette Score* ruang UMAP, proporsi outlier, perbandingan dengan **K-Means** & **NMF**, serta analisis **Media vs Warga** dan **Engagement per Topik**. |
| `notebooks/04_visualisasi.ipynb` | Dashboard visualisasi lengkap berisi 11 grafik (EDA, struktur 12 topik, dendrogram, heatmap, MDS intertopic map, sebaran 2D, *Topics Over Time*, perbandingan model, Media vs Warga, dan engagement) yang tampil inline sekaligus diekspor ke `outputs/figures/`. |
| `requirements.txt` | Daftar library Python (Data Science, NLP, Visualisasi, dan Jupyter). |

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
pip install -r requirements.txt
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
   - Menghasilkan `outputs/results/hasil_bertopic.csv`, `outputs/results/hierarchical_topics.csv`, `outputs/results/topics_over_time.csv`, `models/umap_embeddings.npy`, `models/model_bertopic_mbg/`, serta menampilkan seluruh visualisasi topik (dendrogram hierarki, heatmap kemiripan topik, grid kata kunci, intertopic distance map, peta sebaran 2D, dan *Topics Over Time*) langsung di notebook.
3. **`notebooks/03_evaluasi_analisis.ipynb`**
   - Menampilkan metrik evaluasi (*Coherence* `c_v`, *Silhouette Score*, proporsi outlier), perbandingan **BERTopic vs K-Means vs NMF** (`outputs/results/perbandingan_model.csv`), serta grafik analisis **Media vs Warga** dan **Engagement per Topik** langsung di notebook.
4. **`notebooks/04_visualisasi.ipynb`** *(opsional / dashboard lengkap)*
   - Menampilkan seluruh **11 visualisasi** terpadu dari tahap EDA, struktur 12 topik, *Topics Over Time*, hingga evaluasi & engagement secara inline dan menyimpan versi PNG resolusi tinggi ke `outputs/figures/`.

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
