# Identifikasi Topik Percakapan Publik terhadap Program Makan Bergizi Gratis (MBG) di Twitter/X Menggunakan BERTopic

Repository ini berisi kode dan dataset untuk **Final Project Data Mining** dengan task **Cluster Analysis (Topic Modeling)** menggunakan **BERTopic**.

---

## Struktur File

| File | Keterangan |
| --- | --- |
| `Data tweet skripsi program mbg  - data_tweet_raw_combined_belumfix - Data tweet skripsi program mbg  - data_tweet_raw_combined_belumfix.csv` | Dataset mentah hasil scraping Twitter/X (6.229 baris, 15 kolom). |
| `01_preprocessing.py` | Pipeline preprocessing dari data mentah: konversi waktu UTC ke WIB, hapus kolom kosong (`location`), filter bahasa Indonesia (`in`/`id`), pembersihan teks, hapus tweet pendek (`< 10` kata), near-duplicate removal (`cosine >= 0.90`), penanda akun media (`is_media`), serta ringkasan EDA. Menghasilkan `data_tweet_mbg_preprocessed_v2.csv`. |
| `data_tweet_mbg_preprocessed_v2.csv` | Dataset bersih hasil `01_preprocessing.py` (5.013 baris, 20 kolom). |
| `02_bertopic.py` | Pipeline pemodelan topik BERTopic: embedding kalimat utuh (`clean_text`) menggunakan `paraphrase-multilingual-MiniLM-L12-v2`, reduksi dimensi UMAP, clustering HDBSCAN, pembaruan kata kunci c-TF-IDF memakai `clean_text_nostop` + stopword domain, serta *Topics Over Time*. |
| `03_evaluasi_analisis.py` | Evaluasi model (*Coherence* `c_v`, *Silhouette Score* ruang UMAP, proporsi outlier), perbandingan dengan model baseline (**K-Means** & **NMF** pada TF-IDF), serta analisis **Media vs Warga** dan **Engagement per Topik**. |
| `requirements.txt` | Daftar library Python yang dibutuhkan. |

---

## Tutorial Menjalankan Project (Untuk Anggota Kelompok)

### 1. Clone Repository
Buka terminal / Command Prompt / PowerShell, lalu jalankan:
```bash
git clone https://github.com/Aryoabdi/Final-Project-Data-Mining.git
cd Final-Project-Data-Mining
```

### 2. Siapkan Environment & Install Library
Disarankan menggunakan Python `3.10+`. Anda dapat langsung menginstal seluruh library yang dibutuhkan dengan:
```bash
pip install -r requirements.txt
```
*(Opsional)* Jika ingin menggunakan virtual environment terlebih dahulu:
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Lalu install library:
pip install -r requirements.txt
```

### 3. Jalankan Pipeline Secara Berurutan

1. **Tahap 1 — Preprocessing & Ringkasan EDA**
   ```bash
   python 01_preprocessing.py
   ```
   Output: `data_tweet_mbg_preprocessed_v2.csv` beserta ringkasan jumlah data tiap tahap, statistik EDA, dan daftar Top 40 username untuk verifikasi akun media (`AKUN_MEDIA`).

2. **Tahap 2 — Pemodelan Topik BERTopic**
   ```bash
   python 02_bertopic.py
   ```
   > **Catatan:** Saat pertama kali dijalankan, pastikan koneksi internet aktif karena model `paraphrase-multilingual-MiniLM-L12-v2` akan diunduh otomatis.

   Output yang dihasilkan secara lokal:
   - `hasil_bertopic.csv` (data tweet beserta label `topic`)
   - `topics_over_time.csv` (tren topik per periode)
   - `umap_embeddings.npy` (koordinat UMAP 5D untuk evaluasi Silhouette)
   - `model_bertopic_mbg/` (folder model BERTopic tersimpan)

3. **Tahap 3 — Evaluasi & Analisis Tambahan**
   ```bash
   python 03_evaluasi_analisis.py
   ```
   Menampilkan *Coherence* `c_v`, *Silhouette Score*, proporsi outlier (`-1`), tabel perbandingan **BERTopic vs K-Means vs NMF**, distribusi topik **Media vs Warga**, serta rata-rata **Engagement per Topik**.

---

## Panduan Kolaborasi Git (Untuk Tim)

Sebelum mulai mengedit kode, selalu tarik pembaruan terbaru terlebih dahulu:
```bash
git pull origin main
```

Setelah selesai mengubah atau menambahkan file:
```bash
git status
git add .
git commit -m "Deskripsi singkat perubahan yang dilakukan"
git push origin main
```
