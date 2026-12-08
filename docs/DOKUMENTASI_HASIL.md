# Dokumentasi Hasil & Analisis — Topic Modeling Program MBG (BERTopic)

Dokumen ini merangkum seluruh hasil preprocessing, klasterisasi topik BERTopic beserta reduksi hierarkisnya, evaluasi kuantitatif terhadap model baseline, serta analisis perbedaan narasi Media vs Warga dan tingkat *engagement*.

---

## 1. Ringkasan Preprocessing & Eksplorasi Data (EDA)

Dataset mentah awal berjumlah **6.229 baris × 15 kolom**. Pada data mentah terdapat missing values pada kolom `location` (`6.229` kosong seluruhnya), `in_reply_to_screen_name` (`5.668`), dan `image_url` (`1.345`), dengan mayoritas bahasa `in` (`6.154`), disusul `zxx` (`41`), `en` (`27`), `th` (`2`), dan `ht` (`1`).

### Funnel Penyaringan Data
| Tahap Preprocessing | Jumlah Baris | Berkurang | Keterangan |
| --- | ---: | ---: | --- |
| 1. Data Mentah (Raw) | 6.229 | — | Dataset hasil scraping awal (15 kolom) |
| 2. Hapus `full_text` kosong & duplikat `id_str` | 5.404 | -825 | Menghapus tweet dengan ID ganda |
| 3. Hapus duplikat `full_text` | 5.396 | -8 | Menghapus teks duplikat persis |
| 4. Filter bahasa Indonesia (`in` / `id`) | 5.325 | -71 | Membuang tweet non-Indonesia |
| 5. Filter panjang teks (`word_count >= 10`) | 5.235 | -90 | Membuang tweet terlalu pendek |
| 6. Near-duplicate removal (`cos >= 0.90`) | **5.013** | -222 | Mempertahankan tweet terawal (retensi **80,48%**) |

### Karakteristik Dataset Bersih (`5.013` baris × `20` kolom)
- **Rentang Waktu (WIB)**: `14 Mei 2026 09:39` s.d. `14 Oktober 2026 20:27`
- **Distribusi Bulanan**: Mei (`375`), Juni (`1.550`), Juli (`1.000`), Agustus (`697`), September (`995`), Oktober (`396`)
- **Panjang Kata (`word_count`)**: rata-rata **34,22** kata (`std = 7,55`), min `10`, Q1 `32`, median `36`, Q3 `39`, maks `52`
- **Sumber Akun**: Warga / Non-Media **3.539 tweet (70,60%)** vs Akun Media **1.474 tweet (29,40%)**

---

## 2. Evaluasi Model Awal & Reduksi Topik Berbasis Evaluasi

Model BERTopic awal dari `02_bertopic.ipynb` menghasilkan **28 topik non-outlier** (`T0`–`T27`) dan **1.250 tweet outlier (`-1`, 24,94%)**. Pada **Tahap Evaluasi (`03_evaluasi_analisis.ipynb`)**, hasil analisis *Topic Diversity* (`0,7821`), matriks kemiripan kosinus (`28×28`), dan dendrogram hierarkis menunjukkan adanya beberapa klaster yang saling tumpang tindih secara semantik (misalnya 5 topik pernyataan Presiden Prabowo/BGN, 2 topik aksi demo, 2 topik peran Polri/SPPG, dan beberapa topik kampanye gizi positif).

Pengujian sistematis kandidat reduksi topik (`outputs/results/evaluasi_reduksi_topik.csv`) memberikan perbandingan sebagai berikut:

| Skenario | Topik Non-Outlier | Coherence `c_v` | Topic Diversity | Silhouette (UMAP) | Catatan Interpretasi |
| --- | :---: | :---: | :---: | :---: | --- |
| Model Awal (tanpa reduksi) | 28 | 0,7493 | 0,7821 | 0,5179 | Terlalu terfragmentasi; 21,8% kata kunci teratas masih berulang |
| `nr_topics = 15` | 14 | 0,7449 | 0,8500 | 0,4175 | Sebagian sub-topik masih terpisah |
| **`nr_topics = 13` (Dipilih)** | **12** | **0,7558** | **0,8917** | **0,3968** | **Keseimbangan terbaik: koherensi & diversitas naik, kritik warga tetap terpisah** |
| `nr_topics = 12` | 11 | 0,7620 | 0,8909 | 0,3187 | Silhouette turun tajam; kritik warga tercampur kampanye positif |
| `nr_topics = 10` | 9 | 0,7324 | 0,9111 | 0,3792 | Mulai terjadi penggabungan isu yang berbeda |
| `nr_topics = 'auto'` | 7 | 0,6696 | 0,9143 | -0,0256 | *Over-merging*; struktur klaster rusak |

Oleh karena itu dipilih **`nr_topics = 13`** (**12 topik non-outlier** + **1 outlier `-1`**), yang meningkatkan *Coherence* `c_v` dari `0,7493` menjadi **`0,7558`** sekaligus menaikkan *Topic Diversity* dari `0,7821` menjadi **`0,8917`** tanpa merusak struktur klaster.

---

## 3. Daftar 12 Topik Hasil Reduksi & Peta Penggabungan

Sebanyak **3.763 tweet (75,06%)** masuk ke dalam 12 topik utama, sementara **1.250 tweet (24,94%)** berada pada klaster outlier (`-1`):

| Topik | Jumlah (%) | Topik Awal Digabung | Label Tema | Kata Kunci Utama (c-TF-IDF) |
| :---: | :---: | --- | --- | --- |
| **T0** | 749 (14,94%) | `T0(716), T25(33)` | **Kasus Keracunan & Sekolah** | `keracunan, diduga, mengalami, kabupaten, korban, menyantap, menu, kasus` |
| **T1** | 711 (14,18%) | `T1(711)` | **Dugaan Korupsi & Kejaksaan Agung** | `korupsi, dugaan, agung, kejaksaan, dugaan korupsi, tersangka, kasus, bgn` |
| **T2** | 534 (10,65%) | `T8, T9, T14, T16, T17, T20, T21, T26, T27` | **Gizi, Penerima Manfaat, Pembenahan & Ekonomi Lokal** | `gizi, sehat, indonesia, generasi, ibu, lebih, prasmanan, kualitas` |
| **T3** | 407 (8,12%) | `T2(407)` | **Kritik & Opini Informal Warga** | `yg, pendidikan, gak, buat, ga, bukan, kalau, aja` |
| **T4** | 407 (8,12%) | `T4, T11, T12, T13, T19` | **Pernyataan Presiden Prabowo & BGN** | `prabowo, presiden, presiden prabowo, prabowo subianto, subianto, kepala, bgn, nanik` |
| **T5** | 369 (7,36%) | `T3(220), T5(149)` | **Anggaran APBN & Gugatan MK** | `anggaran, triliun, mk, konstitusi, pendidikan, mahkamah, mahkamah konstitusi, putusan` |
| **T6** | 235 (4,69%) | `T6(144), T10(91)` | **Aksi Demonstrasi Mahasiswa & Massa** | `aksi, mahasiswa, massa, menggelar, tuntutan, menggelar aksi, jakarta, bem` |
| **T7** | 138 (2,75%) | `T7(138)` | **Evaluasi & Penutupan Dapur SPPG** | `dapur, sppg, gizi, menghentikan, pelayanan, satuan, satuan pelayanan, bgn` |
| **T8** | 87 (1,74%) | `T18(51), T22(36)` | **Pengawalan Polri/Polres & SPPG** | `polri, polres, sppg, food, mendukung, memastikan, gizi sppg, pemenuhan` |
| **T9** | 57 (1,14%) | `T15(57)` | **Pertumbuhan Ekonomi Makro & Rupiah** | `indonesia, ekonomi, pertumbuhan, pertumbuhan ekonomi, rupiah, lebih, baik, the` |
| **T10** | 35 (0,70%) | `T23(35)` | **Pasokan & Harga Telur/Ayam Peternak** | `telur, harga, ayam, pertanian, pasar, kg, penyerapan, tingkat` |
| **T11** | 34 (0,68%) | `T24(34)` | **Pemberitaan Wapres Gibran** | `gibran, korban, wakil presiden, rakabuming, gibran rakabuming, raka, pegawai` |

---

## 4. Evaluasi Kuantitatif & Perbandingan Model Baseline

Perbandingan dilakukan pada `k = 12` topik (`outputs/results/perbandingan_model.csv`):

| Model | Jumlah Topik | Coherence `c_v` | Topic Diversity | Silhouette Score | Proporsi Outlier |
| --- | :---: | :---: | :---: | :---: | :---: |
| **BERTopic (UMAP + HDBSCAN)** | 12 | 0,7558 | 0,8917 | **0,3968** *(ruang UMAP)* | 0,249 |
| **K-Means (TF-IDF)** | 12 | 0,7824 | 0,7917 | 0,0130 *(ruang TF-IDF)* | 0,000 |
| **NMF (TF-IDF)** | 12 | **0,8447** | **0,9333** | 0,0146 *(ruang TF-IDF)* | 0,000 |

**Interpretasi Evaluasi:**
- **Kualitas Pemisahan Klaster**: BERTopic unggul jauh pada *Silhouette Score* (`0,3968`) dibanding K-Means (`0,0130`) dan NMF (`0,0146`) karena embedding semantik + reduksi UMAP membentuk klaster padat dan memisahkan noise ke `-1`, sedangkan TF-IDF berdimensi tinggi memaksa seluruh dokumen masuk ke klaster sehingga batas antar-klaster sangat kabur.
- **Koherensi & Diversitas Kata Kunci**: K-Means (`0,7824`) dan NMF (`0,8447`) memiliki *Coherence* `c_v` lebih tinggi karena keduanya mengoptimalkan ko-okurensi kata langsung pada matriks TF-IDF, sedangkan BERTopic mengelompokkan berdasarkan makna semantik kalimat utuh (`0,7558`, koheren) serta menghasilkan *Topic Diversity* tinggi (`0,8917`), lebih beragam dibanding K-Means (`0,7917`).

---

## 5. Dinamika Tren Topik dari Waktu ke Waktu (*Topics Over Time*)

Berdasarkan 6 interval waktu pada `topics_over_time.csv`:

| Periode Mulai | T0 (Keracunan) | T1 (Korupsi) | T2 (Gizi & Program) | T3 (Kritik Warga) | T4 (Prabowo & BGN) | T5 (APBN & MK) | T6 (Aksi/Demo) | T7 (Dapur SPPG) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **14 Mei 2026** | 23 | **209** | 117 | 61 | **158** | 47 | 3 | 11 |
| **08 Jun 2026** | 16 | **242** | 113 | 102 | 82 | 63 | **156** | 45 |
| **04 Jul 2026** | 54 | **108** | 62 | 65 | 90 | 49 | 16 | 22 |
| **30 Jul 2026** | **150** | 43 | 56 | 58 | 28 | **145** | 26 | 19 |
| **24 Agu 2026** | **411** | 48 | 35 | 61 | 36 | 37 | 27 | 24 |
| **19 Sep 2026** | 95 | 61 | **151** | 60 | 13 | 28 | 7 | 17 |

**Temuan Utama Tren Waktu:**
- **Mei–Juni 2026**: Isu **Dugaan Korupsi Kejagung (`T1`)** mendominasi (`209 → 242`), disusul lonjakan **Aksi Mahasiswa (`T6`)** pada Juni (`156` tweet).
- **Akhir Juli 2026**: Sorotan bergeser ke **Uji Materi MK & Anggaran (`T5`)** (`145` tweet) seiring mulai meningkatnya kasus keracunan (`150` tweet).
- **Akhir Agustus 2026**: **Kasus Keracunan (`T0`)** memuncak drastis hingga **411 tweet** dalam satu periode.
- **September–Oktober 2026**: Isu narasi perbaikan, pembenahan & penerima manfaat (`T2`) kembali naik (`151` tweet), sementara **Kritik Warga (`T3`)** relatif konstan sepanjang seluruh periode (`58–102` tweet/interval).

---

## 6. Analisis Media vs Warga & Engagement per Topik

| Topik | Proporsi di Warga (`n=3.539`) | Proporsi di Media (`n=1.474`) | % Akun Media per Topik | Avg Likes | Avg Retweet | Avg Reply |
| :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| **T0** (Keracunan) | 0,155 | 0,136 | 26,8% | 192,23 | **102,66** | 8,60 |
| **T1** (Korupsi) | 0,129 | **0,172** | 35,6% | 80,46 | 27,18 | 8,75 |
| **T2** (Gizi & Program) | 0,127 | 0,058 | 16,1% | 46,03 | 17,08 | 6,78 |
| **T3** (Kritik Warga) | **0,112** | **0,008** | **2,9%** | **353,80** | **113,76** | 9,74 |
| **T4** (Prabowo & BGN) | 0,063 | 0,125 | **45,2%** | 98,72 | 40,20 | **16,21** |
| **T5** (APBN & MK) | 0,067 | 0,090 | 36,0% | 103,77 | 38,91 | 5,86 |
| **T6** (Aksi/Demo) | 0,045 | 0,052 | 32,8% | 113,60 | 50,19 | 13,47 |
| **T7** (Dapur SPPG) | 0,022 | 0,041 | **44,2%** | **360,91** | 78,08 | 13,67 |
| **T8** (Polri/SPPG) | 0,021 | 0,009 | 14,9% | 9,61 | 1,84 | 6,66 |
| **T9** (Ekonomi Makro) | 0,013 | 0,007 | 19,3% | 80,61 | 25,51 | 16,18 |
| **T10** (Telur/Ayam) | 0,006 | 0,008 | 34,3% | 44,17 | 6,20 | 11,00 |
| **T11** (Wapres Gibran) | 0,004 | 0,014 | **61,8%** | 42,91 | 17,47 | **16,35** |
| **-1** (Outlier) | 0,237 | 0,278 | 32,8% | 129,36 | 50,85 | 10,36 |

**Insight Utama:**
1. **Gap Agenda Media vs Warga**: Media berita sangat fokus pada isu hukum/pejabat seperti **Korupsi (`T1`: 17,2% porsi media)**, **Prabowo/BGN (`T4`: 45,2% akun media)**, dan **Gibran (`T11`: 61,8% akun media)**. Sebaliknya, **Kritik Informal Warga (`T3`)** hampir sepenuhnya berasal dari non-media (`97,1%` warga; hanya `2,9%` media).
2. **Pemicu Engagement Tertinggi**: Dua topik dengan interaksi tertinggi adalah **Evaluasi & Penutupan Dapur SPPG (`T7`: 360,91 likes)** dan **Kritik Informal Warga (`T3`: 353,80 likes; 113,76 retweet)**, diikuti **Kasus Keracunan (`T0`: 192,23 likes; 102,66 retweet)**—menunjukkan isu kegagalan operasional dan opini kritis organik jauh lebih viral dibanding narasi dukungan formal (`T2`: 46,03 likes; `T8`: 9,61 likes).

---

## 7. Implikasi Hasil Topik bagi Pemangku Kebijakan

1. **Prioritas Mitigasi Keamanan Pangan & Audit Dapur SPPG**: Dominasi volume **Kasus Keracunan (`T0`)** yang memuncak tajam pada Agustus 2026 serta tingginya *engagement* pada **Penutupan Dapur SPPG (`T7`: 360,91 likes)** menegaskan bahwa pengawasan standar keamanan pangan dan kualitas operasional dapur merupakan penentu utama kepercayaan publik terhadap Program MBG.
2. **Transparansi Anggaran & Tata Kelola Hukum**: Tingginya percakapan seputar **Dugaan Korupsi (`T1`)** dan **APBN & Gugatan MK (`T5`)** menunjukkan perlunya keterbukaan rantai pengadaan, audit berkala, dan akuntabilitas alokasi anggaran agar program tidak terus dibayangi isu integritas.
3. **Menjembatani Gap Media vs Aspirasi Warga**: Karena **Kritik Informal Warga (`T3`)** hampir sepenuhnya berasal dari akun non-media (`97,1%`) namun memicu interaksi tertinggi dan konsisten setiap bulan, evaluasi kebijakan publik tidak cukup hanya mengandalkan pemantauan media arus utama, melainkan perlu memanfaatkan *social listening* terhadap keluhan warga di media sosial.
4. **Komunikasi Publik Berbasis Bukti Perbaikan**: Narasi kampanye formal (`T2`, `T8`) memperoleh *engagement* jauh lebih rendah dibanding isu kegagalan operasional; strategi komunikasi akan jauh lebih efektif bila disertai bukti perbaikan konkret pada aspek dapur, menu, dan pencegahan keracunan.

---

## 8. Keterbatasan & Pengembangan Lanjutan

1. **Kata Tidak Baku pada c-TF-IDF**: Pada `T3` masih muncul kata slang (`yg, gak, ga, aja`) karena belum tercakup dalam daftar stopword baku Sastrawi; ke depan dapat ditambahkan kamus normalisasi slang Bahasa Indonesia.
2. **Daftar `AKUN_MEDIA` Statis**: Penandaan `is_media` masih mengandalkan daftar manual 18 akun media besar, sehingga akun media daerah/alternatif berpotensi masih tercatat sebagai non-media.
3. **Evaluasi *Silhouette Score* Berbeda Ruang**: *Silhouette* BERTopic (`0,3968`) dihitung pada ruang UMAP 5D sedangkan baseline K-Means/NMF (`0,0130` / `0,0146`) pada ruang TF-IDF berdimensi tinggi; perbandingan lintas-algoritma sebaiknya tetap dibaca bersama *Coherence* `c_v` dan inspeksi kualitatif kata kunci.
